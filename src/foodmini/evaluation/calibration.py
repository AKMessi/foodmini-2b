"""Deterministic mass discretisation for calibrated, grammar-safe portion estimation.

Why this module exists
----------------------
The v0.1 release emits raw integer gram values and collapses onto a handful of
memorised constants: the Q4 GGUF build predicted ``109`` for 108 of 270
components and ``100`` for a further 38 (see ``reports/salvage/EVALUATION_REPORT.md``).
The supervised distribution is extremely heavy tailed -- median 6.6 g, p10 0.3 g,
p90 96.2 g, with 59.5% of components under 15 g -- so raw-integer regression puts
almost all probability mass on a few tokens and then greedy/grammar-constrained
decoding picks the mode.

This module converts gram values to and from a fixed, log-spaced bucket ladder.
Buckets make the emitted target a small closed set, which keeps the
grammar-constrained argmax well behaved and makes downstream conformal intervals
well defined. The ladder is intentionally coarse: honest ranges are produced by
``conformal.py``, not by pretending the point estimate is precise.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

#: Upper bound (inclusive) of each bucket in grams. The last bucket is open-ended.
#: Spacing is roughly geometric so that relative error is balanced across scales.
DEFAULT_MASS_BUCKET_UPPER_BOUNDS: tuple[int, ...] = (
    0,
    2,
    5,
    10,
    20,
    40,
    80,
    150,
    300,
    600,
)
#: Open-ended upper bound used only for validation and reporting.
MASS_BUCKET_HARD_MAX_G = 3000


@dataclass(frozen=True)
class MassBucket:
    """A single bucket of the discrete mass ladder."""

    index: int
    minimum_g: int
    maximum_g: int | None
    representative_g: int

    @property
    def label(self) -> str:
        if self.maximum_g is None:
            return f"gt_{self.minimum_g}g"
        if self.minimum_g == self.maximum_g:
            return f"{self.minimum_g}g"
        return f"{self.minimum_g}-{self.maximum_g}g"


def build_mass_buckets(
    upper_bounds: tuple[int, ...] = DEFAULT_MASS_BUCKET_UPPER_BOUNDS,
) -> tuple[MassBucket, ...]:
    """Build the ladder from inclusive upper bounds, rejecting malformed ladders."""
    if not upper_bounds:
        raise ValueError("at least one upper bound is required")
    if any(value < 0 for value in upper_bounds):
        raise ValueError("mass upper bounds must be non-negative")
    if list(upper_bounds) != sorted(set(upper_bounds)):
        raise ValueError("mass upper bounds must be strictly increasing")

    buckets: list[MassBucket] = []
    previous_maximum = -1
    for index, upper in enumerate(upper_bounds):
        minimum = previous_maximum + 1
        representative = upper if minimum == upper else round((minimum + upper) / 2)
        buckets.append(
            MassBucket(
                index=index,
                minimum_g=minimum,
                maximum_g=upper,
                representative_g=int(representative),
            )
        )
        previous_maximum = upper
    # Open-ended final bucket covering everything above the largest bound.
    buckets.append(
        MassBucket(
            index=len(upper_bounds),
            minimum_g=previous_maximum + 1,
            maximum_g=None,
            representative_g=previous_maximum,
        )
    )
    return tuple(buckets)


MASS_BUCKETS: tuple[MassBucket, ...] = build_mass_buckets()


def mass_to_bucket_index(value: float | int, *, buckets: tuple[MassBucket, ...] = MASS_BUCKETS) -> int:
    """Map a gram value to its bucket index.

    Negative values raise, because a negative mass is never a valid annotation and
    silently clamping it would hide a data error.
    """
    if value < 0:
        raise ValueError(f"mass must be non-negative, got {value!r}")
    upper_bounds = [bucket.maximum_g for bucket in buckets[:-1]]
    assert all(bound is not None for bound in upper_bounds)
    return bisect.bisect_left(upper_bounds, value)  # type: ignore[arg-type]


def bucket_index_to_representative_g(
    index: int, *, buckets: tuple[MassBucket, ...] = MASS_BUCKETS
) -> int:
    """Invert :func:`mass_to_bucket_index` using the bucket representative."""
    if not 0 <= index < len(buckets):
        raise ValueError(f"bucket index {index} is outside 0..{len(buckets) - 1}")
    return buckets[index].representative_g


def bucket_index_to_label(index: int, *, buckets: tuple[MassBucket, ...] = MASS_BUCKETS) -> str:
    """Return the stable string label emitted by the model for a bucket."""
    if not 0 <= index < len(buckets):
        raise ValueError(f"bucket index {index} is outside 0..{len(buckets) - 1}")
    return buckets[index].label


def label_to_bucket_index(label: str, *, buckets: tuple[MassBucket, ...] = MASS_BUCKETS) -> int:
    """Resolve a model-emitted label back to its bucket index."""
    for bucket in buckets:
        if bucket.label == label:
            return bucket.index
    raise ValueError(f"unknown mass bucket label {label!r}")


def bucket_labels(*, buckets: tuple[MassBucket, ...] = MASS_BUCKETS) -> tuple[str, ...]:
    """All valid labels, for use as a JSON-schema ``enum``."""
    return tuple(bucket.label for bucket in buckets)

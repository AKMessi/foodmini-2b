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
            return f"gt_{self.minimum_g - 1}g"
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
            representative_g=max(previous_maximum + 1, round(previous_maximum * 1.25)),
        )
    )
    return tuple(buckets)


MASS_BUCKETS: tuple[MassBucket, ...] = build_mass_buckets()

#: Contract v2 mass ladder: starts at 1 g (matching schema minimum=1, no 0 g conflict).
V2_MASS_BUCKETS: tuple[MassBucket, ...] = (
    MassBucket(index=0, minimum_g=1, maximum_g=5, representative_g=3),
    MassBucket(index=1, minimum_g=6, maximum_g=15, representative_g=10),
    MassBucket(index=2, minimum_g=16, maximum_g=30, representative_g=23),
    MassBucket(index=3, minimum_g=31, maximum_g=60, representative_g=45),
    MassBucket(index=4, minimum_g=61, maximum_g=120, representative_g=90),
    MassBucket(index=5, minimum_g=121, maximum_g=250, representative_g=185),
    MassBucket(index=6, minimum_g=251, maximum_g=500, representative_g=375),
    MassBucket(index=7, minimum_g=501, maximum_g=None, representative_g=650),
)


def mass_to_bucket_index(value: float | int, *, buckets: tuple[MassBucket, ...] = MASS_BUCKETS) -> int:
    """Map a gram value to its bucket index.

    Negative values raise, because a negative mass is never a valid annotation and
    silently clamping it would hide a data error. Fractional values strictly between
    0 and the first positive bucket minimum map to bucket 0 when the ladder starts at 1 g.
    """
    if value < 0:
        raise ValueError(f"mass must be non-negative, got {value!r}")
    if buckets[0].minimum_g >= 1 and value <= buckets[0].maximum_g:  # type: ignore[operator]
        return 0
    upper_bounds = [bucket.maximum_g for bucket in buckets[:-1]]
    assert all(bound is not None for bound in upper_bounds)
    return bisect.bisect_left(upper_bounds, value)  # type: ignore[arg-type]


def v2_mass_to_bucket(value: float | int) -> MassBucket:
    """Map a positive/measured gram mass to its Contract v2 MassBucket."""
    if value < 0:
        raise ValueError(f"mass must be non-negative, got {value!r}")
    return V2_MASS_BUCKETS[mass_to_bucket_index(value, buckets=V2_MASS_BUCKETS)]


def v2_estimate_within_bucket(estimate_g: int, bucket_label: str) -> bool:
    """Check whether an integer gram estimate lies inside its declared v2 mass_bucket."""
    index = label_to_bucket_index(bucket_label, buckets=V2_MASS_BUCKETS)
    bucket = V2_MASS_BUCKETS[index]
    if estimate_g < bucket.minimum_g:
        return False
    if bucket.maximum_g is not None and estimate_g > bucket.maximum_g:
        return False
    return estimate_g <= MASS_BUCKET_HARD_MAX_G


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

"""Split-conformal intervals for portion mass, so reported ranges are earned.

The production schema requires ``mass_range_g`` with integer ``minimum`` and
``maximum``. ``AGENTS.md`` forbids filling an absent annotation with a guess, so a
2B model must not *invent* that interval. Instead the model emits a point (or
bucketed) estimate and the interval is derived here from a held-out calibration
split with a finite-sample marginal coverage guarantee.

This is split (inductive) conformal prediction with the absolute-residual
nonconformity score. Given ``n`` calibration residuals, the ceiling
``ceil((n + 1) * (1 - alpha))``-th smallest residual yields a marginal coverage of
at least ``1 - alpha`` for exchangeable data. Coverage is *empirical and
measurable*, which turns an unverifiable "is the model honest?" field into a real
metric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


class CalibrationError(ValueError):
    """Raised when calibration cannot produce a statistically valid interval."""


@dataclass(frozen=True)
class ConformalInterval:
    """A closed integer interval in grams plus its provenance."""

    minimum_g: int
    maximum_g: int
    alpha: float
    calibration_size: int
    quantile_rank: int
    absolute_residual_g: float

    @property
    def coverage_level(self) -> float:
        return 1.0 - self.alpha

    def clamp(self, *, hard_maximum_g: int = 3000) -> "ConformalInterval":
        """Clamp into the schema's numeric domain without changing the guarantee claim."""
        minimum = max(0, min(self.minimum_g, hard_maximum_g))
        maximum = max(minimum, min(self.maximum_g, hard_maximum_g))
        return ConformalInterval(
            minimum_g=minimum,
            maximum_g=maximum,
            alpha=self.alpha,
            calibration_size=self.calibration_size,
            quantile_rank=self.quantile_rank,
            absolute_residual_g=self.absolute_residual_g,
        )


def _quantile_rank(calibration_size: int, alpha: float) -> int:
    """Finite-sample rank for the absolute-residual score.

    Returns a 1-based rank into the ascending residual list. ``n`` must be large
    enough that the rank is representable; otherwise no valid interval exists and
    the caller must collect more calibration data rather than reporting a
    narrower interval.
    """
    if not 0.0 < alpha < 1.0:
        raise CalibrationError(f"alpha must lie strictly between 0 and 1, got {alpha!r}")
    if calibration_size < 1:
        raise CalibrationError("calibration requires at least one residual")
    rank = math.ceil((calibration_size + 1) * (1.0 - alpha))
    if rank > calibration_size:
        raise CalibrationError(
            f"{calibration_size} calibration points cannot support coverage "
            f"{1.0 - alpha:.3f}; need at least "
            f"{math.ceil(alpha / (1.0 - alpha))} more point(s)"
        )
    return rank


def fit_absolute_residual_interval(
    absolute_residuals_g: Iterable[float],
    *,
    alpha: float = 0.1,
    minimum_width_g: int = 0,
) -> ConformalInterval:
    """Fit a symmetric split-conformal interval from calibration residuals.

    ``absolute_residuals_g`` must come from a calibration split that was never used
    for training or checkpoint selection. Passing training residuals here would
    invalidate the coverage guarantee and is a leakage error.
    """
    residuals = sorted(float(value) for value in absolute_residuals_g)
    if any(not math.isfinite(value) or value < 0 for value in residuals):
        raise CalibrationError("calibration residuals must be finite and non-negative")
    rank = _quantile_rank(len(residuals), alpha)
    quantile = residuals[rank - 1]
    half_width = max(quantile, float(minimum_width_g))
    return ConformalInterval(
        minimum_g=int(-math.floor(half_width)),
        maximum_g=int(math.floor(half_width)),
        alpha=alpha,
        calibration_size=len(residuals),
        quantile_rank=rank,
        absolute_residual_g=quantile,
    )


def interval_for_prediction(
    point_estimate_g: float,
    calibration: ConformalInterval,
    *,
    hard_maximum_g: int = 3000,
) -> ConformalInterval:
    """Shift a calibrated half-width onto a new point estimate."""
    if not math.isfinite(point_estimate_g):
        raise CalibrationError(f"point estimate must be finite, got {point_estimate_g!r}")
    half_width = float(calibration.absolute_residual_g)
    centered = ConformalInterval(
        minimum_g=int(math.floor(point_estimate_g - half_width)),
        maximum_g=int(math.ceil(point_estimate_g + half_width)),
        alpha=calibration.alpha,
        calibration_size=calibration.calibration_size,
        quantile_rank=calibration.quantile_rank,
        absolute_residual_g=calibration.absolute_residual_g,
    )
    return centered.clamp(hard_maximum_g=hard_maximum_g)


def empirical_coverage(
    point_estimates_g: Sequence[float],
    truths_g: Sequence[float],
    calibration: ConformalInterval,
    *,
    hard_maximum_g: int = 3000,
) -> float:
    """Measured fraction of truths inside their own calibrated interval.

    This is the number that must be reported next to the nominal level. A
    systematic shortfall means the evaluation distribution differs from calibration
    (a real finding), not something to hide by widening intervals after the fact.
    """
    if len(point_estimates_g) != len(truths_g):
        raise CalibrationError("point estimates and truths must be the same length")
    if not point_estimates_g:
        raise CalibrationError("coverage requires at least one example")
    inside = 0
    for point, truth in zip(point_estimates_g, truths_g, strict=True):
        interval = interval_for_prediction(point, calibration, hard_maximum_g=hard_maximum_g)
        if interval.minimum_g <= truth <= interval.maximum_g:
            inside += 1
    return inside / len(point_estimates_g)

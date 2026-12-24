"""Split-conformal intervals for portion mass (additive, log-space, and Mondrian).

The production schema requires calibrated intervals. ``AGENTS.md`` forbids filling an
absent annotation with a guess, so a 2B model emits a point/bucketed estimate and the
deterministic app layer derives calibrated intervals from a held-out calibration split
with finite-sample marginal (or bucket-conditional) coverage guarantees.

Three calibrated methods are provided:
1. Symmetric additive split conformal (baseline, preserved for backward compatibility).
2. Log-space multiplicative split conformal using ``|ln(y + c) - ln(y_hat + c)|``,
   which handles Nutrition5k's heavy-tailed distribution (median 6.6 g, p90 96.2 g)
   without assigning ±60 g intervals to 5 g garnishes.
3. Mondrian bucket-conditional log-conformal, fitting separate quantiles per mass
   stratum with automatic fallback to global calibration for sparse strata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

DEFAULT_LOG_SHIFT_G = 5.0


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
    half_width_g: float | None = None
    method: str = "additive_split"

    @property
    def coverage_level(self) -> float:
        return 1.0 - self.alpha

    @property
    def effective_half_width_g(self) -> float:
        return (
            float(self.half_width_g)
            if self.half_width_g is not None
            else float(self.absolute_residual_g)
        )

    def clamp(self, *, hard_maximum_g: int = 3000) -> ConformalInterval:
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
            half_width_g=self.half_width_g,
            method=self.method,
        )


@dataclass(frozen=True)
class LogConformalCalibration:
    """Fitted split-conformal quantile in shifted log-gram space."""

    alpha: float
    calibration_size: int
    quantile_rank: int
    log_quantile: float
    shift_g: float = DEFAULT_LOG_SHIFT_G
    minimum_width_g: int = 0

    @property
    def coverage_level(self) -> float:
        return 1.0 - self.alpha


@dataclass(frozen=True)
class MondrianConformalCalibration:
    """Bucket/stratum-conditional log-conformal calibration with global fallback."""

    alpha: float
    global_calibration: LogConformalCalibration
    stratum_calibrations: Mapping[str, LogConformalCalibration]
    shift_g: float = DEFAULT_LOG_SHIFT_G
    minimum_width_g: int = 0

    @property
    def coverage_level(self) -> float:
        return 1.0 - self.alpha


def _quantile_rank(calibration_size: int, alpha: float) -> int:
    """Finite-sample rank for split-conformal nonconformity scores."""
    if not 0.0 < alpha < 1.0:
        raise CalibrationError(f"alpha must lie strictly between 0 and 1, got {alpha!r}")
    if calibration_size < 1:
        raise CalibrationError("calibration requires at least one residual")
    rank = math.ceil((calibration_size + 1) * (1.0 - alpha))
    if rank > calibration_size:
        min_required = math.ceil(1.0 / alpha) - 1
        needed = max(1, min_required - calibration_size)
        raise CalibrationError(
            f"{calibration_size} calibration points cannot support coverage "
            f"{1.0 - alpha:.3f}; need at least {needed} more point(s) (minimum {min_required})"
        )
    return rank


def fit_absolute_residual_interval(
    absolute_residuals_g: Iterable[float],
    *,
    alpha: float = 0.1,
    minimum_width_g: int = 0,
) -> ConformalInterval:
    """Fit a symmetric split-conformal interval from calibration residuals."""
    if minimum_width_g < 0:
        raise CalibrationError(f"minimum_width_g must be non-negative, got {minimum_width_g!r}")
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
        half_width_g=half_width,
        method="additive_split",
    )


def interval_for_prediction(
    point_estimate_g: float,
    calibration: ConformalInterval,
    *,
    hard_maximum_g: int = 3000,
) -> ConformalInterval:
    """Shift a calibrated half-width onto a new point estimate (honoring minimum_width_g)."""
    if not math.isfinite(point_estimate_g):
        raise CalibrationError(f"point estimate must be finite, got {point_estimate_g!r}")
    half_width = calibration.effective_half_width_g
    centered = ConformalInterval(
        minimum_g=int(math.floor(point_estimate_g - half_width)),
        maximum_g=int(math.ceil(point_estimate_g + half_width)),
        alpha=calibration.alpha,
        calibration_size=calibration.calibration_size,
        quantile_rank=calibration.quantile_rank,
        absolute_residual_g=calibration.absolute_residual_g,
        half_width_g=half_width,
        method=calibration.method,
    )
    return centered.clamp(hard_maximum_g=hard_maximum_g)


def empirical_coverage(
    point_estimates_g: Sequence[float],
    truths_g: Sequence[float],
    calibration: ConformalInterval,
    *,
    hard_maximum_g: int = 3000,
) -> float:
    """Measured fraction of truths inside their own calibrated additive interval."""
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


def _log_nonconformity_score(point_estimate_g: float, truth_g: float, shift_g: float) -> float:
    if not (math.isfinite(point_estimate_g) and math.isfinite(truth_g)):
        raise CalibrationError("point estimates and truths must be finite")
    if point_estimate_g < 0 or truth_g < 0:
        raise CalibrationError("masses must be non-negative for log-space conformal calibration")
    return abs(math.log(truth_g + shift_g) - math.log(point_estimate_g + shift_g))


def fit_log_residual_conformal(
    point_estimates_g: Sequence[float],
    truths_g: Sequence[float],
    *,
    alpha: float = 0.1,
    shift_g: float = DEFAULT_LOG_SHIFT_G,
    minimum_width_g: int = 0,
) -> LogConformalCalibration:
    """Fit heteroscedastic split-conformal calibration in shifted log-gram space."""
    if shift_g <= 0 or not math.isfinite(shift_g):
        raise CalibrationError(f"shift_g must be finite and positive, got {shift_g!r}")
    if minimum_width_g < 0:
        raise CalibrationError(f"minimum_width_g must be non-negative, got {minimum_width_g!r}")
    if len(point_estimates_g) != len(truths_g):
        raise CalibrationError("point estimates and truths must be the same length")
    scores = sorted(
        _log_nonconformity_score(float(pred), float(truth), shift_g)
        for pred, truth in zip(point_estimates_g, truths_g, strict=True)
    )
    rank = _quantile_rank(len(scores), alpha)
    return LogConformalCalibration(
        alpha=alpha,
        calibration_size=len(scores),
        quantile_rank=rank,
        log_quantile=scores[rank - 1],
        shift_g=shift_g,
        minimum_width_g=minimum_width_g,
    )


def log_interval_for_prediction(
    point_estimate_g: float,
    calibration: LogConformalCalibration,
    *,
    hard_maximum_g: int = 3000,
) -> ConformalInterval:
    """Invert a shifted log-space conformal quantile into an integer gram interval."""
    if not math.isfinite(point_estimate_g) or point_estimate_g < 0:
        raise CalibrationError(
            f"point estimate must be finite and non-negative, got {point_estimate_g!r}"
        )
    shifted = point_estimate_g + calibration.shift_g
    factor = math.exp(calibration.log_quantile)
    low = shifted / factor - calibration.shift_g
    high = shifted * factor - calibration.shift_g
    if calibration.minimum_width_g > 0:
        low = min(low, point_estimate_g - calibration.minimum_width_g)
        high = max(high, point_estimate_g + calibration.minimum_width_g)
    interval = ConformalInterval(
        minimum_g=int(math.floor(low)),
        maximum_g=int(math.ceil(high)),
        alpha=calibration.alpha,
        calibration_size=calibration.calibration_size,
        quantile_rank=calibration.quantile_rank,
        absolute_residual_g=round((high - low) / 2.0, 4),
        half_width_g=round((high - low) / 2.0, 4),
        method="log_multiplicative_split",
    )
    return interval.clamp(hard_maximum_g=hard_maximum_g)


def log_empirical_coverage(
    point_estimates_g: Sequence[float],
    truths_g: Sequence[float],
    calibration: LogConformalCalibration,
    *,
    hard_maximum_g: int = 3000,
) -> float:
    if len(point_estimates_g) != len(truths_g):
        raise CalibrationError("point estimates and truths must be the same length")
    if not point_estimates_g:
        raise CalibrationError("coverage requires at least one example")
    inside = 0
    for point, truth in zip(point_estimates_g, truths_g, strict=True):
        interval = log_interval_for_prediction(point, calibration, hard_maximum_g=hard_maximum_g)
        if interval.minimum_g <= truth <= interval.maximum_g:
            inside += 1
    return inside / len(point_estimates_g)


def fit_mondrian_conformal(
    point_estimates_g: Sequence[float],
    truths_g: Sequence[float],
    strata: Sequence[str],
    *,
    alpha: float = 0.1,
    shift_g: float = DEFAULT_LOG_SHIFT_G,
    minimum_width_g: int = 0,
    min_stratum_size: int | None = None,
) -> MondrianConformalCalibration:
    """Fit Mondrian bucket/stratum-conditional log-conformal calibration."""
    if not (len(point_estimates_g) == len(truths_g) == len(strata)):
        raise CalibrationError("point_estimates_g, truths_g, and strata must have equal length")
    global_cal = fit_log_residual_conformal(
        point_estimates_g,
        truths_g,
        alpha=alpha,
        shift_g=shift_g,
        minimum_width_g=minimum_width_g,
    )
    required_n = max(min_stratum_size or 0, math.ceil(1.0 / alpha) - 1)
    grouped: dict[str, tuple[list[float], list[float]]] = {}
    for pred, truth, stratum in zip(point_estimates_g, truths_g, strata, strict=True):
        preds_list, truths_list = grouped.setdefault(stratum, ([], []))
        preds_list.append(float(pred))
        truths_list.append(float(truth))

    stratum_cals: dict[str, LogConformalCalibration] = {}
    for stratum, (preds_list, truths_list) in grouped.items():
        if len(preds_list) >= required_n:
            stratum_cals[stratum] = fit_log_residual_conformal(
                preds_list,
                truths_list,
                alpha=alpha,
                shift_g=shift_g,
                minimum_width_g=minimum_width_g,
            )
    return MondrianConformalCalibration(
        alpha=alpha,
        global_calibration=global_cal,
        stratum_calibrations=stratum_cals,
        shift_g=shift_g,
        minimum_width_g=minimum_width_g,
    )


def mondrian_interval_for_prediction(
    point_estimate_g: float,
    stratum: str,
    calibration: MondrianConformalCalibration,
    *,
    hard_maximum_g: int = 3000,
) -> ConformalInterval:
    active = calibration.stratum_calibrations.get(stratum, calibration.global_calibration)
    base = log_interval_for_prediction(point_estimate_g, active, hard_maximum_g=hard_maximum_g)
    method = (
        f"mondrian_log_split:{stratum}"
        if stratum in calibration.stratum_calibrations
        else "mondrian_log_split:global_fallback"
    )
    return ConformalInterval(
        minimum_g=base.minimum_g,
        maximum_g=base.maximum_g,
        alpha=base.alpha,
        calibration_size=base.calibration_size,
        quantile_rank=base.quantile_rank,
        absolute_residual_g=base.absolute_residual_g,
        half_width_g=base.half_width_g,
        method=method,
    )


def mondrian_empirical_coverage(
    point_estimates_g: Sequence[float],
    truths_g: Sequence[float],
    strata: Sequence[str],
    calibration: MondrianConformalCalibration,
    *,
    hard_maximum_g: int = 3000,
) -> dict[str, float]:
    if not (len(point_estimates_g) == len(truths_g) == len(strata)):
        raise CalibrationError("point_estimates_g, truths_g, and strata must have equal length")
    if not point_estimates_g:
        raise CalibrationError("coverage requires at least one example")
    hits = 0
    by_stratum_hits: dict[str, int] = {}
    by_stratum_total: dict[str, int] = {}
    for point, truth, stratum in zip(point_estimates_g, truths_g, strata, strict=True):
        interval = mondrian_interval_for_prediction(
            point, stratum, calibration, hard_maximum_g=hard_maximum_g
        )
        inside = int(interval.minimum_g <= truth <= interval.maximum_g)
        hits += inside
        by_stratum_hits[stratum] = by_stratum_hits.get(stratum, 0) + inside
        by_stratum_total[stratum] = by_stratum_total.get(stratum, 0) + 1
    report = {"overall": hits / len(point_estimates_g)}
    for stratum in sorted(by_stratum_total):
        report[f"stratum:{stratum}"] = by_stratum_hits[stratum] / by_stratum_total[stratum]
    return report

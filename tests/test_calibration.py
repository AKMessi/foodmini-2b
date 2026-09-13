"""Tests for mass bucketing and split-conformal portion intervals."""

from __future__ import annotations

import math

import pytest

from foodmini.evaluation.calibration import (
    MASS_BUCKETS,
    bucket_index_to_label,
    bucket_index_to_representative_g,
    bucket_labels,
    build_mass_buckets,
    label_to_bucket_index,
    mass_to_bucket_index,
)
from foodmini.evaluation.conformal import (
    CalibrationError,
    empirical_coverage,
    fit_absolute_residual_interval,
    interval_for_prediction,
)


def test_bucket_ladder_is_contiguous_and_covers_zero() -> None:
    assert MASS_BUCKETS[0].minimum_g == 0
    for previous, current in zip(MASS_BUCKETS, MASS_BUCKETS[1:]):
        assert previous.maximum_g is not None
        assert current.minimum_g == previous.maximum_g + 1
    assert MASS_BUCKETS[-1].maximum_g is None


def test_mass_to_bucket_index_handles_heavy_tail() -> None:
    # Median of the supervised distribution is 6.6 g; p90 is 96.2 g.
    assert mass_to_bucket_index(0) == 0
    assert mass_to_bucket_index(6.6) == 3
    assert mass_to_bucket_index(96.2) == 7
    assert mass_to_bucket_index(3000) == len(MASS_BUCKETS) - 1
    assert mass_to_bucket_index(100) == 7


def test_mass_to_bucket_index_rejects_negative() -> None:
    with pytest.raises(ValueError):
        mass_to_bucket_index(-1)


def test_round_trip_through_representative_is_within_bucket() -> None:
    for value in (0, 1, 2, 7, 19, 55, 149, 601, 2500):
        index = mass_to_bucket_index(value)
        bucket = MASS_BUCKETS[index]
        assert value >= bucket.minimum_g
        if bucket.maximum_g is not None:
            assert value <= bucket.maximum_g
        representative = bucket_index_to_representative_g(index)
        assert representative >= 0


def test_labels_are_unique_and_resolvable() -> None:
    labels = bucket_labels()
    assert len(labels) == len(set(labels))
    for label in labels:
        index = label_to_bucket_index(label)
        assert bucket_index_to_label(index) == label
    with pytest.raises(ValueError):
        label_to_bucket_index("not_a_bucket")


def test_build_mass_buckets_rejects_malformed_input() -> None:
    with pytest.raises(ValueError):
        build_mass_buckets(())
    with pytest.raises(ValueError):
        build_mass_buckets((10, 5))
    with pytest.raises(ValueError):
        build_mass_buckets((-1, 5))


def test_conformal_interval_needs_enough_calibration_points() -> None:
    # alpha=0.1 needs ceil((n+1)*0.9) <= n, i.e. n >= ceil(1/alpha) - 1 = 9.
    with pytest.raises(CalibrationError):
        fit_absolute_residual_interval([1.0] * 8, alpha=0.1)
    # Exactly the minimum sufficient size must be accepted, not rejected.
    interval = fit_absolute_residual_interval([1.0] * 9, alpha=0.1)
    assert interval.quantile_rank == 9
    assert interval.calibration_size == 9


def test_conformal_interval_uses_the_corrected_rank() -> None:
    residuals = [float(index) for index in range(1, 100)]  # 1..99
    interval = fit_absolute_residual_interval(residuals, alpha=0.1)
    # rank = ceil(100 * 0.9) = 90 -> 90th smallest residual is 90.0
    assert interval.quantile_rank == 90
    assert interval.absolute_residual_g == 90.0
    assert interval.calibration_size == 99


def test_conformal_interval_rejects_leaky_input() -> None:
    with pytest.raises(CalibrationError):
        fit_absolute_residual_interval([1.0, -1.0], alpha=0.1)
    with pytest.raises(CalibrationError):
        fit_absolute_residual_interval([1.0, math.inf], alpha=0.1)
    with pytest.raises(CalibrationError):
        fit_absolute_residual_interval([1.0] * 50, alpha=1.5)


def test_interval_for_prediction_is_clamped_and_ordered() -> None:
    calibration = fit_absolute_residual_interval([float(index) for index in range(1, 200)], alpha=0.1)
    low = interval_for_prediction(2.0, calibration)
    assert low.minimum_g == 0
    high = interval_for_prediction(2999.0, calibration)
    assert high.maximum_g == 3000
    assert high.minimum_g <= high.maximum_g


def test_empirical_coverage_of_gaussian_like_residuals_is_near_nominal() -> None:
    import random

    generator = random.Random(20260802)
    calibration_residuals = [abs(generator.gauss(0.0, 10.0)) for _ in range(2000)]
    calibration = fit_absolute_residual_interval(calibration_residuals, alpha=0.1)

    evaluation_residuals = [abs(generator.gauss(0.0, 10.0)) for _ in range(2000)]
    points = [50.0] * len(evaluation_residuals)
    truths = [50.0 + residual for residual in evaluation_residuals]

    coverage = empirical_coverage(points, truths, calibration)
    assert 0.86 <= coverage <= 0.94
    assert calibration.coverage_level == pytest.approx(0.9)

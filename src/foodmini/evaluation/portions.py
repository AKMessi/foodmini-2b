"""Coverage-aware portion metrics for matched, legitimately measured components."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class PortionExample:
    expected_masses_g: dict[str, float]
    predicted_masses_g: dict[str, float]
    expected_total_mass_g: float | None = None
    calorie_weights_kcal_per_g: dict[str, float] | None = None


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def evaluate_portions(examples: list[PortionExample]) -> dict[str, float | int | None]:
    absolute_errors: list[float] = []
    squared_errors: list[float] = []
    expected_values: list[float] = []
    apes: list[float] = []
    smapes: list[float] = []
    apes_20: list[float] = []
    apes_50: list[float] = []
    total_aes: list[float] = []
    total_apes: list[float] = []
    calorie_weighted_errors: list[float] = []
    matched = 0
    eligible = 0

    for example in examples:
        eligible += len(example.expected_masses_g)
        for name, expected in example.expected_masses_g.items():
            if name not in example.predicted_masses_g:
                continue
            predicted = example.predicted_masses_g[name]
            if expected < 0 or predicted < 0:
                raise ValueError("mass values must be non-negative")
            matched += 1
            error = abs(predicted - expected)
            absolute_errors.append(error)
            squared_errors.append(error**2)
            expected_values.append(expected)
            if expected > 0:
                ape = error / expected
                apes.append(ape)
                if expected >= 20:
                    apes_20.append(ape)
                if expected >= 50:
                    apes_50.append(ape)
            denominator = predicted + expected
            if denominator > 0:
                smapes.append(2 * error / denominator)
            if example.calorie_weights_kcal_per_g and name in example.calorie_weights_kcal_per_g:
                calorie_weighted_errors.append(error * example.calorie_weights_kcal_per_g[name])
        if example.expected_total_mass_g is not None:
            predicted_total = sum(example.predicted_masses_g.values())
            total_error = abs(predicted_total - example.expected_total_mass_g)
            total_aes.append(total_error)
            if example.expected_total_mass_g > 0:
                total_apes.append(total_error / example.expected_total_mass_g)

    expected_sum = sum(expected_values)
    return {
        "matched_component_mass_mae_g": _mean(absolute_errors),
        "median_absolute_mass_error_g": _median(absolute_errors),
        "mass_rmse_g": math.sqrt(statistics.fmean(squared_errors)) if squared_errors else None,
        "mass_wape": sum(absolute_errors) / expected_sum if expected_sum else None,
        "mass_smape": _mean(smapes),
        "median_ape": _median(apes),
        "mean_ape_ge_20g": _mean(apes_20),
        "mean_ape_ge_50g": _mean(apes_50),
        "total_meal_mass_mae_g": _mean(total_aes),
        "total_meal_mass_mape": _mean(total_apes),
        "calorie_weighted_mass_error_kcal": _mean(calorie_weighted_errors),
        "mass_scored_components": matched,
        "mass_eligible_components": eligible,
        "mass_scored_coverage": matched / eligible if eligible else 0.0,
    }

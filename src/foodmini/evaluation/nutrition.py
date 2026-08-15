"""Pluggable deterministic nutrition resolution and end-to-end metrics."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class NutritionPer100g:
    calories_kcal: float
    protein_g: float
    carbohydrates_g: float
    fat_g: float


@dataclass(frozen=True)
class NutritionTotals:
    calories_kcal: float
    protein_g: float
    carbohydrates_g: float
    fat_g: float


class NutritionProvider(Protocol):
    def resolve(self, canonical_id: str) -> NutritionPer100g | None: ...


@dataclass(frozen=True)
class NutritionBenchmarkExample:
    components_g: dict[str, float]
    expected: NutritionTotals


class MappingNutritionProvider:
    def __init__(self, values: dict[str, NutritionPer100g]) -> None:
        self.values = values

    def resolve(self, canonical_id: str) -> NutritionPer100g | None:
        return self.values.get(canonical_id)


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * percentile + 0.5)))
    return ordered[index]


def evaluate_nutrition(
    examples: list[NutritionBenchmarkExample], provider: NutritionProvider
) -> dict[str, float | int | None]:
    calorie_errors: list[float] = []
    calorie_apes: list[float] = []
    expected_calories: list[float] = []
    protein_errors: list[float] = []
    carb_errors: list[float] = []
    fat_errors: list[float] = []
    resolved_components = total_components = complete_examples = 0
    for example in examples:
        predicted = NutritionTotals(0, 0, 0, 0)
        complete = True
        for canonical_id, grams in example.components_g.items():
            if grams < 0:
                raise ValueError("component grams must be non-negative")
            total_components += 1
            value = provider.resolve(canonical_id)
            if value is None:
                complete = False
                continue
            resolved_components += 1
            scale = grams / 100
            predicted = NutritionTotals(
                predicted.calories_kcal + value.calories_kcal * scale,
                predicted.protein_g + value.protein_g * scale,
                predicted.carbohydrates_g + value.carbohydrates_g * scale,
                predicted.fat_g + value.fat_g * scale,
            )
        if not complete:
            continue
        complete_examples += 1
        calorie_error = abs(predicted.calories_kcal - example.expected.calories_kcal)
        calorie_errors.append(calorie_error)
        expected_calories.append(example.expected.calories_kcal)
        if example.expected.calories_kcal > 0:
            calorie_apes.append(calorie_error / example.expected.calories_kcal)
        protein_errors.append(abs(predicted.protein_g - example.expected.protein_g))
        carb_errors.append(abs(predicted.carbohydrates_g - example.expected.carbohydrates_g))
        fat_errors.append(abs(predicted.fat_g - example.expected.fat_g))
    expected_sum = sum(expected_calories)
    return {
        "calorie_mae": _mean(calorie_errors),
        "median_calorie_ae": _median(calorie_errors),
        "calorie_wape": sum(calorie_errors) / expected_sum if expected_sum else None,
        "median_calorie_percentage_error": _median(calorie_apes),
        "p90_calorie_percentage_error": _percentile(calorie_apes, 0.9),
        "protein_mae": _mean(protein_errors),
        "carbohydrate_mae": _mean(carb_errors),
        "fat_mae": _mean(fat_errors),
        "nutrition_resolution_coverage": (
            resolved_components / total_components if total_components else 0.0
        ),
        "nutrition_scored_examples": complete_examples,
        "nutrition_total_examples": len(examples),
    }

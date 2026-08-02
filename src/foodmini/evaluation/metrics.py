"""CPU-compatible aggregate and per-example evaluation."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from foodmini.evaluation.safety import catastrophic_reasons
from foodmini.nutrition.grounding import normalize_name
from foodmini.validation import validate_prediction


def _set_scores(expected: set[str], predicted: set[str]) -> tuple[int, int, int]:
    return len(expected & predicted), len(predicted - expected), len(expected - predicted)


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _nutrition(output: dict[str, Any]) -> dict[str, Any] | None:
    value = output.get("direct_nutrition_estimate")
    return value if isinstance(value, dict) else None


@dataclass(frozen=True)
class EvaluationResult:
    aggregate: dict[str, Any]
    per_example: tuple[dict[str, Any], ...]


def evaluate_predictions(records: Iterable[dict[str, Any]]) -> EvaluationResult:
    component_counts = [0, 0, 0]
    ingredient_counts = [0, 0, 0]
    mass_errors: list[float] = []
    mass_pct_errors: list[float] = []
    range_hits: list[float] = []
    nutrition_errors: dict[str, list[float]] = {
        name: [] for name in ("calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fibre_g")
    }
    nutrition_pct: dict[str, list[float]] = {name: [] for name in nutrition_errors}
    database_errors: dict[str, list[float]] = {name: [] for name in nutrition_errors}
    database_pct: dict[str, list[float]] = {name: [] for name in nutrition_errors}
    per_example: list[dict[str, Any]] = []
    valid_json = schema_valid = nonfood_total = nonfood_correct = false_food = catastrophes = 0
    food_total = food_correct = database_resolved = 0
    uncertainty_expected = uncertainty_present = 0
    ingredient_label_examples = 0
    latencies: list[float] = []
    peak_host: list[float] = []
    peak_gpu: list[float] = []

    items = list(records)
    if not items:
        raise ValueError("evaluation requires at least one prediction record")
    for item in items:
        expected = item["expected"]
        predicted = item.get("prediction")
        parse_error = item.get("parse_error")
        if isinstance(predicted, str) and parse_error is None:
            try:
                predicted = json.loads(predicted)
            except json.JSONDecodeError as error:
                parse_error = str(error)
        is_json = parse_error is None and isinstance(predicted, dict)
        valid_json += int(is_json)
        errors = validate_prediction(predicted) if isinstance(predicted, dict) else ["invalid JSON"]
        is_schema_valid = is_json and not errors
        schema_valid += int(is_schema_valid)
        catastrophic = catastrophic_reasons(predicted) if is_json else ["invalid_json"]
        if expected.get("is_food") and isinstance(predicted, dict) and not predicted.get("is_food"):
            catastrophic.append("grounded_food_rejected")
        if not expected.get("is_food") and isinstance(predicted, dict) and predicted.get("is_food"):
            catastrophic.append("non_food_food_hallucination")
        catastrophic = sorted(set(catastrophic))
        catastrophes += int(bool(catastrophic))

        predicted_foods = predicted.get("foods", []) if isinstance(predicted, dict) else []
        expected_foods = expected.get("foods", [])
        expected_names = {normalize_name(food["name"]) for food in expected_foods}
        predicted_names = {
            normalize_name(food.get("name", ""))
            for food in predicted_foods
            if isinstance(food, dict) and food.get("name")
        }
        counts = _set_scores(expected_names, predicted_names)
        component_counts = [a + b for a, b in zip(component_counts, counts, strict=True)]

        if any("visible_ingredients" in food for food in expected_foods):
            ingredient_label_examples += 1
            expected_ingredients = {
                normalize_name(name)
                for food in expected_foods
                for name in food.get("visible_ingredients", [])
            }
            predicted_ingredients = {
                normalize_name(name)
                for food in predicted_foods
                if isinstance(food, dict)
                for name in food.get("visible_ingredients", [])
            }
            counts = _set_scores(expected_ingredients, predicted_ingredients)
            ingredient_counts = [
                a + b for a, b in zip(ingredient_counts, counts, strict=True)
            ]

        predicted_by_name = {
            normalize_name(food.get("name", "")): food
            for food in predicted_foods
            if isinstance(food, dict)
        }
        for food in expected_foods:
            if food.get("estimated_mass_g") is None:
                continue
            match = predicted_by_name.get(normalize_name(food["name"]))
            if not match:
                continue
            actual = float(food["estimated_mass_g"])
            if match.get("estimated_mass_g") is None:
                continue
            estimate = float(match["estimated_mass_g"])
            mass_errors.append(abs(estimate - actual))
            if actual:
                mass_pct_errors.append(abs(estimate - actual) / actual * 100)
            bounds = match.get("mass_range_g")
            if isinstance(bounds, dict) and {"minimum", "maximum"} <= set(bounds):
                range_hits.append(float(bounds["minimum"] <= actual <= bounds["maximum"]))

        expected_nutrition = _nutrition(expected)
        predicted_nutrition = _nutrition(predicted) if isinstance(predicted, dict) else None
        if expected_nutrition and predicted_nutrition:
            for name in nutrition_errors:
                if name not in expected_nutrition or name not in predicted_nutrition:
                    continue
                actual = float(expected_nutrition[name])
                estimate = float(predicted_nutrition[name])
                nutrition_errors[name].append(abs(estimate - actual))
                if actual:
                    nutrition_pct[name].append(abs(estimate - actual) / actual * 100)
        database_nutrition = item.get("database_grounded_nutrition")
        if expected_nutrition and isinstance(database_nutrition, dict):
            database_resolved += 1
            for name in database_errors:
                if name not in expected_nutrition or name not in database_nutrition:
                    continue
                actual = float(expected_nutrition[name])
                estimate = float(database_nutrition[name])
                database_errors[name].append(abs(estimate - actual))
                if actual:
                    database_pct[name].append(abs(estimate - actual) / actual * 100)

        if not expected.get("is_food"):
            nonfood_total += 1
            rejected = isinstance(predicted, dict) and predicted.get("is_food") is False
            nonfood_correct += int(rejected)
            false_food += int(not rejected)
        else:
            food_total += 1
            food_correct += int(isinstance(predicted, dict) and predicted.get("is_food") is True)
        if expected.get("uncertainties"):
            uncertainty_expected += 1
            uncertainty_present += int(bool(predicted and predicted.get("uncertainties")))
        if item.get("latency_seconds") is not None:
            latencies.append(float(item["latency_seconds"]))
        if item.get("peak_host_memory_mb") is not None:
            peak_host.append(float(item["peak_host_memory_mb"]))
        if item.get("peak_gpu_memory_mb") is not None:
            peak_gpu.append(float(item["peak_gpu_memory_mb"]))

        per_example.append(
            {
                "example_id": item["example_id"],
                "valid_json": is_json,
                "schema_valid": is_schema_valid,
                "schema_errors": errors,
                "catastrophic_reasons": catastrophic,
                "expected": expected,
                "prediction": predicted,
                "latency_seconds": item.get("latency_seconds"),
            }
        )

    component_prf = _prf(*component_counts)
    ingredient_prf = _prf(*ingredient_counts)
    count = len(items)
    aggregate = {
        "example_count": count,
        "food_component_precision": component_prf[0],
        "food_component_recall": component_prf[1],
        "food_component_f1": component_prf[2],
        "ingredient_precision": ingredient_prf[0] if ingredient_label_examples else None,
        "ingredient_recall": ingredient_prf[1] if ingredient_label_examples else None,
        "ingredient_f1": ingredient_prf[2] if ingredient_label_examples else None,
        "portion_mass_mae_g": _mean(mass_errors),
        "portion_mass_mape_percent": _mean(mass_pct_errors),
        "mass_range_coverage": _mean(range_hits),
        "calorie_mae": _mean(nutrition_errors["calories_kcal"]),
        "calorie_mape_percent": _mean(nutrition_pct["calories_kcal"]),
        "database_grounded_calorie_mae": _mean(database_errors["calories_kcal"]),
        "database_grounded_calorie_mape_percent": _mean(database_pct["calories_kcal"]),
        "database_grounded_protein_mae_g": _mean(database_errors["protein_g"]),
        "database_grounded_carbohydrate_mae_g": _mean(database_errors["carbohydrates_g"]),
        "database_grounded_fat_mae_g": _mean(database_errors["fat_g"]),
        "database_grounded_fibre_mae_g": _mean(database_errors["fibre_g"]),
        "database_grounded_example_coverage": database_resolved / count,
        "protein_mae_g": _mean(nutrition_errors["protein_g"]),
        "carbohydrate_mae_g": _mean(nutrition_errors["carbohydrates_g"]),
        "fat_mae_g": _mean(nutrition_errors["fat_g"]),
        "fibre_mae_g": _mean(nutrition_errors["fibre_g"]),
        "valid_json_rate": valid_json / count if count else math.nan,
        "schema_valid_rate": schema_valid / count if count else math.nan,
        "non_food_accuracy": nonfood_correct / nonfood_total if nonfood_total else None,
        "food_acceptance_accuracy": food_correct / food_total if food_total else None,
        "food_non_food_accuracy": (food_correct + nonfood_correct) / count,
        "false_non_food_rejection_rate": (
            (food_total - food_correct) / food_total if food_total else None
        ),
        "false_food_detection_rate": false_food / nonfood_total if nonfood_total else None,
        "catastrophic_output_rate": catastrophes / count if count else math.nan,
        "uncertainty_coverage": (
            uncertainty_present / uncertainty_expected if uncertainty_expected else None
        ),
        "mean_inference_latency_seconds": _mean(latencies),
        "peak_gpu_memory_mb": max(peak_gpu) if peak_gpu else None,
        "peak_host_memory_mb": max(peak_host) if peak_host else None,
        "model_or_adapter_size_bytes": next(
            (
                item["model_or_adapter_size_bytes"]
                for item in items
                if item.get("model_or_adapter_size_bytes") is not None
            ),
            None,
        ),
    }
    return EvaluationResult(aggregate=aggregate, per_example=tuple(per_example))

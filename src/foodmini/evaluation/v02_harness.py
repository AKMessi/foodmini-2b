"""Unified machine-readable v0.2 generation evaluation aggregation."""

from __future__ import annotations

import statistics
from typing import Any

from foodmini.canonical_foods import (
    FoodCanonicalizer,
    canonical_component_metrics,
    normalize_food_name,
    strict_component_metrics,
)
from foodmini.evaluation.portions import PortionExample, evaluate_portions
from foodmini.failure_taxonomy import FailureInput, classify_failures, summarize_failures


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * 0.95 + 0.5))]


def _component_names(prediction: dict[str, Any] | None) -> list[str]:
    if not prediction or not isinstance(prediction.get("foods"), list):
        return []
    return [
        str(item["name"])
        for item in prediction["foods"]
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]


def _component_masses(prediction: dict[str, Any] | None) -> dict[str, float]:
    if not prediction or not isinstance(prediction.get("foods"), list):
        return {}
    output: dict[str, float] = {}
    for item in prediction["foods"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        mass = item.get("mass_g")
        if isinstance(mass, int | float) and not isinstance(mass, bool):
            output[item["name"]] = float(mass)
    return output


def evaluate_predictions(
    benchmark: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    canonicalizer: FoodCanonicalizer,
    *,
    runtime_name: str,
) -> dict[str, Any]:
    by_prediction = {str(item["example_id"]): item for item in predictions}
    missing_ids = sorted({str(item["example_id"]) for item in benchmark} - set(by_prediction))
    if missing_ids:
        raise ValueError(f"predictions missing benchmark IDs: {', '.join(missing_ids[:5])}")
    strict_tp = strict_pred = strict_exp = 0
    canonical_tp = canonical_pred = canonical_exp = 0
    unresolved = ambiguous = name_count = 0.0
    food_total = nonfood_total = food_correct = nonfood_correct = 0
    json_valid = schema_valid = semantic_valid = catastrophic = 0
    portions: list[PortionExample] = []
    failures: list[tuple[str, ...]] = []
    latencies: list[float] = []
    retries = crashes = 0
    gpu_peaks: list[float] = []
    host_peaks: list[float] = []

    for expected in benchmark:
        result = by_prediction[str(expected["example_id"])]
        prediction = result.get("prediction")
        parsed = prediction if isinstance(prediction, dict) else None
        json_valid += parsed is not None
        schema_ok = bool(result.get("schema_valid", False))
        semantic_ok = bool(result.get("semantic_valid", False))
        schema_valid += schema_ok
        semantic_valid += semantic_ok
        is_catastrophic = bool(result.get("catastrophic", False))
        catastrophic += is_catastrophic
        expected_food = bool(expected["labels"]["is_food"])
        predicted_food = parsed.get("is_food") if parsed is not None else None
        if expected_food:
            food_total += 1
            food_correct += predicted_food is True
        else:
            nonfood_total += 1
            nonfood_correct += predicted_food is False

        expected_names = [str(item["name"]) for item in expected["labels"]["components"]]
        predicted_names = _component_names(parsed)
        if expected_food:
            strict = strict_component_metrics(expected_names, predicted_names)
            canonical = canonical_component_metrics(expected_names, predicted_names, canonicalizer)
            strict_tp += strict.true_positive
            strict_pred += strict.predicted_count
            strict_exp += strict.expected_count
            canonical_tp += int(canonical["true_positive"])
            canonical_pred += int(canonical["predicted_count"])
            canonical_exp += int(canonical["expected_count"])
            count = len(expected_names) + len(predicted_names)
            name_count += count
            unresolved += float(canonical["unresolved_name_rate"]) * count
            ambiguous += float(canonical["ambiguous_resolution_rate"]) * count

        expected_masses: dict[str, float] = {}
        for component in expected["labels"]["components"]:
            if component["mass_g"] is None:
                continue
            resolution = canonicalizer.resolve(str(component["name"]))
            identity = component.get("canonical_id") or resolution.canonical_id
            key = (
                f"canonical:{identity}"
                if identity
                else f"strict:{normalize_food_name(component['name'])}"
            )
            expected_masses[key] = float(component["mass_g"])
        predicted_masses: dict[str, float] = {}
        for name, mass in _component_masses(parsed).items():
            identity = canonicalizer.resolve(name).canonical_id
            key = f"canonical:{identity}" if identity else f"strict:{normalize_food_name(name)}"
            predicted_masses[key] = mass
        portions.append(
            PortionExample(
                expected_masses,
                predicted_masses,
                expected["labels"].get("total_meal_mass_g"),
            )
        )
        failures.append(
            classify_failures(
                FailureInput(
                    expected_food,
                    predicted_food if isinstance(predicted_food, bool) else None,
                    {
                        str(item["name"]): float(item["mass_g"])
                        for item in expected["labels"]["components"]
                        if item["mass_g"] is not None
                    },
                    _component_masses(parsed),
                    schema_valid=schema_ok,
                    truncated=bool(result.get("truncated", False)),
                    repeated=bool(result.get("repeated", False)),
                    image_ingestion_ok=bool(result.get("image_ingestion_ok", True)),
                    runtime_ok=not bool(result.get("crash", False)),
                    nutrition_unresolved=bool(result.get("nutrition_unresolved", False)),
                ),
                canonicalizer,
            )
        )
        if isinstance(result.get("latency_seconds"), int | float):
            latencies.append(float(result["latency_seconds"]))
        retries += int(result.get("retries", 0))
        crashes += bool(result.get("crash", False))
        if isinstance(result.get("peak_gpu_memory_mb"), int | float):
            gpu_peaks.append(float(result["peak_gpu_memory_mb"]))
        if isinstance(result.get("peak_host_memory_mb"), int | float):
            host_peaks.append(float(result["peak_host_memory_mb"]))

    def scores(tp: int, predicted_count: int, expected_count: int) -> dict[str, float]:
        precision = _rate(tp, predicted_count)
        recall = _rate(tp, expected_count)
        return {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }

    total = len(benchmark)
    correct = food_correct + nonfood_correct
    return {
        "format_version": "foodmini-evaluation-v0.2-alpha",
        "runtime": runtime_name,
        "example_count": total,
        "structure": {
            "json_validity": _rate(json_valid, total),
            "schema_validity": _rate(schema_valid, total),
            "semantic_validity": _rate(semantic_valid, total),
            "catastrophic_output_rate": _rate(catastrophic, total),
        },
        "classification": {
            "food_recall": _rate(food_correct, food_total),
            "non_food_rejection": _rate(nonfood_correct, nonfood_total),
            "accuracy": _rate(correct, total),
        },
        "components": {
            "strict": scores(strict_tp, strict_pred, strict_exp),
            "canonical": {
                **scores(canonical_tp, canonical_pred, canonical_exp),
                "unresolved_name_rate": unresolved / name_count if name_count else 0.0,
                "ambiguous_resolution_rate": ambiguous / name_count if name_count else 0.0,
            },
        },
        "portion": evaluate_portions(portions),
        "failures": summarize_failures(failures),
        "system": {
            "mean_latency_seconds": statistics.fmean(latencies) if latencies else None,
            "p95_latency_seconds": _p95(latencies),
            "peak_gpu_memory_mb": max(gpu_peaks) if gpu_peaks else None,
            "peak_host_memory_mb": max(host_peaks) if host_peaks else None,
            "crashes": crashes,
            "retries": retries,
        },
    }


def evaluate_parity(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> dict[str, float | int]:
    right_by_id = {str(item["example_id"]): item for item in right}
    compared = decision_matches = set_matches = 0
    component_tp = left_components = right_components = 0
    for item in left:
        other = right_by_id.get(str(item["example_id"]))
        if other is None:
            continue
        compared += 1
        left_prediction = item.get("prediction") or {}
        right_prediction = other.get("prediction") or {}
        decision_matches += left_prediction.get("is_food") == right_prediction.get("is_food")
        left_names = set(map(normalize_food_name, _component_names(left_prediction)))
        right_names = set(map(normalize_food_name, _component_names(right_prediction)))
        set_matches += left_names == right_names
        component_tp += len(left_names & right_names)
        left_components += len(left_names)
        right_components += len(right_names)
    precision = _rate(component_tp, right_components)
    recall = _rate(component_tp, left_components)
    return {
        "compared": compared,
        "decision_agreement": _rate(decision_matches, compared),
        "component_set_agreement": _rate(set_matches, compared),
        "component_agreement_f1": (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ),
    }

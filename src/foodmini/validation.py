"""Validate FoodMini structured predictions without loading model weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from foodmini.nutrition.grounding import normalize_name

MAX_TOTAL_MEAL_MASS_G = 6000


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_schema(path: Path | None = None) -> dict[str, Any]:
    schema_path = path or repository_root() / "schemas" / "food_analysis.schema.json"
    with schema_path.open(encoding="utf-8") as handle:
        schema: dict[str, Any] = json.load(handle)
    Draft202012Validator.check_schema(schema)
    return schema


def load_schema_v2(path: Path | None = None) -> dict[str, Any]:
    schema_path = path or repository_root() / "schemas" / "food_analysis_v2.schema.json"
    return load_schema(schema_path)


def load_app_schema_v2(path: Path | None = None) -> dict[str, Any]:
    schema_path = path or repository_root() / "schemas" / "food_analysis_app_v2.schema.json"
    return load_schema(schema_path)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def validate_prediction_v2(
    instance_or_raw: str | dict[str, Any], schema: dict[str, Any] | None = None
) -> list[str]:
    """Validate Contract v2 JSON syntax, duplicate keys, schema, unique names, and bucket match."""
    if isinstance(instance_or_raw, str):
        try:
            instance = json.loads(instance_or_raw, object_pairs_hook=_reject_duplicate_keys)
        except (json.JSONDecodeError, ValueError) as error:
            return [f"json: {error}"]
    else:
        instance = instance_or_raw
    if not isinstance(instance, dict):
        return ["<root>: response is not a JSON object"]

    active_schema = schema or load_schema_v2()
    validator = Draft202012Validator(active_schema)
    errors = [
        f"{'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(instance), key=lambda item: list(item.path))
    ]
    if errors:
        return errors

    if instance["is_food"]:
        from foodmini.evaluation.calibration import v2_estimate_within_bucket

        seen_names: set[str] = set()
        estimated_total = 0
        for index, food in enumerate(instance["foods"]):
            normalized = normalize_name(str(food["name"]))
            if not normalized:
                errors.append(f"foods/{index}/name: empty after normalization")
            elif normalized in seen_names:
                errors.append(f"foods/{index}/name: duplicate food component {normalized!r}")
            else:
                seen_names.add(normalized)
            estimate = int(food["estimated_mass_g"])
            bucket = str(food["mass_bucket"])
            if not v2_estimate_within_bucket(estimate, bucket):
                errors.append(
                    f"foods/{index}/estimated_mass_g: {estimate}g lies outside mass_bucket {bucket!r}"
                )
            estimated_total += estimate
        if estimated_total > MAX_TOTAL_MEAL_MASS_G:
            errors.append(f"foods: total estimated mass exceeds {MAX_TOTAL_MEAL_MASS_G} g")
    return errors


def validate_prediction(
    instance: dict[str, Any], schema: dict[str, Any] | None = None
) -> list[str]:
    """Return all JSON Schema and numeric-order violations."""
    active_schema = schema or load_schema()
    validator = Draft202012Validator(active_schema)
    errors = [
        f"{'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(instance), key=lambda item: list(item.path))
    ]
    if errors:
        return errors

    if instance["is_food"]:
        estimated_total = 0
        maximum_total = 0
        for index, food in enumerate(instance["foods"]):
            minimum = food["mass_range_g"]["minimum"]
            estimate = food["estimated_mass_g"]
            maximum = food["mass_range_g"]["maximum"]
            estimated_total += estimate
            maximum_total += maximum
            if minimum > maximum:
                errors.append(f"foods/{index}/mass_range_g: minimum must not exceed maximum")
            if not minimum <= estimate <= maximum:
                errors.append(
                    f"foods/{index}/estimated_mass_g: estimate must lie inside mass_range_g"
                )
        if estimated_total > MAX_TOTAL_MEAL_MASS_G:
            errors.append(f"foods: total estimated mass exceeds {MAX_TOTAL_MEAL_MASS_G} g")
        if maximum_total > MAX_TOTAL_MEAL_MASS_G:
            errors.append(f"foods: total maximum mass exceeds {MAX_TOTAL_MEAL_MASS_G} g")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--schema", type=Path)
    args = parser.parse_args()

    with args.prediction.open(encoding="utf-8") as handle:
        prediction = json.load(handle)
    errors = validate_prediction(prediction, load_schema(args.schema))
    if errors:
        for error in errors:
            print(error)
        return 1
    print(f"valid: {args.prediction}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

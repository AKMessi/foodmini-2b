"""Validate FoodMini structured predictions without loading model weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

MAX_TOTAL_MEAL_MASS_G = 6000


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_schema(path: Path | None = None) -> dict[str, Any]:
    schema_path = path or repository_root() / "schemas" / "food_analysis.schema.json"
    with schema_path.open(encoding="utf-8") as handle:
        schema: dict[str, Any] = json.load(handle)
    Draft202012Validator.check_schema(schema)
    return schema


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

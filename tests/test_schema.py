from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from foodmini.validation import load_schema, validate_prediction

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["valid_food.json", "valid_non_food.json"])
def test_valid_schema_fixtures(name: str) -> None:
    value = json.loads((ROOT / "schemas/fixtures" / name).read_text(encoding="utf-8"))
    assert validate_prediction(value) == []


@pytest.mark.parametrize(
    "name",
    [
        "invalid_negative_mass.json",
        "invalid_estimate_outside_range.json",
        "invalid_reversed_range.json",
        "invalid_implausible_mass.json",
        "invalid_negative_nutrition.json",
        "invalid_impossible_nutrition.json",
        "invalid_non_food_with_entry.json",
        "invalid_food_empty.json",
        "invalid_total_meal_mass.json",
    ],
)
def test_invalid_schema_fixtures(name: str) -> None:
    value = json.loads((ROOT / "schemas/fixtures" / name).read_text(encoding="utf-8"))
    assert validate_prediction(value)


def test_schema_itself_is_valid() -> None:
    Draft202012Validator.check_schema(load_schema())

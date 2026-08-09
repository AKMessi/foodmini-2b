from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from scripts.validate_mobile_output import load_mobile_schema, validate_mobile_output

ROOT = Path(__file__).resolve().parents[1]


def test_mobile_schema_is_valid_and_strict() -> None:
    schema = load_mobile_schema()
    Draft202012Validator.check_schema(schema)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["foods"]["items"]["additionalProperties"] is False


def test_mobile_positive_and_negative_contract() -> None:
    assert validate_mobile_output(
        {"is_food": True, "foods": [{"name": "rice", "mass_g": 180}]}
    ).semantic_valid
    assert validate_mobile_output({"is_food": False, "foods": []}).semantic_valid


def test_mobile_semantic_invariants() -> None:
    assert not validate_mobile_output({"is_food": True, "foods": []}).semantic_valid
    assert not validate_mobile_output(
        {"is_food": False, "foods": [{"name": "rice", "mass_g": 1}]}
    ).semantic_valid
    assert not validate_mobile_output(
        {"is_food": True, "foods": [{"name": "   ", "mass_g": 10}]}
    ).semantic_valid


def test_mobile_rejects_extra_keys_and_mass_bounds() -> None:
    assert not validate_mobile_output(
        {"is_food": True, "foods": [{"name": "rice", "mass_g": 0}]}
    ).schema_valid
    assert not validate_mobile_output({"is_food": False, "foods": [], "calories": 0}).schema_valid
    assert validate_mobile_output(json.dumps({"is_food": False, "foods": []})).json_valid

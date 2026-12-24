#!/usr/bin/env python3
"""Validate FoodMini mobile JSON syntax, schema, and semantic invariants."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA = ROOT / "schemas/foodmini_mobile_v1.schema.json"


@dataclass(frozen=True)
class ValidationResult:
    json_valid: bool
    schema_valid: bool
    semantic_valid: bool
    value: dict[str, Any] | None
    errors: tuple[str, ...]


def load_mobile_schema(path: Path = DEFAULT_SCHEMA) -> dict[str, Any]:
    schema: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return schema


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _normalize_food_name(value: str) -> str:
    return " ".join(
        "".join(character.lower() if character.isalnum() else " " for character in value).split()
    )


def validate_mobile_output(
    raw: str | dict[str, Any], schema: dict[str, Any] | None = None
) -> ValidationResult:
    errors: list[str] = []
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
        except (json.JSONDecodeError, ValueError) as error:
            return ValidationResult(False, False, False, None, (f"json: {error}",))
    else:
        parsed = raw
    if not isinstance(parsed, dict):
        return ValidationResult(True, False, False, None, ("schema: root is not an object",))

    validator = Draft202012Validator(schema or load_mobile_schema())
    for schema_error in sorted(validator.iter_errors(parsed), key=lambda item: list(item.path)):
        location = ".".join(str(part) for part in schema_error.path) or "$"
        errors.append(f"schema:{location}: {schema_error.message}")
    schema_valid = not errors
    if schema_valid:
        foods = parsed["foods"]
        if parsed["is_food"] is False and foods != []:
            errors.append("semantic: is_food=false requires foods=[]")
        if parsed["is_food"] is True and not foods:
            errors.append("semantic: is_food=true requires at least one food")
        seen_names: set[str] = set()
        for index, food in enumerate(foods):
            normalized = _normalize_food_name(str(food["name"]))
            if not normalized:
                errors.append(
                    f"semantic: foods.{index}.name is empty after whitespace normalization"
                )
            elif normalized in seen_names:
                errors.append(f"semantic: foods.{index}.name duplicates {normalized!r}")
            else:
                seen_names.add(normalized)
    return ValidationResult(True, schema_valid, not errors, parsed, tuple(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON text or a path containing JSON")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    args = parser.parse_args()
    candidate = Path(args.input)
    raw = candidate.read_text(encoding="utf-8") if candidate.is_file() else args.input
    result = validate_mobile_output(raw, load_mobile_schema(args.schema))
    print(json.dumps(asdict(result), indent=2, sort_keys=True))
    return 0 if result.semantic_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())

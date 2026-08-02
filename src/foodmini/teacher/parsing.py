"""Conservative parsing and provenance-visible structural normalization for teacher JSON."""

from __future__ import annotations

import json
from typing import Any


def parse_teacher_response(text: str) -> tuple[dict[str, Any], tuple[str, ...], dict[str, Any]]:
    """Parse one JSON object, allowing only unambiguous structural repairs."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1])
        if stripped.lstrip().startswith("json"):
            stripped = stripped.lstrip()[4:].lstrip()
    start = stripped.find("{")
    if start < 0:
        raise ValueError("teacher response contains no JSON object")
    value, end = json.JSONDecoder().raw_decode(stripped[start:])
    suffix = stripped[start + end :].strip()
    if suffix and not all(character == "}" or character.isspace() for character in suffix):
        raise ValueError("teacher response contains non-JSON trailing content")
    if not isinstance(value, dict):
        raise ValueError("teacher response must be a JSON object")
    original = value
    normalized = json.loads(json.dumps(value))
    changes: list[str] = []
    foods = normalized.get("foods")
    if isinstance(foods, list):
        for index, food in enumerate(foods):
            if not isinstance(food, dict):
                continue
            if isinstance(food.get("name"), str):
                trimmed = food["name"].strip()
                if trimmed != food["name"]:
                    food["name"] = trimmed
                    changes.append(f"foods[{index}].name:trimmed")
            mass_range = food.get("mass_range_g")
            if isinstance(mass_range, list) and len(mass_range) == 2:
                food["mass_range_g"] = {"minimum": mass_range[0], "maximum": mass_range[1]}
                changes.append(f"foods[{index}].mass_range_g:list_to_object")
    nutrition = normalized.get("direct_nutrition_estimate")
    aliases = {
        "total calories": "calories_kcal",
        "calories": "calories_kcal",
        "protein": "protein_g",
        "carbohydrates": "carbohydrates_g",
        "fat": "fat_g",
        "fiber": "fibre_g",
        "fibre": "fibre_g",
    }
    if isinstance(nutrition, dict):
        for source, destination in aliases.items():
            if source in nutrition and destination not in nutrition:
                nutrition[destination] = nutrition.pop(source)
                changes.append(f"direct_nutrition_estimate.{source}:{destination}")
    return normalized, tuple(changes), original

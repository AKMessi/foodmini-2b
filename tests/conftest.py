from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def valid_food() -> dict[str, Any]:
    return json.loads((ROOT / "schemas/fixtures/valid_food.json").read_text(encoding="utf-8"))


@pytest.fixture
def valid_non_food() -> dict[str, Any]:
    return json.loads((ROOT / "schemas/fixtures/valid_non_food.json").read_text(encoding="utf-8"))


def record_dict(**changes: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        "example_id": "example-1",
        "image_path_or_url": "https://example.org/image.jpg",
        "local_image_path": None,
        "sha256": "a" * 64,
        "perceptual_hash": None,
        "source_dataset": "synthetic-test",
        "source_revision": "v1",
        "source_split": "train",
        "licence": "CC0-1.0",
        "provenance_url": "https://example.org/dataset",
        "permitted_usage_notes": "Synthetic unit-test record.",
        "creator": "FoodMini test suite",
        "task_type": "food_analysis",
        "label_class": "gold",
        "food_labels": [
            {
                "name": "test rice",
                "estimated_mass_g": 100,
                "mass_minimum_g": 80,
                "mass_maximum_g": 120,
                "visible_ingredients": ["rice"],
                "cooking_method": "boiled",
                "confidence": "high",
            }
        ],
        "ingredient_labels": ["rice"],
        "component_masses_g": {"test rice": 100},
        "nutrition_labels": {
            "calories_kcal": 130,
            "protein_g": 3,
            "carbohydrates_g": 28,
            "fat_g": 1,
            "fibre_g": 1,
        },
        "is_non_food": False,
        "role": "train",
        "intended_smoke_role": None,
    }
    value.update(changes)
    return value

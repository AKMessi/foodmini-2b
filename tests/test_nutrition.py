from __future__ import annotations

from pathlib import Path

from foodmini.nutrition.grounding import load_reference, normalize_name

ROOT = Path(__file__).resolve().parents[1]


def test_normalized_alias_and_arithmetic() -> None:
    reference = load_reference(ROOT / "data/nutrition_reference_test.json")
    result = reference.calculate([{"name": "Synthetic-Rice", "state": "cooked", "mass_g": 150}])
    assert result.totals["calories_kcal"] == 195
    assert result.totals["carbohydrates_g"] == 42
    assert not result.unresolved_foods


def test_raw_and_cooked_are_distinct() -> None:
    reference = load_reference(ROOT / "data/nutrition_reference_test.json")
    cooked = reference.calculate([{"name": "test rice", "state": "cooked", "mass_g": 100}])
    raw = reference.calculate([{"name": "test rice", "state": "raw", "mass_g": 100}])
    assert cooked.totals["calories_kcal"] != raw.totals["calories_kcal"]


def test_unresolved_food_is_reported() -> None:
    reference = load_reference(ROOT / "data/nutrition_reference_test.json")
    result = reference.calculate([{"name": "unknown", "state": "cooked", "mass_g": 10}])
    assert result.unresolved_foods == ("unknown",)
    assert normalize_name("  Test-RICE ") == "test rice"

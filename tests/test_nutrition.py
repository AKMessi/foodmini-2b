from __future__ import annotations

from pathlib import Path

from foodmini.nutrition.grounding import load_reference, normalize_name
from scripts.enrich_database_nutrition import calculate, match_food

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


def test_conservative_fuzzy_lookup_rejects_ambiguous_matches() -> None:
    entries = [
        {"name": "Rice, brown, cooked", "fdc_id": 1, "per_100g": {"calories_kcal": 120}},
        {"name": "Rice, white, cooked", "fdc_id": 2, "per_100g": {"calories_kcal": 130}},
    ]
    match, _score = match_food("rice", entries)
    assert match is None


def test_database_nutrition_scales_an_unambiguous_match() -> None:
    entries = [
        {
            "name": "Nuts, almonds, whole, raw",
            "fdc_id": 3,
            "per_100g": {"calories_kcal": 600, "protein_g": 20},
        },
        {"name": "Apples, raw", "fdc_id": 4, "per_100g": {"calories_kcal": 50}},
    ]
    prediction = {
        "is_food": True,
        "foods": [{"name": "almonds", "estimated_mass_g": 25}],
    }
    nutrition, lookup = calculate(prediction, entries)
    assert nutrition == {"calories_kcal": 150.0, "protein_g": 5.0}
    assert lookup["resolved"][0]["fdc_id"] == 3

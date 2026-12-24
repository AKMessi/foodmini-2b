"""Tests for the deterministic multi-stage USDA FoodData Central entity-linker."""

from __future__ import annotations

from pathlib import Path

from jsonschema import Draft202012Validator

from foodmini.evaluation.conformal import fit_log_residual_conformal
from foodmini.nutrition.linker import (
    UsdaEntityLinker,
    enrich_v2_prediction,
    extract_query_and_state,
)
from foodmini.validation import load_app_schema_v2

ROOT = Path(__file__).resolve().parents[1]


def test_query_and_state_extraction() -> None:
    assert extract_query_and_state("spinach (raw)") == ("spinach", "raw")
    assert extract_query_and_state("Roasted Potatoes") == ("potatoes", "roasted")
    assert extract_query_and_state("broccoli", "steamed") == ("broccoli", "steamed")


def test_density_cluster_resolves_storage_variants_but_abstains_on_conflict() -> None:
    entries = [
        {
            "fdc_id": 10,
            "name": "Almond milk, unsweetened, plain, refrigerated",
            "state": "as_published",
            "source": "USDA FoodData Central Foundation Foods",
            "per_100g": {"calories_kcal": 15.0, "protein_g": 0.6, "carbohydrates_g": 0.3, "fat_g": 1.2},
        },
        {
            "fdc_id": 11,
            "name": "Almond milk, unsweetened, plain, shelf stable",
            "state": "as_published",
            "source": "USDA FoodData Central Foundation Foods",
            "per_100g": {"calories_kcal": 17.0, "protein_g": 0.6, "carbohydrates_g": 0.4, "fat_g": 1.3},
        },
        {
            "fdc_id": 20,
            "name": "Mystery item, lean, raw",
            "state": "raw",
            "source": "USDA FoodData Central Foundation Foods",
            "per_100g": {"calories_kcal": 80.0, "protein_g": 15.0, "carbohydrates_g": 0.0, "fat_g": 1.5},
        },
        {
            "fdc_id": 21,
            "name": "Mystery item, fried, breaded",
            "state": "fried",
            "source": "USDA FoodData Central Foundation Foods",
            "per_100g": {"calories_kcal": 380.0, "protein_g": 15.0, "carbohydrates_g": 22.0, "fat_g": 26.0},
        },
    ]
    linker = UsdaEntityLinker(entries)
    almond_milk = linker.link("almond milk")
    assert almond_milk is not None
    assert almond_milk.fdc_id in {10, 11}
    assert "density_cluster" in almond_milk.match_stage

    conflict = linker.link("mystery item")
    assert conflict is None


def test_linker_beats_legacy_foundation_matching_and_enriches_to_valid_app_schema() -> None:
    linker = UsdaEntityLinker.from_json(ROOT / "data/usda_foundation_2026_04_reference.json")
    for food in ("almonds", "broccoli", "carrot", "spinach (raw)", "white rice", "strawberries"):
        match = linker.link(food)
        assert match is not None, f"expected USDA Foundation match for {food}"

    log_cal = fit_log_residual_conformal(
        [50.0, 100.0, 150.0, 80.0, 20.0, 60.0, 120.0, 200.0, 40.0, 90.0],
        [55.0, 92.0, 165.0, 74.0, 24.0, 58.0, 130.0, 185.0, 44.0, 86.0],
        alpha=0.1,
    )
    v2_pred = {
        "is_food": True,
        "ambiguity": "clear",
        "foods": [
            {"name": "broccoli", "mass_bucket": "31-60g", "estimated_mass_g": 45},
            {"name": "unknown_alien_snack", "mass_bucket": "16-30g", "estimated_mass_g": 20},
        ],
    }
    enriched = enrich_v2_prediction(v2_pred, linker, conformal_calibration=log_cal)
    Draft202012Validator(load_app_schema_v2()).validate(enriched)
    assert enriched["nutrition_summary"]["resolved_component_count"] == 1
    assert enriched["unresolved_foods"] == ["unknown_alien_snack"]
    assert enriched["conformal_metadata"]["method"] == "log_multiplicative_split"


def test_enrich_merges_duplicate_component_names_at_app_boundary() -> None:
    linker = UsdaEntityLinker.from_json(ROOT / "data/usda_foundation_2026_04_reference.json")
    dup_pred = {
        "is_food": True,
        "ambiguity": "clear",
        "foods": [
            {"name": "broccoli", "mass_bucket": "31-60g", "estimated_mass_g": 45},
            {"name": "Broccoli", "mass_bucket": "16-30g", "estimated_mass_g": 25},
        ],
    }
    enriched = enrich_v2_prediction(dup_pred, linker)
    Draft202012Validator(load_app_schema_v2()).validate(enriched)
    assert len(enriched["foods"]) == 1
    assert enriched["foods"][0]["estimated_mass_g"] == 70
    assert enriched["foods"][0]["mass_bucket"] == "61-120g"

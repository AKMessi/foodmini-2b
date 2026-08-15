from pathlib import Path

from foodmini.canonical_foods import FoodCanonicalizer
from foodmini.evaluation.nutrition import (
    MappingNutritionProvider,
    NutritionBenchmarkExample,
    NutritionPer100g,
    NutritionTotals,
    evaluate_nutrition,
)
from foodmini.evaluation.v02_harness import evaluate_parity, evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]


def canonicalizer() -> FoodCanonicalizer:
    return FoodCanonicalizer.from_files(
        ROOT / "data/taxonomy/canonical_foods.json", ROOT / "data/taxonomy/food_aliases.json"
    )


def benchmark() -> list[dict]:
    return [
        {
            "example_id": "x",
            "labels": {
                "is_food": True,
                "components": [
                    {
                        "name": "white rice",
                        "canonical_id": "grain.rice.white",
                        "mass_g": 100,
                        "mass_provenance": "measured",
                    }
                ],
                "total_meal_mass_g": 100,
                "nutrition": None,
            },
        }
    ]


def prediction(name: str = "steamed white rice") -> list[dict]:
    return [
        {
            "example_id": "x",
            "prediction": {"is_food": True, "foods": [{"name": name, "mass_g": 110}]},
            "schema_valid": True,
            "semantic_valid": True,
            "latency_seconds": 1.0,
            "retries": 0,
        }
    ]


def test_unified_harness_reports_all_metric_families() -> None:
    result = evaluate_predictions(
        benchmark(), prediction(), canonicalizer(), runtime_name="fixture"
    )
    assert result["components"]["strict"]["f1"] == 0
    assert result["components"]["canonical"]["f1"] == 1
    assert result["portion"]["mass_scored_coverage"] == 1
    assert result["system"]["crashes"] == 0
    assert result["classification"]["food_recall"] == 1


def test_parity_reports_decision_and_component_agreement() -> None:
    assert evaluate_parity(prediction(), prediction())["component_set_agreement"] == 1


def test_nutrition_scores_only_fully_resolved_examples() -> None:
    provider = MappingNutritionProvider({"grain.rice.white": NutritionPer100g(130, 2.7, 28, 0.3)})
    complete = NutritionBenchmarkExample(
        {"grain.rice.white": 100}, NutritionTotals(130, 2.7, 28, 0.3)
    )
    unresolved = NutritionBenchmarkExample({"unknown": 100}, NutritionTotals(50, 1, 1, 1))
    result = evaluate_nutrition([complete, unresolved], provider)
    assert result["calorie_mae"] == 0
    assert result["nutrition_resolution_coverage"] == 0.5
    assert result["nutrition_scored_examples"] == 1

from __future__ import annotations

import copy

from foodmini.evaluation.metrics import evaluate_predictions
from foodmini.evaluation.safety import catastrophic_reasons


def test_evaluation_metrics_for_perfect_predictions(valid_food, valid_non_food) -> None:
    valid_food["foods"][0]["visible_ingredients"] = ["rice"]
    records = [
        {
            "example_id": "food",
            "expected": valid_food,
            "prediction": copy.deepcopy(valid_food),
            "latency_seconds": 0.2,
            "peak_host_memory_mb": 100,
        },
        {
            "example_id": "nonfood",
            "expected": valid_non_food,
            "prediction": copy.deepcopy(valid_non_food),
            "latency_seconds": 0.1,
            "peak_host_memory_mb": 110,
        },
    ]
    metrics = evaluate_predictions(records).aggregate
    assert metrics["food_component_f1"] == 1.0
    assert metrics["ingredient_f1"] == 1.0
    assert metrics["schema_valid_rate"] == 1.0
    assert metrics["non_food_accuracy"] == 1.0
    assert metrics["portion_mass_mae_g"] == 0
    assert metrics["peak_host_memory_mb"] == 110


def test_catastrophic_output_definition(valid_non_food) -> None:
    invalid = copy.deepcopy(valid_non_food)
    invalid["is_food"] = True
    reasons = catastrophic_reasons(invalid)
    assert reasons
    assert any("food_has_no_components" in reason for reason in reasons)

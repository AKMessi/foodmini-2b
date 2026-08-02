from __future__ import annotations

from conftest import record_dict

from foodmini.data.models import ExampleRecord
from foodmini.teacher.prompt import build_teacher_prompt
from foodmini.teacher.validation import calorie_consistency, validate_teacher_output


def test_teacher_accepts_consistent_grounded_output(valid_food) -> None:
    record = ExampleRecord.from_dict(record_dict())
    valid_food["foods"][0]["name"] = "test rice"
    valid_food["foods"][0]["estimated_mass_g"] = 100
    valid_food["foods"][0]["mass_range_g"] = {"minimum": 80, "maximum": 120}
    valid_food["direct_nutrition_estimate"] = {
        "calories_kcal": 130,
        "protein_g": 3,
        "carbohydrates_g": 28,
        "fat_g": 1,
        "fibre_g": 1,
    }
    decision = validate_teacher_output(valid_food, record)
    assert decision.status == "accepted"
    assert decision.food_label_agreement == 1.0


def test_teacher_rejects_schema_failure(valid_food) -> None:
    valid_food["foods"][0]["estimated_mass_g"] = -1
    decision = validate_teacher_output(valid_food)
    assert decision.status == "rejected"
    assert "schema_invalid" in decision.rejection_reasons


def test_calorie_macro_consistency(valid_food) -> None:
    assert calorie_consistency(valid_food) is True
    valid_food["direct_nutrition_estimate"]["calories_kcal"] = 14000
    assert calorie_consistency(valid_food) is False


def test_prompt_does_not_request_chain_of_thought() -> None:
    prompt = build_teacher_prompt().lower()
    assert "do not provide reasoning" in prompt
    assert "visible" in prompt

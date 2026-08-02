from __future__ import annotations

from conftest import record_dict

from foodmini.data.models import ExampleRecord
from foodmini.teacher.parsing import parse_teacher_response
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


def test_teacher_validation_does_not_crash_on_non_object_food_entries(valid_food) -> None:
    valid_food["foods"] = ["almonds"]
    decision = validate_teacher_output(valid_food)
    assert decision.status == "rejected"
    assert decision.schema_valid is False


def test_calorie_macro_consistency(valid_food) -> None:
    assert calorie_consistency(valid_food) is True
    valid_food["direct_nutrition_estimate"]["calories_kcal"] = 14000
    assert calorie_consistency(valid_food) is False


def test_prompt_does_not_request_chain_of_thought() -> None:
    prompt = build_teacher_prompt().lower()
    assert "do not provide reasoning" in prompt
    assert "visible" in prompt
    assert "estimated_mass_g" in prompt
    assert "direct_nutrition_estimate" in prompt
    assert "carbohydrates_g" in prompt


def test_teacher_parser_records_only_structural_normalization() -> None:
    text = (
        '{"is_food":true,"foods":[{"name":" rice ","estimated_mass_g":100,'
        '"mass_range_g":[80,120],"visible_ingredients":[],"cooking_method":"",'
        '"confidence":"medium"}],"uncertainties":[],"direct_nutrition_estimate":'
        '{"total calories":130,"protein":3,"carbohydrates":28,"fat":1,"fibre":1}} }'
    )
    output, changes, original = parse_teacher_response(text)
    assert original["foods"][0]["mass_range_g"] == [80, 120]
    assert output["foods"][0]["name"] == "rice"
    assert output["foods"][0]["mass_range_g"] == {"minimum": 80, "maximum": 120}
    assert output["direct_nutrition_estimate"]["calories_kcal"] == 130
    assert "foods[0].mass_range_g:list_to_object" in changes


def test_teacher_parser_rejects_trailing_prose() -> None:
    try:
        parse_teacher_response('{"is_food": false} explanation')
    except ValueError as error:
        assert "trailing" in str(error)
    else:
        raise AssertionError("trailing prose must not be silently discarded")

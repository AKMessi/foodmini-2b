"""Controlled Phase 2 smoke acceptance checks."""

from __future__ import annotations

from typing import Any

from foodmini.data.models import ExampleRecord
from foodmini.evaluation.safety import catastrophic_reasons
from foodmini.nutrition.grounding import normalize_name
from foodmini.validation import validate_prediction


def _allowed_names(required: dict[str, Any]) -> set[str]:
    values = [required["name"], *required.get("acceptable_aliases", [])]
    return {normalize_name(str(value)) for value in values}


def check_controlled_prediction(
    check: dict[str, Any], prediction: Any, source: ExampleRecord
) -> dict[str, Any]:
    failures: list[str] = []
    schema_errors = validate_prediction(prediction) if isinstance(prediction, dict) else [
        "response is not a JSON object"
    ]
    catastrophic = catastrophic_reasons(prediction)
    foods = prediction.get("foods", []) if isinstance(prediction, dict) else []
    predicted_names = {
        normalize_name(str(item.get("name", ""))): item for item in foods if isinstance(item, dict)
    }

    if check["schema_valid_required"] and schema_errors:
        failures.append("schema_invalid")
    if isinstance(prediction, dict) and prediction.get("is_food") is not check["is_food"]:
        failures.append("food_state_mismatch")
    if len(catastrophic) > int(check["max_catastrophic_flags"]):
        failures.append("catastrophic_flag_limit_exceeded")

    missing_names: list[str] = []
    for required in check.get("required_foods", []):
        if not (_allowed_names(required) & set(predicted_names)):
            missing_names.append(str(required["name"]))
    if missing_names:
        failures.append("required_food_names_missing")

    prohibited_hits: list[str] = []
    for prohibited in check.get("prohibited_food_entries", []):
        normalized = normalize_name(str(prohibited))
        if normalized == "*" and predicted_names:
            prohibited_hits.extend(sorted(predicted_names))
        elif normalized and normalized in predicted_names:
            prohibited_hits.append(normalized)
    if prohibited_hits:
        failures.append("prohibited_food_entry")

    mass_errors: dict[str, float] = {}
    if check.get("mass_accuracy_required"):
        expected_by_name = {normalize_name(food.name): food for food in source.food_labels}
        tolerance = float(check["mass_absolute_tolerance_g"])
        for required in check.get("required_foods", []):
            expected = expected_by_name.get(normalize_name(str(required["name"])))
            match_name = next((_allowed_names(required) & set(predicted_names)).__iter__(), None)
            if expected is None or expected.estimated_mass_g is None or match_name is None:
                failures.append("grounded_mass_match_missing")
                continue
            predicted_mass = predicted_names[match_name].get("estimated_mass_g")
            if not isinstance(predicted_mass, int) or isinstance(predicted_mass, bool):
                failures.append("grounded_mass_not_integer")
                continue
            error = abs(float(predicted_mass) - expected.estimated_mass_g)
            mass_errors[required["name"]] = error
            if error > tolerance:
                failures.append("grounded_mass_tolerance_exceeded")

    return {
        "example_id": check["example_id"],
        "passed": not failures,
        "failures": sorted(set(failures)),
        "schema_errors": schema_errors,
        "catastrophic_reasons": catastrophic,
        "missing_required_food_names": missing_names,
        "prohibited_food_hits": sorted(set(prohibited_hits)),
        "mass_absolute_errors_g": mass_errors,
    }


def controlled_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("controlled smoke evaluation requires at least one result")
    nonfood = [item for item in results if item["example_id"].startswith("nonfood-")]
    schema_valid = sum("schema_invalid" not in item["failures"] for item in results)
    catastrophic = sum(bool(item["catastrophic_reasons"]) for item in results)
    nonfood_passed = sum(item["passed"] for item in nonfood)
    return {
        "controlled_examples": len(results),
        "passed_examples": sum(item["passed"] for item in results),
        "schema_valid_rate": schema_valid / len(results),
        "catastrophic_output_count": catastrophic,
        "non_food_correct": nonfood_passed,
        "non_food_total": len(nonfood),
        "passed": all(item["passed"] for item in results)
        and schema_valid == len(results)
        and catastrophic == 0
        and len(nonfood) == 8
        and nonfood_passed >= 6,
    }

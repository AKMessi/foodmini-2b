"""Conservative filtering and scoring for noisy Food-R1 supervision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from foodmini.data.models import ExampleRecord
from foodmini.evaluation.safety import catastrophic_reasons
from foodmini.nutrition.grounding import normalize_name
from foodmini.validation import validate_prediction


@dataclass(frozen=True)
class TeacherDecision:
    status: str
    teacher_quality_score: float
    schema_valid: bool
    physical_plausible: bool
    range_consistent: bool
    food_label_agreement: float | None
    component_total_consistent: bool | None
    calorie_consistent: bool | None
    catastrophic_output_flags: tuple[str, ...]
    uncertainty_quality: str
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _label_agreement(output: dict[str, Any], record: ExampleRecord | None) -> float | None:
    if record is None or not record.food_labels:
        return None
    gold = {normalize_name(food.name) for food in record.food_labels}
    predicted = {normalize_name(food["name"]) for food in output.get("foods", [])}
    return len(gold & predicted) / len(gold)


def _component_consistency(output: dict[str, Any], record: ExampleRecord | None) -> bool | None:
    if record is None or not record.component_masses_g:
        return None
    gold_total = sum(record.component_masses_g.values())
    predicted_total = sum(food["estimated_mass_g"] for food in output.get("foods", []))
    tolerance = max(50, gold_total * 0.35)
    return abs(predicted_total - gold_total) <= tolerance


def calorie_consistency(output: dict[str, Any]) -> bool | None:
    nutrition = output.get("direct_nutrition_estimate")
    if not nutrition:
        return None
    macro_calories = (
        4 * nutrition["protein_g"] + 4 * nutrition["carbohydrates_g"] + 9 * nutrition["fat_g"]
    )
    stated = nutrition["calories_kcal"]
    return abs(stated - macro_calories) <= max(50, stated * 0.25)


def validate_teacher_output(
    output: dict[str, Any], record: ExampleRecord | None = None
) -> TeacherDecision:
    errors = validate_prediction(output)
    catastrophic = catastrophic_reasons(output)
    schema_valid = not errors
    foods = output.get("foods", []) if isinstance(output, dict) else []
    range_consistent = schema_valid and all(
        food["mass_range_g"]["minimum"]
        <= food["estimated_mass_g"]
        <= food["mass_range_g"]["maximum"]
        for food in foods
    )
    physical = (
        schema_valid
        and all(food["estimated_mass_g"] <= 3000 for food in foods)
        and sum(food["estimated_mass_g"] for food in foods) <= 6000
    )
    agreement = _label_agreement(output, record) if schema_valid else None
    component_consistent = _component_consistency(output, record) if schema_valid else None
    calorie_ok = calorie_consistency(output) if schema_valid else None
    uncertainties = output.get("uncertainties", []) if isinstance(output, dict) else []
    needs_uncertainty = bool(foods) and any(
        isinstance(food, dict) and food.get("confidence") == "low" for food in foods
    )
    uncertainty_quality = "adequate" if (not needs_uncertainty or uncertainties) else "missing"

    reasons: list[str] = []
    if not schema_valid:
        reasons.append("schema_invalid")
    if catastrophic:
        reasons.append("catastrophic_output")
    if agreement is not None and agreement < 0.5:
        reasons.append("poor_food_label_agreement")
    if component_consistent is False:
        reasons.append("component_total_inconsistent")
    if calorie_ok is False:
        reasons.append("calorie_macro_inconsistent")

    score = 1.0
    score -= 0.45 if not schema_valid else 0
    score -= 0.35 if catastrophic else 0
    score -= 0.20 if agreement is not None and agreement < 0.5 else 0
    score -= 0.10 if component_consistent is False else 0
    score -= 0.10 if calorie_ok is False else 0
    score -= 0.05 if uncertainty_quality == "missing" else 0
    score = round(max(0.0, min(1.0, score)), 3)
    if reasons and (not schema_valid or catastrophic or score < 0.6):
        status = "rejected"
    elif reasons or score < 0.85:
        status = "review"
    else:
        status = "accepted"
    return TeacherDecision(
        status=status,
        teacher_quality_score=score,
        schema_valid=schema_valid,
        physical_plausible=physical,
        range_consistent=range_consistent,
        food_label_agreement=agreement,
        component_total_consistent=component_consistent,
        calorie_consistent=calorie_ok,
        catastrophic_output_flags=tuple(catastrophic),
        uncertainty_quality=uncertainty_quality,
        rejection_reasons=tuple(reasons),
    )

"""Central definition of catastrophic structured-output failures."""

from __future__ import annotations

from typing import Any

from foodmini.validation import validate_prediction


def catastrophic_reasons(value: Any) -> list[str]:
    """Return failures unsafe enough to invalidate a production response.

    Catastrophic means unparsable/non-schema output, contradictory food state,
    physically impossible mass/ranges, or impossible nutrition magnitudes.
    Ordinary naming and estimation errors are not catastrophic.
    """
    if not isinstance(value, dict):
        return ["response_not_object"]
    reasons = [f"schema:{error}" for error in validate_prediction(value)]
    if value.get("is_food") is False and value.get("foods"):
        reasons.append("non_food_contains_foods")
    if value.get("is_food") is True and not value.get("foods"):
        reasons.append("food_has_no_components")
    return sorted(set(reasons))

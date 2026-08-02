"""Versioned teacher prompt requesting visible evidence, never hidden reasoning."""

from __future__ import annotations

PROMPT_VERSION = "foodmini-teacher-v1"


def build_teacher_prompt() -> str:
    lines = (
        "Analyze only visible evidence in this image. Return one compact JSON object ",
        "and no prose. Use the supplied schema exactly. Identify every visible food ",
        "component, integer estimated ",
        "grams and a plausible integer minimum/maximum range, visible ingredients, and a cooking ",
        "method only when visually supported. Use an empty cooking_method when unsupported. State ",
        "concise uncertainties. You may include a conservative direct calorie/macronutrient ",
        "estimate. ",
        "For a non-food image return is_food=false, foods=[], uncertainties=[], and ",
        "direct_nutrition_estimate=null. Do not provide reasoning, chain of thought, ",
        "hidden analysis, ",
        "markdown, or facts not supported by the image.",
    )
    return "".join(lines)

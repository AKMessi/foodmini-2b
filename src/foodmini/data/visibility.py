"""Nutrition5k visibility taxonomy, dirty-label quarantine, and commercial license firewall.

Every ingredient observed across the frozen Nutrition5k splits (191 unique labels) is
explicitly classified into one of four auditable classes:
- ``quarantine``: non-food metadata artifacts (``deprecated``, ``plate only``).
- ``not_visible``: invisible cooking fats, dry spices, liquids absorbed into dishes.
- ``partially_visible``: herbs, diced aromatics, toppings, and small condiments.
- ``visible``: visually identifiable plate components (primary recognition target).
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable

from foodmini.nutrition.grounding import normalize_name


class VisibilityClass(str, Enum):
    VISIBLE = "visible"
    PARTIALLY_VISIBLE = "partially_visible"
    NOT_VISIBLE = "not_visible"
    QUARANTINE = "quarantine"


#: Datasets legally barred from entering commercial-clean FoodMini training manifests.
BLOCKED_COMMERCIAL_TRAINING_DATASETS: dict[str, str] = {
    "mm-food-100k": "OpenRAIL-M non-commercial; portion/calorie labels are model-generated",
    "caloriebench-80k": "Inherits MM-Food-100K non-commercial provenance and teacher CoT labels",
    "food-101": "No stated license; third-party Foodspotting images (eval-only)",
    "food-101n": "Explicitly non-commercial research only",
    "food2k": "Gated restrictive agreement; Meituan images",
    "foodseg103": "Apache-2.0 covers code only; images are Recipe1M-derived third-party",
    "foodseg154": "Unresolved third-party image rights; Asian subset non-public",
    "foodinsseg": "CC BY-NC-SA 4.0 (non-commercial)",
    "metafood3d": "CC BY-NC 4.0 (non-commercial, gated)",
    "uecfood-256": "Non-commercial research only",
    "uecfoodpixcomplete": "Non-commercial research only",
    "vireo food-172": "License unverified",
    "vireofood-172": "License unverified",
    "khana": "CC BY-NC-ND 4.0 (non-commercial, no derivatives)",
    "recipe1m": "Third-party scraped blog images; rights unresolved",
    "recipe1m+": "Third-party scraped blog images; rights unresolved",
}

QUARANTINE_LABELS: frozenset[str] = frozenset(
    {
        "deprecated",
        "plate only",
        "bowl only",
        "napkin",
        "utensils",
    }
)

NOT_VISIBLE_LABELS: frozenset[str] = frozenset(
    {
        "olive oil",
        "vegetable oil",
        "oil",
        "salt",
        "pepper",
        "black pepper",
        "garlic",
        "vinegar",
        "lemon juice",
        "mustard",
        "thyme",
        "oregano",
        "soy sauce",
        "vinaigrette",
        "mayonnaise",
        "ginger",
        "caesar dressing",
        "sugar",
        "wine",
        "white wine",
        "milk",
        "cream",
        "butter",
        "buttermilk",
        "flour",
        "syrup",
    }
)

PARTIALLY_VISIBLE_LABELS: frozenset[str] = frozenset(
    {
        "onions",
        "parsley",
        "shallots",
        "cilantro",
        "chive",
        "basil",
        "rosemary",
        "green onions",
        "parmesan cheese",
        "lime",
        "jalapenos",
        "chia seeds",
        "sour cream",
        "pumpkin seeds",
        "sunflower seeds",
        "salsa",
        "ketchup",
        "pesto",
        "raisins",
        "cranberries",
    }
)


def classify_visibility(ingredient_name: str, *, mass_g: float | None = None) -> VisibilityClass:
    """Deterministically classify a ground-truth ingredient's visual observability."""
    norm = normalize_name(ingredient_name)
    if norm in QUARANTINE_LABELS or "deprecated" in norm or norm.endswith("only"):
        return VisibilityClass.QUARANTINE
    if norm in NOT_VISIBLE_LABELS:
        return VisibilityClass.NOT_VISIBLE
    if norm in PARTIALLY_VISIBLE_LABELS:
        # Trace garnishes under 3 g are effectively invisible at mobile resolution.
        if mass_g is not None and mass_g < 3.0:
            return VisibilityClass.NOT_VISIBLE
        return VisibilityClass.PARTIALLY_VISIBLE
    if mass_g is not None and mass_g < 1.5:
        return VisibilityClass.PARTIALLY_VISIBLE
    return VisibilityClass.VISIBLE


def validate_commercial_training_sources(source_datasets: Iterable[str]) -> list[str]:
    """Fail-closed check ensuring no non-commercial/unverified dataset enters training."""
    errors: list[str] = []
    for raw_name in source_datasets:
        norm = raw_name.strip().lower()
        for blocked_key, reason in BLOCKED_COMMERCIAL_TRAINING_DATASETS.items():
            if blocked_key == norm or blocked_key in norm:
                errors.append(
                    f"blocked commercial training source {raw_name!r}: {reason}"
                )
                break
    return sorted(set(errors))

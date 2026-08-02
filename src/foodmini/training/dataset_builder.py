"""Leakage-safe mixture construction for multimodal SFT JSONL."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from foodmini.data.models import ExampleRecord, LabelClass, SplitRole, TaskType
from foodmini.validation import validate_prediction

MIXTURE_BUCKETS = ("gold", "recognition", "teacher", "general", "non_food")


def grounded_output(record: ExampleRecord) -> dict[str, Any]:
    if record.is_non_food:
        return {
            "is_food": False,
            "foods": [],
            "uncertainties": [],
            "direct_nutrition_estimate": None,
        }
    foods = []
    for label in record.food_labels:
        if label.estimated_mass_g is None:
            continue
        foods.append(
            {
                "name": label.name,
                "estimated_mass_g": label.estimated_mass_g,
                "mass_range_g": {
                    "minimum": label.mass_minimum_g,
                    "maximum": label.mass_maximum_g,
                },
                "visible_ingredients": list(label.visible_ingredients),
                "cooking_method": label.cooking_method,
                "confidence": label.confidence,
            }
        )
    nutrition = None
    if record.nutrition_labels is not None:
        nutrition = {key: round(value) for key, value in record.nutrition_labels.__dict__.items()}
    output = {
        "is_food": True,
        "foods": foods,
        "uncertainties": ["Image-only mass estimate; no scale reference."],
        "direct_nutrition_estimate": nutrition,
    }
    errors = validate_prediction(output)
    if errors:
        raise ValueError(f"{record.example_id}: grounded target is invalid: {'; '.join(errors)}")
    return output


def bucket_for(record: ExampleRecord) -> str:
    if record.is_non_food:
        return "non_food"
    if record.label_class == LabelClass.GENERAL:
        return "general"
    if record.label_class == LabelClass.TEACHER:
        return "teacher"
    if record.task_type in {TaskType.FOOD_RECOGNITION, TaskType.FOOD_DECOMPOSITION}:
        return "recognition"
    return "gold"


def build_mixture(
    records: Iterable[ExampleRecord],
    *,
    teacher_outputs: dict[str, dict[str, Any]],
    percentages: dict[str, float],
    total: int,
    seed: int,
) -> list[dict[str, Any]]:
    if set(percentages) != set(MIXTURE_BUCKETS):
        raise ValueError(f"mixture keys must be: {', '.join(MIXTURE_BUCKETS)}")
    if abs(sum(percentages.values()) - 100.0) > 1e-6:
        raise ValueError("mixture percentages must sum to 100")
    if total <= 0:
        raise ValueError("total must be positive")
    pools: dict[str, list[ExampleRecord]] = defaultdict(list)
    for record in records:
        if record.role != SplitRole.TRAIN:
            continue
        pools[bucket_for(record)].append(record)
    rng = random.Random(seed)
    desired = {name: int(total * percentages[name] / 100) for name in MIXTURE_BUCKETS}
    for name in MIXTURE_BUCKETS[: total - sum(desired.values())]:
        desired[name] += 1
    selected: list[dict[str, Any]] = []
    for bucket in MIXTURE_BUCKETS:
        pool = sorted(pools[bucket], key=lambda item: item.example_id)
        rng.shuffle(pool)
        if len(pool) < desired[bucket]:
            raise ValueError(
                f"bucket {bucket!r} has {len(pool)} records but {desired[bucket]} are required"
            )
        for record in pool[: desired[bucket]]:
            if bucket == "teacher":
                teacher = teacher_outputs.get(record.example_id)
                if not teacher or teacher.get("validation", {}).get("status") != "accepted":
                    raise ValueError(
                        f"{record.example_id}: teacher record is absent or not accepted"
                    )
                target = teacher["output"]
            else:
                target = grounded_output(record)
            selected.append(
                {
                    "example_id": record.example_id,
                    "image": record.local_image_path or record.image_path_or_url,
                    "bucket": bucket,
                    "assistant_output": target,
                }
            )
    return sorted(selected, key=lambda item: item["example_id"])

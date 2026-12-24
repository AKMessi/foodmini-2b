"""Leakage-safe mixture construction for multimodal SFT JSONL."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from foodmini.data.models import ExampleRecord, LabelClass, SplitRole, TaskType
from foodmini.training.supervision import (
    MEASURED_TOTAL_FIELD,
    NON_FOOD_BRANCH_FIELDS,
    PRODUCTION_FIELD_PATHS,
    FieldSource,
    GroundedConfidence,
    SupervisionTaskType,
    TrainingSupervisionRecord,
    exact_non_food_target,
)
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
        nutrition = {
            key: round(value)
            for key, value in record.nutrition_labels.__dict__.items()
            if value is not None
        }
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


def _source(
    *,
    record: ExampleRecord,
    target_path: str,
    field_path: str,
    source_kind: str,
    notes: str,
) -> FieldSource:
    return FieldSource(
        target_path=target_path,
        field_path=field_path,
        source_kind=source_kind,
        source_reference=record.provenance_url,
        notes=notes,
    )


def _base_record(
    record: ExampleRecord,
    *,
    task_type: SupervisionTaskType,
    target: dict[str, Any],
    supervised_fields: set[str],
    unsupervised_fields: dict[str, str],
    sources: list[FieldSource],
) -> TrainingSupervisionRecord:
    supervision = TrainingSupervisionRecord(
        example_id=record.example_id,
        task_type=task_type,
        image=record.local_image_path or record.image_path_or_url,
        image_sha256=record.sha256,
        source_dataset=record.source_dataset,
        source_revision=record.source_revision,
        provenance_url=record.provenance_url,
        licence=record.licence,
        grounded_target=target,
        supervised_fields=tuple(sorted(supervised_fields)),
        unsupervised_fields=dict(sorted(unsupervised_fields.items())),
        field_sources=tuple(sources),
        grounded_confidence=GroundedConfidence.HIGH,
    )
    errors = supervision.validate()
    if errors:
        raise ValueError(f"{record.example_id}: {'; '.join(errors)}")
    return supervision


def _recognition_supervision(record: ExampleRecord) -> TrainingSupervisionRecord:
    target = {
        "is_food": True,
        "foods": [{"name": label.name} for label in record.food_labels],
    }
    supervised = {"is_food", "foods[].name"}
    missing_reason = "This recognition-only source does not provide a grounded annotation."
    unsupervised = {
        path: missing_reason
        for path in (PRODUCTION_FIELD_PATHS | {MEASURED_TOTAL_FIELD}) - supervised
    }
    sources = [
        _source(
            record=record,
            target_path="is_food",
            field_path="is_food",
            source_kind="human_verified_food_state",
            notes="Image and source page were reviewed as containing food.",
        )
    ]
    for index, _label in enumerate(record.food_labels):
        sources.append(
            _source(
                record=record,
                target_path=f"foods[{index}].name",
                field_path="foods[].name",
                source_kind="verified_source_label",
                notes="Only the verified food identity is supervised.",
            )
        )
    return _base_record(
        record,
        task_type=SupervisionTaskType.FOOD_RECOGNITION,
        target=target,
        supervised_fields=supervised,
        unsupervised_fields=unsupervised,
        sources=sources,
    )


def _portion_supervision(record: ExampleRecord) -> TrainingSupervisionRecord:
    if record.nutrition_labels is None or not record.component_masses_g:
        raise ValueError(f"{record.example_id}: portion_nutrition requires measured source labels")
    foods = []
    sources = [
        _source(
            record=record,
            target_path="is_food",
            field_path="is_food",
            source_kind="measured_dataset_record",
            notes="Nutrition5k dish record and image establish that this is food.",
        )
    ]
    for index, label in enumerate(record.food_labels):
        if label.estimated_mass_g is None:
            raise ValueError(f"{record.example_id}: measured food label lacks component mass")
        foods.append({"name": label.name, "estimated_mass_g": label.estimated_mass_g})
        sources.extend(
            [
                _source(
                    record=record,
                    target_path=f"foods[{index}].name",
                    field_path="foods[].name",
                    source_kind="measured_dataset_record",
                    notes="Component identity comes from the Nutrition5k dish annotation.",
                ),
                _source(
                    record=record,
                    target_path=f"foods[{index}].estimated_mass_g",
                    field_path="foods[].estimated_mass_g",
                    source_kind="measured_dataset_record",
                    notes=(
                        "Component measurement is serialized to the nearest integer gram by a "
                        "fixed policy; no range is created."
                    ),
                ),
            ]
        )
    measured_total = round(
        record.measured_total_mass_g
        if record.measured_total_mass_g is not None
        else sum(record.component_masses_g.values())
    )
    target: dict[str, Any] = {
        "is_food": True,
        "foods": foods,
        "measured_total_mass_g": measured_total,
    }
    supervised = {
        "is_food",
        "foods[].name",
        "foods[].estimated_mass_g",
        MEASURED_TOTAL_FIELD,
    }
    sources.append(
        _source(
            record=record,
            target_path="measured_total_mass_g",
            field_path=MEASURED_TOTAL_FIELD,
            source_kind=(
                "measured_dataset_record"
                if record.measured_total_mass_g is not None
                else "deterministic_measured_sum"
            ),
            notes=(
                "Value is copied from the source dish-level mass annotation and rounded to the "
                "nearest gram."
                if record.measured_total_mass_g is not None
                else "Sum of measured manifest component masses, rounded to the nearest gram."
            ),
        )
    )
    nutrition = {}
    for name in ("calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fibre_g"):
        value = getattr(record.nutrition_labels, name)
        if value is None:
            continue
        nutrition[name] = value
        field_path = f"direct_nutrition_estimate.{name}"
        supervised.add(field_path)
        sources.append(
            _source(
                record=record,
                target_path=f"measured_nutrition.{name}",
                field_path=field_path,
                source_kind="measured_dataset_record",
                notes="Value is copied from the Nutrition5k dish annotation without imputation.",
            )
        )
    if nutrition:
        target["measured_nutrition"] = nutrition
    unsupervised = {
        "foods[].mass_range_g": (
            "An exact measurement does not justify fabricating an uncertainty interval."
        ),
        "foods[].visible_ingredients": (
            "Nutrition5k ingredient annotations do not prove that each ingredient is visible."
        ),
        "foods[].cooking_method": "Nutrition5k does not provide a grounded cooking-method label.",
        "foods[].confidence": "No fixed output-confidence supervision policy is adopted.",
        "uncertainties": "No grounded uncertainty text annotation is present.",
    }
    for field_path in PRODUCTION_FIELD_PATHS - supervised - set(unsupervised):
        unsupervised[field_path] = "This field is absent from the source annotation."
    return _base_record(
        record,
        task_type=SupervisionTaskType.PORTION_NUTRITION,
        target=target,
        supervised_fields=supervised,
        unsupervised_fields=unsupervised,
        sources=sources,
    )


def _non_food_supervision(record: ExampleRecord) -> TrainingSupervisionRecord:
    target = exact_non_food_target()
    sources = [
        _source(
            record=record,
            target_path=path,
            field_path=path,
            source_kind="human_verified_non_food",
            notes="Exact non-food branch follows from the reviewed non-food image label.",
        )
        for path in ("is_food", "foods", "uncertainties", "direct_nutrition_estimate")
    ]
    return _base_record(
        record,
        task_type=SupervisionTaskType.NON_FOOD,
        target=target,
        supervised_fields=set(NON_FOOD_BRANCH_FIELDS),
        unsupervised_fields={},
        sources=sources,
    )


def build_partial_supervision(
    records: Iterable[ExampleRecord], *, required_role: SplitRole = SplitRole.TRAIN
) -> list[TrainingSupervisionRecord]:
    output: list[TrainingSupervisionRecord] = []
    for record in sorted(records, key=lambda item: item.example_id):
        if record.role != required_role:
            raise ValueError(
                f"{record.example_id}: supervision may contain only {required_role.value}-role data"
            )
        if record.is_non_food:
            output.append(_non_food_supervision(record))
        elif record.component_masses_g:
            output.append(_portion_supervision(record))
        else:
            output.append(_recognition_supervision(record))
    return output


def build_smoke_supervision(records: Iterable[ExampleRecord]) -> list[TrainingSupervisionRecord]:
    output = build_partial_supervision(records)
    counts = {
        task: sum(item.task_type == task for item in output) for task in SupervisionTaskType
    }
    expected = {
        SupervisionTaskType.PORTION_NUTRITION: 3,
        SupervisionTaskType.FOOD_RECOGNITION: 9,
        SupervisionTaskType.NON_FOOD: 8,
        SupervisionTaskType.FULL_FOOD_SCHEMA: 0,
        SupervisionTaskType.FULL_FOOD_V2: 0,
    }
    if counts != expected:
        rendered = {task.value: count for task, count in counts.items()}
        raise ValueError(f"smoke supervision task counts are invalid: {rendered}")
    return output

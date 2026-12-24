"""Typed, fail-closed field-level supervision for incomplete grounded annotations."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from foodmini.data.manifest import read_jsonl_objects
from foodmini.data.models import ExampleRecord

PRODUCTION_FIELD_PATHS = {
    "is_food",
    "foods[].name",
    "foods[].estimated_mass_g",
    "foods[].mass_range_g",
    "foods[].visible_ingredients",
    "foods[].cooking_method",
    "foods[].confidence",
    "uncertainties",
    "direct_nutrition_estimate.calories_kcal",
    "direct_nutrition_estimate.protein_g",
    "direct_nutrition_estimate.carbohydrates_g",
    "direct_nutrition_estimate.fat_g",
    "direct_nutrition_estimate.fibre_g",
}
NON_FOOD_BRANCH_FIELDS = {
    "is_food",
    "foods",
    "uncertainties",
    "direct_nutrition_estimate",
}
V2_PRODUCTION_FIELD_PATHS = {
    "is_food",
    "ambiguity",
    "foods",
    "foods[].name",
    "foods[].mass_bucket",
    "foods[].estimated_mass_g",
    "foods[].cooking_method",
}
MEASURED_TOTAL_FIELD = "measured_total_mass_g"
ALL_SUPERVISION_FIELDS = (
    PRODUCTION_FIELD_PATHS
    | NON_FOOD_BRANCH_FIELDS
    | V2_PRODUCTION_FIELD_PATHS
    | {MEASURED_TOTAL_FIELD}
)
ALLOWED_GROUNDED_SOURCE_KINDS = {
    "human_verified_food_state",
    "verified_source_label",
    "measured_dataset_record",
    "deterministic_measured_sum",
    "deterministic_mass_bucket",
    "grounded_ambiguity_policy",
    "human_verified_non_food",
    "documented_full_schema_policy",
}


class SupervisionTaskType(str, Enum):
    FOOD_RECOGNITION = "food_recognition"
    PORTION_NUTRITION = "portion_nutrition"
    NON_FOOD = "non_food"
    FULL_FOOD_SCHEMA = "full_food_schema"
    FULL_FOOD_V2 = "full_food_v2"


class GroundedConfidence(str, Enum):
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class FieldSource:
    target_path: str
    field_path: str
    source_kind: str
    source_reference: str
    notes: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> FieldSource:
        return cls(**value)


@dataclass(frozen=True)
class TrainingSupervisionRecord:
    example_id: str
    task_type: SupervisionTaskType
    image: str
    image_sha256: str
    source_dataset: str
    source_revision: str | None
    provenance_url: str
    licence: str
    grounded_target: dict[str, Any]
    supervised_fields: tuple[str, ...]
    unsupervised_fields: dict[str, str]
    field_sources: tuple[FieldSource, ...]
    grounded_confidence: GroundedConfidence

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["task_type"] = self.task_type.value
        value["grounded_confidence"] = self.grounded_confidence.value
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TrainingSupervisionRecord:
        known = {item.name for item in cls.__dataclass_fields__.values()}
        extra = sorted(set(value) - known)
        if extra:
            raise ValueError(f"unknown supervision fields: {', '.join(extra)}")
        copied = dict(value)
        copied["task_type"] = SupervisionTaskType(copied["task_type"])
        copied["grounded_confidence"] = GroundedConfidence(copied["grounded_confidence"])
        copied["supervised_fields"] = tuple(copied.get("supervised_fields", ()))
        copied["field_sources"] = tuple(
            FieldSource.from_dict(item) for item in copied.get("field_sources", ())
        )
        record = cls(**copied)
        errors = record.validate()
        if errors:
            raise ValueError("; ".join(errors))
        return record

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.example_id.strip():
            errors.append("example_id is required")
        if not re.fullmatch(r"[0-9a-f]{64}", self.image_sha256):
            errors.append("image_sha256 must be 64 lowercase hexadecimal characters")
        for name, value in {
            "image": self.image,
            "source_dataset": self.source_dataset,
            "provenance_url": self.provenance_url,
            "licence": self.licence,
        }.items():
            if not value.strip():
                errors.append(f"{name} is required")
        supervised = set(self.supervised_fields)
        if len(supervised) != len(self.supervised_fields):
            errors.append("supervised_fields contains duplicates")
        unknown = sorted((supervised | set(self.unsupervised_fields)) - ALL_SUPERVISION_FIELDS)
        if unknown:
            errors.append(f"unknown supervision field paths: {unknown}")
        overlap = sorted(supervised & set(self.unsupervised_fields))
        if overlap:
            errors.append(f"fields cannot be both supervised and unsupervised: {overlap}")
        for path, reason in self.unsupervised_fields.items():
            if not path.strip() or not reason.strip():
                errors.append("every unsupervised field requires a non-empty reason")

        schema_errors = validate_task_target(self.task_type, self.grounded_target)
        errors.extend(f"grounded_target: {item}" for item in schema_errors)
        leaves = flatten_target_leaves(self.grounded_target)
        sources_by_target = {source.target_path: source for source in self.field_sources}
        if len(sources_by_target) != len(self.field_sources):
            errors.append("field_sources contains duplicate target_path values")
        for target_path in leaves:
            semantic = semantic_field_path(self.task_type, target_path)
            if semantic not in supervised:
                errors.append(
                    f"target value {target_path!r} is present but {semantic!r} is not supervised"
                )
            source = sources_by_target.get(target_path)
            if source is None:
                errors.append(f"target value {target_path!r} lacks a source")
            elif source.field_path != semantic:
                errors.append(
                    f"source for {target_path!r} declares {source.field_path!r}, "
                    f"expected {semantic!r}"
                )
            elif not source.source_kind.strip() or not source.source_reference.strip():
                errors.append(f"source for {target_path!r} is incomplete")
            elif source.source_kind not in ALLOWED_GROUNDED_SOURCE_KINDS:
                errors.append(
                    f"source for {target_path!r} uses unapproved source_kind "
                    f"{source.source_kind!r}"
                )
        for source in self.field_sources:
            if source.target_path not in leaves:
                errors.append(f"source refers to absent target value {source.target_path!r}")
            if source.field_path not in supervised:
                errors.append(f"source field {source.field_path!r} is not declared supervised")
        sourced_fields = {source.field_path for source in self.field_sources}
        for field_path in supervised - sourced_fields:
            errors.append(f"supervised field {field_path!r} has no source")
        errors.extend(_task_policy_errors(self))
        return sorted(set(errors))


def _schema_root() -> Path:
    return Path(__file__).resolve().parents[3] / "schemas"


def task_schema_path(task_type: SupervisionTaskType) -> Path:
    if task_type == SupervisionTaskType.FULL_FOOD_SCHEMA:
        return _schema_root() / "food_analysis.schema.json"
    return _schema_root() / "training" / f"{task_type.value}.schema.json"


def validate_task_target(
    task_type: SupervisionTaskType, target: dict[str, Any]
) -> list[str]:
    schema = json.loads(task_schema_path(task_type).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    return [
        f"{'.'.join(str(item) for item in error.absolute_path) or '$'}: {error.message}"
        for error in sorted(
            validator.iter_errors(target), key=lambda item: list(item.absolute_path)
        )
    ]


def flatten_target_leaves(value: Any, path: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        leaves: dict[str, Any] = {}
        for key, item in value.items():
            child = f"{path}.{key}" if path else key
            leaves.update(flatten_target_leaves(item, child))
        return leaves
    if isinstance(value, list):
        if not value:
            return {path: value}
        leaves = {}
        for index, item in enumerate(value):
            leaves.update(flatten_target_leaves(item, f"{path}[{index}]"))
        return leaves
    return {path: value}


def semantic_field_path(task_type: SupervisionTaskType, target_path: str) -> str:
    wildcard = re.sub(r"foods\[\d+\]", "foods[]", target_path)
    if wildcard.startswith("measured_nutrition."):
        return wildcard.replace("measured_nutrition.", "direct_nutrition_estimate.", 1)
    return wildcard


def _task_policy_errors(record: TrainingSupervisionRecord) -> list[str]:
    supervised = set(record.supervised_fields)
    target = record.grounded_target
    errors: list[str] = []
    if record.task_type == SupervisionTaskType.FOOD_RECOGNITION:
        allowed = {"is_food", "foods[].name"}
        forbidden = supervised - allowed
        if forbidden:
            errors.append(f"food_recognition cannot supervise: {sorted(forbidden)}")
    elif record.task_type == SupervisionTaskType.PORTION_NUTRITION:
        forbidden = {
            "foods[].mass_range_g",
            "foods[].visible_ingredients",
            "foods[].cooking_method",
            "foods[].confidence",
            "uncertainties",
        } & supervised
        if forbidden:
            errors.append(
                "portion_nutrition cannot supervise ungrounded fields: "
                f"{sorted(forbidden)}"
            )
        if "fibre_g" not in target.get("measured_nutrition", {}) and (
            "direct_nutrition_estimate.fibre_g" in supervised
        ):
            errors.append("fibre cannot be supervised when absent from measured_nutrition")
    elif record.task_type == SupervisionTaskType.NON_FOOD:
        if target != exact_non_food_target():
            errors.append("non_food target must be the exact complete non-food response")
        if supervised != NON_FOOD_BRANCH_FIELDS:
            errors.append("non_food must supervise exactly the complete non-food branch")
    elif record.task_type == SupervisionTaskType.FULL_FOOD_V2:
        forbidden = supervised - V2_PRODUCTION_FIELD_PATHS
        if forbidden:
            errors.append(f"full_food_v2 cannot supervise non-v2 fields: {sorted(forbidden)}")
        if target.get("is_food") is False and target.get("foods"):
            errors.append("full_food_v2 non-food target must have empty foods")
    return errors


def exact_non_food_target() -> dict[str, Any]:
    return {
        "is_food": False,
        "foods": [],
        "uncertainties": [],
        "direct_nutrition_estimate": None,
    }


def exact_non_food_v2_target(ambiguity: str = "clear") -> dict[str, Any]:
    return {
        "is_food": False,
        "ambiguity": ambiguity,
        "foods": [],
    }


def read_supervision_jsonl(path: Path) -> list[TrainingSupervisionRecord]:
    records = [TrainingSupervisionRecord.from_dict(item) for item in read_jsonl_objects(path)]
    ids = [item.example_id for item in records]
    if len(ids) != len(set(ids)):
        raise ValueError("supervision dataset contains duplicate example_id values")
    return records


def validate_supervision_manifest_inheritance(
    supervision: list[TrainingSupervisionRecord], manifest: list[ExampleRecord]
) -> list[str]:
    errors: list[str] = []
    by_manifest = {item.example_id: item for item in manifest}
    if {item.example_id for item in supervision} != set(by_manifest):
        errors.append("supervision and canonical manifest example_id sets differ")
    for item in supervision:
        source = by_manifest.get(item.example_id)
        if source is None:
            continue
        expected = {
            "image": source.local_image_path or source.image_path_or_url,
            "image_sha256": source.sha256,
            "source_dataset": source.source_dataset,
            "source_revision": source.source_revision,
            "provenance_url": source.provenance_url,
            "licence": source.licence,
        }
        for name, value in expected.items():
            if getattr(item, name) != value:
                errors.append(
                    f"{item.example_id}: inherited {name} differs from canonical manifest"
                )
    return errors

"""Fail-closed v0.2 tasks that never serialize absent supervision."""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_jsonl_objects, write_jsonl_objects


class V02TaskType(str, Enum):
    RECOGNITION_ONLY = "recognition_only"
    RECOGNITION_AND_MASS = "recognition_and_mass"
    NON_FOOD = "non_food"


@dataclass(frozen=True)
class V02TrainingRecord:
    example_id: str
    task_type: V02TaskType
    image: str
    image_sha256: str
    source_dataset: str
    licence: str
    provenance_url: str
    group_id: str
    target: dict[str, Any]
    field_provenance: dict[str, str]
    source_metadata: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> V02TrainingRecord:
        known = set(cls.__dataclass_fields__)
        required = known - {"source_metadata"}
        if set(value) not in (required, known):
            raise ValueError(f"training record fields differ: {sorted(set(value) ^ required)}")
        copied = dict(value)
        copied.setdefault("source_metadata", None)
        copied["task_type"] = V02TaskType(copied["task_type"])
        record = cls(**copied)
        errors = record.validate()
        if errors:
            raise ValueError("; ".join(errors))
        return record

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["task_type"] = self.task_type.value
        if value["source_metadata"] is None:
            del value["source_metadata"]
        return value

    def validate(self) -> list[str]:
        errors: list[str] = []
        for name in (
            "example_id",
            "image",
            "source_dataset",
            "licence",
            "provenance_url",
            "group_id",
        ):
            if not str(getattr(self, name)).strip():
                errors.append(f"{name} is required")
        if not re.fullmatch(r"[0-9a-f]{64}", self.image_sha256):
            errors.append("image_sha256 must be lowercase SHA-256")
        foods = self.target.get("foods")
        if self.task_type == V02TaskType.RECOGNITION_ONLY:
            if set(self.target) != {"foods"} or not isinstance(foods, list) or not foods:
                errors.append("recognition_only target must contain a non-empty foods list only")
            elif any(not isinstance(item, str) or not item.strip() for item in foods):
                errors.append("recognition_only foods must be non-empty strings")
            elif len(foods) != len(set(foods)):
                errors.append("recognition_only foods must be unique")
            if any("mass" in key for key in self.field_provenance):
                errors.append("recognition_only cannot contain mass provenance")
        elif self.task_type == V02TaskType.RECOGNITION_AND_MASS:
            if set(self.target) != {"is_food", "foods"} or self.target.get("is_food") is not True:
                errors.append("recognition_and_mass requires is_food=true and foods only")
            if not isinstance(foods, list) or not foods:
                errors.append("recognition_and_mass requires non-empty foods")
            else:
                for index, item in enumerate(foods):
                    if not isinstance(item, dict) or set(item) != {"name", "mass_g"}:
                        errors.append(f"foods[{index}] must contain exactly name and mass_g")
                    elif (
                        not isinstance(item["mass_g"], int | float)
                        or isinstance(item["mass_g"], bool)
                        or item["mass_g"] < 0
                    ):
                        errors.append(
                            f"foods[{index}].mass_g must be a non-negative measured number"
                        )
        elif self.task_type == V02TaskType.NON_FOOD:
            if self.target != {"is_food": False, "foods": []}:
                errors.append("non_food target must be exactly is_food=false and foods=[]")
        leaves = target_leaf_paths(self.target)
        if set(self.field_provenance) != leaves:
            errors.append("field_provenance must exactly cover every serialized target leaf")
        if any(not value.strip() for value in self.field_provenance.values()):
            errors.append("field provenance references must be non-empty")
        if self.source_metadata is not None and not isinstance(self.source_metadata, dict):
            errors.append("source_metadata must be an object when present")
        return errors


def target_leaf_paths(value: Any, path: str = "") -> set[str]:
    if isinstance(value, dict):
        return {
            leaf
            for key, item in value.items()
            for leaf in target_leaf_paths(item, f"{path}.{key}" if path else key)
        }
    if isinstance(value, list):
        if not value:
            return {path}
        return {
            leaf
            for index, item in enumerate(value)
            for leaf in target_leaf_paths(item, f"{path}[{index}]")
        }
    return {path}


def serialize_target(record: V02TrainingRecord) -> str:
    errors = record.validate()
    if errors:
        raise ValueError("; ".join(errors))
    return json.dumps(record.target, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_v02_training_records(path: Path) -> list[V02TrainingRecord]:
    records = [V02TrainingRecord.from_dict(item) for item in read_jsonl_objects(path)]
    ids = [record.example_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate v0.2 training example IDs")
    return records


def write_v02_training_records(path: Path, records: list[V02TrainingRecord]) -> None:
    write_jsonl_objects(
        path, (record.to_dict() for record in sorted(records, key=lambda x: x.example_id))
    )


def weighted_task_order(
    records: list[V02TrainingRecord], weights: dict[V02TaskType, float], seed: int
) -> list[V02TrainingRecord]:
    if not records:
        return []
    if any(value <= 0 for value in weights.values()):
        raise ValueError("task weights must be positive")
    randomizer = random.Random(seed)
    return sorted(
        records,
        key=lambda record: (
            -(randomizer.random() ** (1.0 / weights.get(record.task_type, 1.0))),
            record.example_id,
        ),
    )


def effective_loss_weights(
    records: list[V02TrainingRecord],
    task_weights: dict[V02TaskType, float],
    *,
    dish_balanced: bool,
    normalize_mean: bool = True,
) -> dict[str, float]:
    """Return task-aware weights with one total semantic unit per measured dish."""
    if any(value <= 0 for value in task_weights.values()):
        raise ValueError("task weights must be positive")
    group_counts: dict[str, int] = {}
    for record in records:
        if record.task_type != V02TaskType.NON_FOOD:
            group_counts[record.group_id] = group_counts.get(record.group_id, 0) + 1
    weights: dict[str, float] = {}
    for record in records:
        weight = task_weights.get(record.task_type, 1.0)
        if dish_balanced and record.task_type != V02TaskType.NON_FOOD:
            weight /= group_counts[record.group_id]
        weights[record.example_id] = weight
    if normalize_mean and weights:
        scale = len(weights) / sum(weights.values())
        weights = {key: value * scale for key, value in weights.items()}
    return weights


def assistant_loss_mask(token_count: int, assistant_start: int) -> list[int]:
    if not 0 <= assistant_start < token_count:
        raise ValueError("assistant boundary must identify at least one target token")
    return [-100] * assistant_start + [1] * (token_count - assistant_start)

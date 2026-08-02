"""Typed canonical records for every image used by FoodMini."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any
from urllib.parse import urlparse

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PERCEPTUAL_HASH_RE = re.compile(r"^[0-9a-f]{16}$")


class StringEnum(str, Enum):
    def __str__(self) -> str:
        return self.value


class TaskType(StringEnum):
    FOOD_ANALYSIS = "food_analysis"
    FOOD_RECOGNITION = "food_recognition"
    FOOD_DECOMPOSITION = "food_decomposition"
    GENERAL_RETENTION = "general_retention"
    NON_FOOD = "non_food"


class LabelClass(StringEnum):
    GOLD = "gold"
    WEAK = "weak"
    TEACHER = "teacher"
    GENERAL = "general"


class SplitRole(StringEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class SmokeRole(StringEnum):
    TRAINING_ONLY = "training_only"
    TRAINING_AND_CONTROLLED = "training_and_controlled"


@dataclass(frozen=True)
class NutritionLabels:
    calories_kcal: float
    protein_g: float
    carbohydrates_g: float
    fat_g: float
    # Some otherwise grounded sources (including Nutrition5k) do not publish
    # fibre. Missing is not zero, so the canonical source record preserves null.
    fibre_g: float | None = None

    def validate(self, prefix: str = "nutrition_labels") -> list[str]:
        errors: list[str] = []
        limits = {
            "calories_kcal": 10000,
            "protein_g": 750,
            "carbohydrates_g": 750,
            "fat_g": 500,
            "fibre_g": 200,
        }
        for name, limit in limits.items():
            value = getattr(self, name)
            if value is None and name == "fibre_g":
                continue
            if not isinstance(value, int | float) or isinstance(value, bool):
                errors.append(f"{prefix}.{name} must be numeric")
            elif value < 0 or value > limit:
                errors.append(f"{prefix}.{name} must be between 0 and {limit}")
        return errors

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> NutritionLabels:
        return cls(**value)


@dataclass(frozen=True)
class FoodComponentLabel:
    name: str
    estimated_mass_g: int | None = None
    mass_minimum_g: int | None = None
    mass_maximum_g: int | None = None
    visible_ingredients: tuple[str, ...] = ()
    cooking_method: str = ""
    confidence: str = "low"

    def validate(self, prefix: str = "food_labels") -> list[str]:
        errors: list[str] = []
        if not self.name.strip():
            errors.append(f"{prefix}.name is required")
        if self.confidence not in {"low", "medium", "high"}:
            errors.append(f"{prefix}.confidence is invalid")
        values = (self.estimated_mass_g, self.mass_minimum_g, self.mass_maximum_g)
        for name, value in zip(
            ("estimated_mass_g", "mass_minimum_g", "mass_maximum_g"), values, strict=True
        ):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
                errors.append(f"{prefix}.{name} must be an integer or null")
            elif value is not None and not 0 <= value <= 3000:
                errors.append(f"{prefix}.{name} must be between 0 and 3000")
        if all(value is not None for value in values):
            estimate, minimum, maximum = values
            assert estimate is not None and minimum is not None and maximum is not None
            if minimum > maximum:
                errors.append(f"{prefix}: minimum mass exceeds maximum")
            if not minimum <= estimate <= maximum:
                errors.append(f"{prefix}: estimated mass is outside its range")
        elif any(value is not None for value in values):
            errors.append(f"{prefix}: mass estimate and both bounds must be provided together")
        return errors

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> FoodComponentLabel:
        copied = dict(value)
        copied["visible_ingredients"] = tuple(copied.get("visible_ingredients", ()))
        return cls(**copied)


@dataclass(frozen=True)
class ExampleRecord:
    example_id: str
    image_path_or_url: str
    local_image_path: str | None
    sha256: str
    perceptual_hash: str | None
    source_dataset: str
    source_revision: str | None
    source_split: str
    licence: str
    provenance_url: str
    permitted_usage_notes: str
    creator: str
    task_type: TaskType
    label_class: LabelClass
    food_labels: tuple[FoodComponentLabel, ...] = ()
    ingredient_labels: tuple[str, ...] = ()
    component_masses_g: dict[str, float] = field(default_factory=dict)
    measured_total_mass_g: float | None = None
    nutrition_labels: NutritionLabels | None = None
    is_non_food: bool = False
    role: SplitRole = SplitRole.TRAIN
    intended_smoke_role: SmokeRole | None = None

    def validate(self) -> list[str]:
        errors: list[str] = []
        required = {
            "example_id": self.example_id,
            "image_path_or_url": self.image_path_or_url,
            "source_dataset": self.source_dataset,
            "source_split": self.source_split,
            "licence": self.licence,
            "provenance_url": self.provenance_url,
            "permitted_usage_notes": self.permitted_usage_notes,
            "creator": self.creator,
        }
        for name, value in required.items():
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{name} is required")
        if self.provenance_url and urlparse(self.provenance_url).scheme not in {"http", "https"}:
            errors.append("provenance_url must be an HTTP(S) URL")
        if not SHA256_RE.fullmatch(self.sha256):
            errors.append("sha256 must be 64 lowercase hexadecimal characters")
        if self.perceptual_hash is not None and not PERCEPTUAL_HASH_RE.fullmatch(
            self.perceptual_hash
        ):
            errors.append("perceptual_hash must be 16 lowercase hexadecimal characters or null")
        for index, food in enumerate(self.food_labels):
            errors.extend(food.validate(f"food_labels[{index}]"))
        known_mass_total = sum(food.estimated_mass_g or 0 for food in self.food_labels)
        if known_mass_total > 6000:
            errors.append("food_labels total estimated mass cannot exceed 6000 g")
        for name, mass in self.component_masses_g.items():
            if not name.strip():
                errors.append("component_masses_g keys must be non-empty")
            if (
                not isinstance(mass, int | float)
                or isinstance(mass, bool)
                or not 0 <= mass <= 3000
            ):
                errors.append(f"component_masses_g[{name!r}] must be numeric from 0 to 3000")
        if self.measured_total_mass_g is not None and (
            not isinstance(self.measured_total_mass_g, int | float)
            or isinstance(self.measured_total_mass_g, bool)
            or not 0 <= self.measured_total_mass_g <= 6000
        ):
            errors.append("measured_total_mass_g must be numeric from 0 to 6000 or null")
        if self.nutrition_labels is not None:
            errors.extend(self.nutrition_labels.validate())
        if self.is_non_food and self.food_labels:
            errors.append("non-food examples cannot contain food_labels")
        if self.is_non_food and self.component_masses_g:
            errors.append("non-food examples cannot contain component_masses_g")
        if self.task_type == TaskType.NON_FOOD and not self.is_non_food:
            errors.append("task_type non_food requires is_non_food=true")
        if self.label_class == LabelClass.GENERAL and self.role != SplitRole.TRAIN:
            errors.append("general retention examples are training-only")
        return errors

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["task_type"] = self.task_type.value
        value["label_class"] = self.label_class.value
        value["role"] = self.role.value
        value["intended_smoke_role"] = (
            self.intended_smoke_role.value if self.intended_smoke_role is not None else None
        )
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ExampleRecord:
        known = {item.name for item in cls.__dataclass_fields__.values()}
        extra = sorted(set(value) - known)
        if extra:
            raise ValueError(f"unknown fields: {', '.join(extra)}")
        copied = dict(value)
        copied["task_type"] = TaskType(copied["task_type"])
        copied["label_class"] = LabelClass(copied["label_class"])
        copied["role"] = SplitRole(copied["role"])
        smoke_role = copied.get("intended_smoke_role")
        copied["intended_smoke_role"] = SmokeRole(smoke_role) if smoke_role is not None else None
        copied["food_labels"] = tuple(
            FoodComponentLabel.from_dict(item) for item in copied.get("food_labels", ())
        )
        copied["ingredient_labels"] = tuple(copied.get("ingredient_labels", ()))
        nutrition = copied.get("nutrition_labels")
        copied["nutrition_labels"] = (
            NutritionLabels.from_dict(nutrition) if nutrition is not None else None
        )
        record = cls(**copied)
        errors = record.validate()
        if errors:
            raise ValueError("; ".join(errors))
        return record

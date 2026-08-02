from __future__ import annotations

import copy

import pytest
from conftest import record_dict

from foodmini.data.models import ExampleRecord
from foodmini.training.dataset_builder import build_mixture


def _records() -> list[ExampleRecord]:
    return [
        ExampleRecord.from_dict(record_dict(example_id="gold", sha256="1" * 64)),
        ExampleRecord.from_dict(
            record_dict(
                example_id="recognition",
                sha256="2" * 64,
                task_type="food_recognition",
                label_class="weak",
            )
        ),
        ExampleRecord.from_dict(
            record_dict(example_id="teacher", sha256="3" * 64, label_class="teacher")
        ),
        ExampleRecord.from_dict(
            record_dict(
                example_id="general",
                sha256="4" * 64,
                task_type="general_retention",
                label_class="general",
            )
        ),
        ExampleRecord.from_dict(
            record_dict(
                example_id="negative",
                sha256="5" * 64,
                task_type="non_food",
                food_labels=[],
                ingredient_labels=[],
                component_masses_g={},
                nutrition_labels=None,
                is_non_food=True,
            )
        ),
        ExampleRecord.from_dict(record_dict(example_id="eval", sha256="6" * 64, role="test")),
    ]


def test_mixture_excludes_evaluation_and_uses_accepted_teacher(valid_food) -> None:
    teacher_output = copy.deepcopy(valid_food)
    teacher_output["foods"][0]["name"] = "test rice"
    result = build_mixture(
        _records(),
        teacher_outputs={
            "teacher": {
                "output": teacher_output,
                "validation": {"status": "accepted"},
            }
        },
        percentages={
            "gold": 20,
            "recognition": 20,
            "teacher": 20,
            "general": 20,
            "non_food": 20,
        },
        total=5,
        seed=7,
    )
    assert {item["example_id"] for item in result} == {
        "gold",
        "recognition",
        "teacher",
        "general",
        "negative",
    }


def test_rejected_teacher_cannot_enter_training(valid_food) -> None:
    with pytest.raises(ValueError, match="not accepted"):
        build_mixture(
            _records(),
            teacher_outputs={
                "teacher": {
                    "output": valid_food,
                    "validation": {"status": "rejected"},
                }
            },
            percentages={
                "gold": 0,
                "recognition": 0,
                "teacher": 100,
                "general": 0,
                "non_food": 0,
            },
            total=1,
            seed=7,
        )

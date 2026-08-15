import pytest

from foodmini.training.v02_records import (
    V02TaskType,
    V02TrainingRecord,
    assistant_loss_mask,
    effective_loss_weights,
    serialize_target,
    weighted_task_order,
)
from scripts.build_nutrition5k_multiview import VideoSource, plan_frames


def record(
    task: V02TaskType, target: dict, provenance: dict[str, str], name: str = "x"
) -> V02TrainingRecord:
    return V02TrainingRecord(
        name,
        task,
        "image.jpg",
        "a" * 64,
        "source",
        "CC BY 4.0",
        "https://example.test",
        "dish-1",
        target,
        provenance,
    )


def test_recognition_only_contains_no_fabricated_mass() -> None:
    item = record(
        V02TaskType.RECOGNITION_ONLY,
        {"foods": ["paneer tikka", "rice"]},
        {"foods[0]": "label", "foods[1]": "label"},
    )
    assert not item.validate()
    assert "mass" not in serialize_target(item)


def test_recognition_only_rejects_mass_even_if_named_as_provenance() -> None:
    item = record(
        V02TaskType.RECOGNITION_ONLY, {"foods": ["rice"]}, {"foods[0]": "label", "mass_g": "guess"}
    )
    assert any("mass" in error for error in item.validate())


def test_measured_record_requires_provenance_for_mass_leaf() -> None:
    item = record(
        V02TaskType.RECOGNITION_AND_MASS,
        {"is_food": True, "foods": [{"name": "rice", "mass_g": 180}]},
        {"is_food": "source", "foods[0].name": "source"},
    )
    assert any("exactly cover" in error for error in item.validate())


def test_non_food_contract_is_exact() -> None:
    item = record(
        V02TaskType.NON_FOOD,
        {"is_food": False, "foods": []},
        {"is_food": "human", "foods": "human"},
    )
    assert not item.validate()


def test_task_mixing_is_deterministic_and_weighted() -> None:
    items = [
        record(
            V02TaskType.NON_FOOD,
            {"is_food": False, "foods": []},
            {"is_food": "x", "foods": "x"},
            str(index),
        )
        for index in range(5)
    ]
    weights = {V02TaskType.NON_FOOD: 1.0}
    assert [x.example_id for x in weighted_task_order(items, weights, 7)] == [
        x.example_id for x in weighted_task_order(items, weights, 7)
    ]


def test_assistant_loss_mask_masks_prompt_only() -> None:
    assert assistant_loss_mask(5, 3) == [-100, -100, -100, 1, 1]
    with pytest.raises(ValueError):
        assistant_loss_mask(5, 5)


def test_effective_loss_weights_balance_views_per_dish() -> None:
    first = record(
        V02TaskType.RECOGNITION_AND_MASS,
        {"is_food": True, "foods": [{"name": "rice", "mass_g": 10}]},
        {"is_food": "x", "foods[0].name": "x", "foods[0].mass_g": "x"},
        "first",
    )
    second = V02TrainingRecord(**{**first.__dict__, "example_id": "second"})
    negative = record(
        V02TaskType.NON_FOOD,
        {"is_food": False, "foods": []},
        {"is_food": "x", "foods": "x"},
        "negative",
    )
    weights = effective_loss_weights(
        [first, second, negative],
        {V02TaskType.RECOGNITION_AND_MASS: 1.0, V02TaskType.NON_FOOD: 4.0},
        dish_balanced=True,
        normalize_mean=False,
    )
    assert weights[first.example_id] + weights[second.example_id] == 1.0
    assert weights[negative.example_id] == 4.0


def test_multiview_plan_is_deterministic_and_grouped() -> None:
    videos = [
        VideoSource(
            "dish-1", "dish-1", f"cam-{index}", f"{index}.mp4", 10, "train", "https://example.test"
        )
        for index in range(4)
    ]
    first = plan_frames(videos, 4)
    assert first == plan_frames(list(reversed(videos)), 4)
    assert len(first) == 4
    assert {item["dish_id"] for item in first} == {"dish-1"}
    assert len({item["timestamp_seconds"] for item in first}) == 4


def test_multiview_plan_rejects_dish_split_leakage() -> None:
    videos = [
        VideoSource("x", "dish", "a", "a.mp4", 10, "train", "https://example.test"),
        VideoSource("x", "dish", "b", "b.mp4", 10, "validation", "https://example.test"),
    ]
    with pytest.raises(ValueError, match="span splits"):
        plan_frames(videos)

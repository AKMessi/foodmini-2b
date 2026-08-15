from __future__ import annotations

from foodmini.training.v02_records import V02TaskType, V02TrainingRecord
from scripts.audit_multiview_dataset import audit_multiview


def record(example_id: str, dhash: str, phash: str) -> V02TrainingRecord:
    return V02TrainingRecord(
        example_id=example_id,
        task_type=V02TaskType.RECOGNITION_AND_MASS,
        image=f"{example_id}.jpg",
        image_sha256=("a" if example_id.endswith("a") else "b") * 64,
        source_dataset="Nutrition5k",
        licence="CC BY 4.0",
        provenance_url="https://example.test/video",
        group_id="n5k-dish_1",
        target={"is_food": True, "foods": [{"name": "rice", "mass_g": 180.0}]},
        field_provenance={
            "is_food": "https://example.test",
            "foods[0].name": "https://example.test",
            "foods[0].mass_g": "https://example.test",
        },
        source_metadata={
            "dish_id": "dish_1",
            "source_split": "rgb_train",
            "source_revision": "revision",
            "source_video_object": f"side_angles/dish_1/{example_id}.h264",
            "source_video_generation": "1",
            "frame_index": 10,
            "frame_timestamp_seconds": 0.4,
            "measured_total_mass_g": 180.0,
            "dhash": dhash,
            "phash": phash,
        },
    )


def source_label() -> dict:
    return {
        "example_id": "n5k-dish_1",
        "component_masses_g": {"rice": 180.0},
        "measured_total_mass_g": 180.0,
        "source_revision": "revision",
        "source_split": "rgb_train",
    }


def test_multiview_audit_accepts_exact_inherited_labels_and_distinct_views() -> None:
    first = record("view-a", "0" * 16, "0" * 16)
    second = record("view-b", "f" * 16, "f" * 16)
    summary, inventory = audit_multiview(
        [first, second], [first], [source_label()], [], check_images=False
    )
    assert summary["passed"]
    assert summary["unique_measured_dishes"] == 1
    assert summary["view_count_distribution"] == {"2": 1}
    assert len(inventory) == 2


def test_multiview_audit_rejects_near_duplicate_views() -> None:
    first = record("view-a", "0" * 16, "0" * 16)
    second = record("view-b", "0" * 16, "0" * 16)
    summary, _ = audit_multiview([first, second], [first], [source_label()], [], check_images=False)
    assert not summary["passed"]
    assert any("near-duplicate" in issue for issue in summary["issues"])


def test_multiview_audit_rejects_validation_dish_crossing() -> None:
    first = record("view-a", "0" * 16, "0" * 16)
    validation = [
        {
            "example_id": "validation",
            "groups": {"dish_id": "n5k-dish_1"},
            "image": {"sha256": "c" * 64, "dhash": "f" * 16, "phash": None},
        }
    ]
    summary, _ = audit_multiview([first], [first], [source_label()], validation, check_images=False)
    assert not summary["passed"]
    assert any("dish_id" in issue for issue in summary["issues"])

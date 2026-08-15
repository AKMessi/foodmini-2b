from pathlib import Path

import pytest

from foodmini.data.models import ExampleRecord, LabelClass, TaskType
from scripts.materialize_v02_images import safe_output, select_required


def fixture_record(example_id: str) -> ExampleRecord:
    return ExampleRecord(
        example_id=example_id,
        image_path_or_url="https://example.test/image.jpg",
        local_image_path=f"data/raw/{example_id}.jpg",
        sha256="a" * 64,
        perceptual_hash=None,
        source_dataset="fixture",
        source_revision=None,
        source_split="train",
        licence="CC BY 4.0",
        provenance_url="https://example.test/source",
        permitted_usage_notes="fixture rights",
        creator="fixture",
        task_type=TaskType.FOOD_ANALYSIS,
        label_class=LabelClass.GOLD,
    )


def test_materializer_selects_exact_required_set() -> None:
    selected = select_required([fixture_record("a"), fixture_record("b")], {"b"})
    assert [record.example_id for record in selected] == ["b"]


def test_materializer_rejects_missing_and_escaping_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absent"):
        select_required([fixture_record("a")], {"b"})
    with pytest.raises(ValueError, match="escapes"):
        safe_output(tmp_path, "../escape.jpg")

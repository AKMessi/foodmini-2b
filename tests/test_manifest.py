from __future__ import annotations

import json

import pytest
from conftest import record_dict

from foodmini.data.manifest import ManifestValidationError, read_manifest, write_manifest
from foodmini.data.models import ExampleRecord


def test_manifest_round_trip_is_deterministic(tmp_path) -> None:
    first = ExampleRecord.from_dict(record_dict(example_id="b"))
    second = ExampleRecord.from_dict(record_dict(example_id="a", sha256="b" * 64))
    path = tmp_path / "manifest.jsonl"
    write_manifest(path, [first, second])
    assert [item.example_id for item in read_manifest(path)] == ["a", "b"]


def test_manifest_reports_line_number(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(record_dict()) + "\n{bad\n", encoding="utf-8")
    with pytest.raises(ManifestValidationError, match=r":2: invalid JSON"):
        read_manifest(path)


def test_manifest_rejects_duplicate_ids(tmp_path) -> None:
    path = tmp_path / "duplicate.jsonl"
    line = json.dumps(record_dict())
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ManifestValidationError, match="duplicate example_id"):
        read_manifest(path)


def test_nonfood_manifest_invariant() -> None:
    with pytest.raises(ValueError, match="non-food examples cannot contain"):
        ExampleRecord.from_dict(record_dict(is_non_food=True, task_type="non_food"))

from __future__ import annotations

import json
import os

import pytest
from conftest import record_dict

from foodmini.data.manifest import (
    ManifestValidationError,
    read_jsonl_objects,
    read_manifest,
    write_jsonl_objects,
    write_manifest,
)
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


def test_atomic_jsonl_write_retries_transient_windows_sharing_error(
    tmp_path, monkeypatch
) -> None:
    destination = tmp_path / "state.jsonl"
    real_replace = os.replace
    calls = 0

    def flaky_replace(source, target):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError("transient sharing violation")
        real_replace(source, target)

    monkeypatch.setattr("foodmini.data.manifest.os.replace", flaky_replace)
    monkeypatch.setattr("foodmini.data.manifest.time.sleep", lambda _delay: None)
    write_jsonl_objects(destination, [{"dish_id": "dish_1"}])
    assert calls == 3
    assert read_jsonl_objects(destination) == [{"dish_id": "dish_1"}]

"""Deterministic JSONL reading and writing for canonical records."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .models import ExampleRecord


class ManifestValidationError(ValueError):
    def __init__(self, path: Path, line_number: int, message: str) -> None:
        super().__init__(f"{path}:{line_number}: {message}")
        self.path = path
        self.line_number = line_number


def read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ManifestValidationError(
                    path, line_number, f"invalid JSON: {error.msg}"
                ) from error
            if not isinstance(value, dict):
                raise ManifestValidationError(path, line_number, "record must be a JSON object")
            records.append(value)
    return records


def read_manifest(path: Path, *, reject_duplicate_ids: bool = True) -> list[ExampleRecord]:
    records: list[ExampleRecord] = []
    seen: dict[str, int] = {}
    for line_number, value in enumerate(read_jsonl_objects(path), 1):
        try:
            record = ExampleRecord.from_dict(value)
        except (KeyError, TypeError, ValueError) as error:
            raise ManifestValidationError(path, line_number, str(error)) from error
        if reject_duplicate_ids and record.example_id in seen:
            raise ManifestValidationError(
                path,
                line_number,
                f"duplicate example_id {record.example_id!r}; "
                f"first seen on record {seen[record.example_id]}",
            )
        seen[record.example_id] = line_number
        records.append(record)
    return records


def _atomic_write_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for line in lines:
                handle.write(line)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # On Windows, a concurrent read or antivirus scan can briefly deny the
        # destination rename even though the temporary file is complete. Keep
        # the write atomic and retry only that transient sharing failure.
        for attempt in range(100):
            try:
                os.replace(temporary_name, path)
                break
            except PermissionError:
                if attempt == 99:
                    raise
                time.sleep(0.05)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_jsonl_objects(path: Path, values: Iterable[dict[str, Any]]) -> None:
    lines = (json.dumps(value, sort_keys=True, separators=(",", ":")) for value in values)
    _atomic_write_lines(path, lines)


def write_manifest(path: Path, records: Iterable[ExampleRecord]) -> None:
    ordered = sorted(records, key=lambda item: item.example_id)
    ids = [record.example_id for record in ordered]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise ValueError(f"duplicate example_id values: {', '.join(duplicates)}")
    for record in ordered:
        errors = record.validate()
        if errors:
            raise ValueError(f"{record.example_id}: {'; '.join(errors)}")
    write_jsonl_objects(path, (record.to_dict() for record in ordered))

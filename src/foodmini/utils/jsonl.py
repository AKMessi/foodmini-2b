"""Append-only resumable JSONL storage."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_jsonl_objects


class AppendOnlyJsonl:
    """Append records once per key and reject conflicting rewrites."""

    def __init__(self, path: Path, key_field: str = "example_id") -> None:
        self.path = path
        self.key_field = key_field
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict[str, Any]] = {}
        if path.exists():
            for record in read_jsonl_objects(path):
                key = str(record.get(key_field, ""))
                if not key:
                    raise ValueError(f"{path}: existing record lacks {key_field}")
                if key in self._records:
                    raise ValueError(f"{path}: duplicate existing key {key!r}")
                self._records[key] = record

    @property
    def keys(self) -> frozenset[str]:
        return frozenset(self._records)

    def contains(self, key: str) -> bool:
        return key in self._records

    def get(self, key: str) -> dict[str, Any] | None:
        return self._records.get(key)

    def append(self, record: dict[str, Any]) -> bool:
        key = str(record.get(self.key_field, ""))
        if not key:
            raise ValueError(f"record lacks {self.key_field}")
        if key in self._records:
            if self._records[key] != record:
                raise ValueError(
                    f"immutable JSONL record {key!r} already exists with different data"
                )
            return False
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._records[key] = record
        return True

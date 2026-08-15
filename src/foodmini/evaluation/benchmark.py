"""v0.2 benchmark loading, validation, and cross-split leakage refusal."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import jsonschema

from foodmini.utils.hashing import hamming_distance


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: record must be an object")
        records.append(value)
    return records


def validate_benchmark(records: list[dict[str, Any]], schema: dict[str, Any]) -> list[str]:
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    errors: list[str] = []
    seen: set[str] = set()
    for index, record in enumerate(records, 1):
        example_id = str(record.get("example_id", f"record-{index}"))
        if example_id in seen:
            errors.append(f"record {index}: duplicate example_id {example_id}")
        seen.add(example_id)
        for error in validator.iter_errors(record):
            location = ".".join(map(str, error.absolute_path)) or "record"
            errors.append(f"{example_id}:{location}: {error.message}")
        labels = record.get("labels", {})
        if labels.get("is_food") is False and labels.get("components"):
            errors.append(f"{example_id}: non-food record has components")
        for component in labels.get("components", []):
            if component.get("mass_g") is not None and not component.get("mass_provenance"):
                errors.append(f"{example_id}: measured mass lacks provenance")
    return errors


def audit_cross_split_leakage(
    split_records: dict[str, list[dict[str, Any]]], *, perceptual_threshold: int = 5
) -> list[str]:
    issues: list[str] = []
    indexes: dict[str, dict[str, set[str]]] = {
        field: defaultdict(set)
        for field in ("example_id", "sha256", "dish_id", "video_id", "source_image_id")
    }
    perceptual: list[tuple[str, str, str, str]] = []
    for split, records in split_records.items():
        for record in records:
            groups = record.get("groups", {})
            image_value = record.get("image", {})
            image = image_value if isinstance(image_value, dict) else {}
            values = {
                "example_id": record.get("example_id"),
                "sha256": image.get("sha256") or record.get("sha256") or record.get("image_sha256"),
                "dish_id": groups.get("dish_id") or record.get("dish_id") or record.get("group_id"),
                "video_id": groups.get("video_id") or record.get("video_id"),
                "source_image_id": groups.get("source_image_id") or record.get("source_image_id"),
            }
            for field, value in values.items():
                if value:
                    indexes[field][str(value)].add(split)
            for kind in ("dhash", "phash"):
                value = image.get(kind) or record.get(kind)
                if value:
                    perceptual.append((split, str(record.get("example_id")), kind, str(value)))
    for field, split_sets in indexes.items():
        for value, splits in split_sets.items():
            if len(splits) > 1:
                issues.append(f"{field} {value!r} appears across {sorted(splits)}")
    for index, first in enumerate(perceptual):
        for second in perceptual[index + 1 :]:
            if first[0] == second[0] or first[2] != second[2]:
                continue
            if hamming_distance(first[3], second[3]) <= perceptual_threshold:
                issues.append(
                    f"near duplicate {first[1]!r}/{second[1]!r} ({first[2]}) across "
                    f"{first[0]!r}/{second[0]!r}"
                )
    return sorted(set(issues))

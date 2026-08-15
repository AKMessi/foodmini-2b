#!/usr/bin/env python3
"""Audit frozen multiview images, labels, grouping, and cross-split leakage."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_jsonl_objects, write_jsonl_objects
from foodmini.evaluation.benchmark import audit_cross_split_leakage
from foodmini.training.v02_records import (
    V02TaskType,
    V02TrainingRecord,
    read_v02_training_records,
)
from foodmini.utils.hashing import dhash_image, hamming_distance, phash_image, sha256_file


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def component_map(record: V02TrainingRecord) -> dict[str, float]:
    return {str(item["name"]): float(item["mass_g"]) for item in record.target["foods"]}


def audit_multiview(
    records: list[V02TrainingRecord],
    baseline: list[V02TrainingRecord],
    source_labels: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    *,
    check_images: bool,
    perceptual_threshold: int = 5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    issues: list[str] = []
    baseline_food = {
        item.group_id: item
        for item in baseline
        if item.task_type == V02TaskType.RECOGNITION_AND_MASS
    }
    baseline_non_food = {
        item.example_id: item for item in baseline if item.task_type == V02TaskType.NON_FOOD
    }
    source_by_group = {str(item["example_id"]): item for item in source_labels}
    food = [item for item in records if item.task_type == V02TaskType.RECOGNITION_AND_MASS]
    non_food = [item for item in records if item.task_type == V02TaskType.NON_FOOD]
    if {item.example_id for item in non_food} != set(baseline_non_food):
        issues.append("non-food example IDs differ from the frozen 108-record baseline")
    for item in non_food:
        expected = baseline_non_food.get(item.example_id)
        if expected and item.to_dict() != expected.to_dict():
            issues.append(f"{item.example_id}: non-food record changed")

    inventory: list[dict[str, Any]] = []
    label_inconsistencies = 0
    hashes: Counter[str] = Counter()
    filenames: Counter[str] = Counter()
    source_objects: dict[str, set[str]] = defaultdict(set)
    within_dish_hashes: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    normalized_train: list[dict[str, Any]] = []
    view_counts: Counter[str] = Counter()
    for item in food:
        metadata = item.source_metadata or {}
        dish_id = str(metadata.get("dish_id", ""))
        view_counts[item.group_id] += 1
        expected = baseline_food.get(item.group_id)
        source = source_by_group.get(item.group_id)
        label_errors: list[str] = []
        if expected is None or source is None:
            label_errors.append("missing frozen baseline/source label")
        else:
            if item.target != expected.target:
                label_errors.append("target differs from frozen training record")
            if item.field_provenance != expected.field_provenance:
                label_errors.append("field provenance differs from frozen training record")
            expected_components = {
                str(name): float(mass) for name, mass in source["component_masses_g"].items()
            }
            if component_map(item) != expected_components:
                label_errors.append("component names/masses differ from measured source")
            if metadata.get("measured_total_mass_g") != source.get("measured_total_mass_g"):
                label_errors.append("total measured mass differs from source")
            if metadata.get("source_revision") != source.get("source_revision"):
                label_errors.append("source revision differs")
            if metadata.get("source_split") != "rgb_train":
                label_errors.append("source split is not rgb_train")
            if dish_id != item.group_id.removeprefix("n5k-"):
                label_errors.append("dish ID does not match group ID")
        if label_errors:
            label_inconsistencies += 1
            issues.extend(f"{item.example_id}: {error}" for error in label_errors)

        image_path = Path(item.image)
        sha256 = item.image_sha256
        dhash = str(metadata.get("dhash", ""))
        phash = str(metadata.get("phash", ""))
        image_bytes: int | None = None
        if check_images:
            if not image_path.is_file():
                issues.append(f"{item.example_id}: selected image missing: {image_path}")
            else:
                image_bytes = image_path.stat().st_size
                actual_sha = sha256_file(image_path)
                actual_dhash = dhash_image(image_path)
                actual_phash = phash_image(image_path)
                if actual_sha != sha256:
                    issues.append(f"{item.example_id}: selected image SHA-256 changed")
                if actual_dhash != dhash:
                    issues.append(f"{item.example_id}: selected image dHash changed")
                if actual_phash != phash:
                    issues.append(f"{item.example_id}: selected image pHash changed")
        hashes[sha256] += 1
        filenames[image_path.name] += 1
        source_object = str(metadata.get("source_video_object", ""))
        source_objects[source_object].add(item.group_id)
        prior = within_dish_hashes[item.group_id]
        for prior_id, prior_dhash, prior_phash in prior:
            if sha256 == prior_id:
                issues.append(f"{item.group_id}: exact duplicate selected views")
            if (
                dhash
                and prior_dhash
                and hamming_distance(dhash, prior_dhash) <= perceptual_threshold
            ) or (
                phash
                and prior_phash
                and hamming_distance(phash, prior_phash) <= perceptual_threshold
            ):
                issues.append(f"{item.group_id}: near-duplicate selected views")
        prior.append((sha256, dhash, phash))
        inventory.append(
            {
                "example_id": item.example_id,
                "dish_id": dish_id,
                "group_id": item.group_id,
                "image": item.image,
                "bytes": image_bytes,
                "sha256": sha256,
                "dhash": dhash,
                "phash": phash,
                "source_video_object": source_object,
                "source_video_generation": metadata.get("source_video_generation"),
                "frame_index": metadata.get("frame_index"),
                "frame_timestamp_seconds": metadata.get("frame_timestamp_seconds"),
            }
        )
        normalized_train.append(
            {
                "example_id": item.example_id,
                "groups": {
                    "dish_id": item.group_id,
                    "video_id": source_object,
                    "source_image_id": item.group_id,
                },
                "image": {"sha256": sha256, "dhash": dhash, "phash": phash},
            }
        )

    duplicate_hashes = sum(count - 1 for count in hashes.values() if count > 1)
    duplicate_filenames = sum(count - 1 for count in filenames.values() if count > 1)
    crossed_sources = sum(len(groups) > 1 for groups in source_objects.values() if groups)
    if duplicate_hashes:
        issues.append(f"{duplicate_hashes} duplicate selected image SHA-256 values")
    if duplicate_filenames:
        issues.append(f"{duplicate_filenames} duplicate selected image filenames")
    if crossed_sources:
        issues.append(f"{crossed_sources} source video objects span dish groups")
    leakage = audit_cross_split_leakage(
        {"train": normalized_train, "validation": validation},
        perceptual_threshold=perceptual_threshold,
    )
    issues.extend(leakage)
    distribution = Counter(view_counts.values())
    summary: dict[str, Any] = {
        "passed": not issues,
        "training_records": len(records),
        "measured_food_views": len(food),
        "unique_measured_dishes": len(view_counts),
        "non_food_records": len(non_food),
        "view_count_distribution": {str(key): value for key, value in sorted(distribution.items())},
        "label_inconsistencies": label_inconsistencies,
        "duplicate_sha256": duplicate_hashes,
        "duplicate_filenames": duplicate_filenames,
        "source_video_group_crossings": crossed_sources,
        "cross_split_issues": len(leakage),
        "issues": sorted(set(issues)),
    }
    return summary, sorted(inventory, key=lambda item: str(item["example_id"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("data/training/v02_train.jsonl"))
    parser.add_argument(
        "--source-labels",
        type=Path,
        default=Path("data/manifests/frozen_v0_1/nutrition5k_train.jsonl"),
    )
    parser.add_argument(
        "--validation", type=Path, default=Path("data/manifests/v02_validation.jsonl")
    )
    parser.add_argument("--summary", type=Path, default=Path("artifacts/v0.2/multiview_audit.json"))
    parser.add_argument(
        "--label-audit", type=Path, default=Path("artifacts/v0.2/multiview_label_audit.json")
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("artifacts/v0.2/multiview_image_inventory.jsonl"),
    )
    parser.add_argument("--skip-image-checks", action="store_true")
    args = parser.parse_args()
    summary, inventory = audit_multiview(
        read_v02_training_records(args.manifest),
        read_v02_training_records(args.baseline),
        read_jsonl_objects(args.source_labels),
        read_jsonl_objects(args.validation),
        check_images=not args.skip_image_checks,
    )
    atomic_write_json(args.summary, summary)
    atomic_write_json(
        args.label_audit,
        {
            "audited_dishes": summary["unique_measured_dishes"],
            "audited_food_views": summary["measured_food_views"],
            "inconsistencies": summary["label_inconsistencies"],
            "repaired_inconsistencies": 0,
            "unresolved_inconsistencies": summary["label_inconsistencies"],
            "passed": summary["label_inconsistencies"] == 0,
        },
    )
    write_jsonl_objects(args.inventory, inventory)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

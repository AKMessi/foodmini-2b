#!/usr/bin/env python3
"""Freeze real, grounded v0.2 validation records outside legacy regression sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_manifest, write_jsonl_objects
from foodmini.data.models import ExampleRecord
from foodmini.evaluation.benchmark import audit_cross_split_leakage, validate_benchmark

ROOT = Path(__file__).resolve().parents[1]


def convert(record: ExampleRecord) -> dict[str, Any]:
    components = [
        {
            "name": name,
            "canonical_id": None,
            "mass_g": mass,
            "mass_provenance": record.provenance_url,
        }
        for name, mass in sorted(record.component_masses_g.items())
    ]
    nutrition = None
    if record.nutrition_labels is not None:
        nutrition = {
            "calories_kcal": record.nutrition_labels.calories_kcal,
            "protein_g": record.nutrition_labels.protein_g,
            "carbohydrates_g": record.nutrition_labels.carbohydrates_g,
            "fat_g": record.nutrition_labels.fat_g,
            "provenance": record.provenance_url,
        }
    tags = []
    if record.is_non_food:
        tags.append("hard_non_food")
    return {
        "example_id": record.example_id,
        "benchmark_layer": "v0.2_validation",
        "image": {
            "path_or_url": record.local_image_path or record.image_path_or_url,
            "sha256": record.sha256,
            "dhash": record.perceptual_hash,
            "phash": None,
        },
        "source": {
            "dataset": record.source_dataset,
            "source_image_id": record.example_id,
            "revision": record.source_revision,
        },
        "groups": {
            "dish_id": None if record.is_non_food else record.example_id,
            "video_id": None,
            "source_image_id": record.example_id,
        },
        "labels": {
            "is_food": not record.is_non_food,
            "components": components,
            "total_meal_mass_g": record.measured_total_mass_g,
            "nutrition": nutrition,
        },
        "coverage_tags": tags,
        "provenance": {
            "url": record.provenance_url,
            "licence": record.licence,
            "usage_status": "APPROVED_WITH_ATTRIBUTION",
            "annotation_source": (
                "measured Nutrition5k metadata"
                if not record.is_non_food
                else "human-screened Commons non-food category"
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/v02_validation.jsonl")
    args = parser.parse_args()
    calibration = read_manifest(ROOT / "data/manifests/frozen_v0_1/principal_calibration.jsonl")
    validation = read_manifest(ROOT / "data/manifests/frozen_v0_1/principal_validation.jsonl")
    excluded = (
        read_manifest(ROOT / "data/manifests/frozen_v0_1/principal_train.jsonl")
        + read_manifest(ROOT / "data/manifests/salvage_diagnostic_40.jsonl")
        + read_manifest(ROOT / "data/manifests/salvage_final_100.jsonl")
    )
    excluded_ids = {record.example_id for record in excluded}
    excluded_sha = {record.sha256 for record in excluded}
    extra_negatives = [
        record
        for record in validation
        if record.is_non_food
        and record.example_id not in excluded_ids
        and record.sha256 not in excluded_sha
    ]
    selected = calibration + extra_negatives
    records = [convert(record) for record in selected]
    schema = json.loads(
        (ROOT / "schemas/foodmini_v02_benchmark.schema.json").read_text(encoding="utf-8")
    )
    errors = validate_benchmark(records, schema)
    errors.extend(
        audit_cross_split_leakage(
            {
                "candidate": records,
                "excluded": [
                    {
                        "example_id": item.example_id,
                        "sha256": item.sha256,
                        "group_id": item.example_id,
                    }
                    for item in excluded
                ],
            }
        )
    )
    if errors:
        raise RuntimeError("validation freeze failed: " + "; ".join(errors))
    write_jsonl_objects(args.output, records)
    print(
        json.dumps(
            {
                "records": len(records),
                "food": sum(record["labels"]["is_food"] for record in records),
                "non_food": sum(not record["labels"]["is_food"] for record in records),
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

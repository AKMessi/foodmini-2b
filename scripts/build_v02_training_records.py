#!/usr/bin/env python3
"""Build v0.2 task records only from grounded canonical source fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.data.manifest import read_manifest
from foodmini.data.models import ExampleRecord
from foodmini.training.v02_records import V02TaskType, V02TrainingRecord, write_v02_training_records


def convert(record: ExampleRecord) -> V02TrainingRecord:
    reference = record.provenance_url
    common = dict(
        example_id=record.example_id,
        image=record.local_image_path or record.image_path_or_url,
        image_sha256=record.sha256,
        source_dataset=record.source_dataset,
        licence=record.licence,
        provenance_url=reference,
        group_id=record.example_id,
    )
    if record.is_non_food:
        target = {"is_food": False, "foods": []}
        provenance = {"is_food": reference, "foods": reference}
        return V02TrainingRecord(
            task_type=V02TaskType.NON_FOOD, target=target, field_provenance=provenance, **common
        )
    if record.component_masses_g:
        foods = [
            {"name": name, "mass_g": mass}
            for name, mass in sorted(record.component_masses_g.items())
        ]
        target = {"is_food": True, "foods": foods}
        provenance = {"is_food": reference}
        for index in range(len(foods)):
            provenance[f"foods[{index}].name"] = reference
            provenance[f"foods[{index}].mass_g"] = reference
        return V02TrainingRecord(
            task_type=V02TaskType.RECOGNITION_AND_MASS,
            target=target,
            field_provenance=provenance,
            **common,
        )
    names = sorted({item.name.strip() for item in record.food_labels if item.name.strip()})
    target = {"foods": names}
    provenance = {f"foods[{index}]": reference for index in range(len(names))}
    return V02TrainingRecord(
        task_type=V02TaskType.RECOGNITION_ONLY, target=target, field_provenance=provenance, **common
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = [convert(item) for item in read_manifest(args.source_manifest)]
    write_v02_training_records(args.output, records)
    counts = {task.value: sum(item.task_type == task for item in records) for task in V02TaskType}
    print(
        json.dumps(
            {"records": len(records), "task_counts": counts, "output": str(args.output)},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Freeze leakage-isolated principal train, validation, calibration, and test manifests."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

from foodmini.data.manifest import read_manifest, write_manifest
from foodmini.data.models import SplitRole


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/manifests/frozen_v0_1"))
    parser.add_argument("--nonfood-validation", type=int, default=12)
    args = parser.parse_args()
    source = args.source_dir
    nutrition_train = read_manifest(source / "nutrition5k_train.jsonl")
    nutrition_validation = read_manifest(source / "nutrition5k_validation.jsonl")
    nonfood = read_manifest(source / "commons_nonfood_train.jsonl")
    held_nonfood = sorted(nonfood, key=lambda record: record.example_id)[: args.nonfood_validation]
    held_ids = {record.example_id for record in held_nonfood}
    principal_train = nutrition_train + [
        record for record in nonfood if record.example_id not in held_ids
    ]
    principal_validation = nutrition_validation + [
        replace(record, role=SplitRole.VALIDATION, source_split="commons_nonfood_validation")
        for record in held_nonfood
    ]
    principal_evaluation = read_manifest(source / "nutrition5k_evaluation.jsonl") + read_manifest(
        source / "commons_nonfood_evaluation.jsonl"
    )
    outputs = {
        "principal_train.jsonl": principal_train,
        "principal_validation.jsonl": principal_validation,
        "principal_evaluation.jsonl": principal_evaluation,
        "principal_calibration.jsonl": read_manifest(source / "nutrition5k_calibration.jsonl"),
    }
    for name, records in outputs.items():
        write_manifest(source / name, records)
        print(f"{name}: {len(records)}")
    checksum_lines = []
    for path in sorted(source.glob("principal_*.jsonl")):
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        checksum_lines.append(f"{checksum}  {path.name}")
    (source / "principal_checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

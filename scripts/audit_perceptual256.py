#!/usr/bin/env python3
"""Audit fixed-rig imagery with a 256-bit dHash to avoid coarse 64-bit collisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from PIL import Image

from foodmini.data.manifest import read_manifest


def dhash256(path: Path) -> str:
    with Image.open(path) as image:
        pixels = cast(list[int], list(image.convert("L").resize((17, 16)).get_flattened_data()))
    value = 0
    for row in range(16):
        offset = row * 17
        for column in range(16):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return f"{value:064x}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=12)
    args = parser.parse_args()
    records = read_manifest(args.manifest)
    values = [
        (record, dhash256(Path(record.local_image_path or ""))) for record in records
    ]
    pairs = []
    for index, (first, first_hash) in enumerate(values):
        for second, second_hash in values[index + 1 :]:
            distance = (int(first_hash, 16) ^ int(second_hash, 16)).bit_count()
            if distance > args.threshold:
                continue
            pairs.append(
                {
                    "first_id": first.example_id,
                    "second_id": second.example_id,
                    "first_partition": first.source_split,
                    "second_partition": second.source_split,
                    "distance": distance,
                    "cross_partition": first.source_split != second.source_split,
                }
            )
    report = {
        "algorithm": "horizontal_dhash_16x16_256bit",
        "threshold": args.threshold,
        "record_count": len(records),
        "pair_count": len(pairs),
        "cross_partition_count": sum(bool(pair["cross_partition"]) for pair in pairs),
        "pairs": pairs,
        "hashes": {record.example_id: value for record, value in values},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: report[key] for key in ("record_count", "pair_count", "cross_partition_count")},
            sort_keys=True,
        )
    )
    return 2 if report["cross_partition_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

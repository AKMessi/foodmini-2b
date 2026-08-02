#!/usr/bin/env python3
"""Select a deterministic difficult, training-only subset for teacher generation."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from foodmini.data.manifest import read_manifest, write_manifest
from foodmini.data.models import ExampleRecord, SplitRole

PRIORITY_TERMS = (
    "rice",
    "curry",
    "bread",
    "fried",
    "dessert",
    "beverage",
    "sauce",
    "mixed",
)


def difficulty(record: ExampleRecord, seed: int) -> tuple[int, int, str]:
    names = " ".join(food.name.lower() for food in record.food_labels)
    priority = sum(term in names for term in PRIORITY_TERMS)
    tie = int.from_bytes(
        hashlib.sha256(f"{seed}:{record.example_id}".encode()).digest()[:8], "big"
    )
    return (priority * 10 + len(record.component_masses_g), tie, record.example_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--strategy", choices=("difficult", "simple"), default="difficult")
    args = parser.parse_args()
    eligible = [record for record in read_manifest(args.manifest) if record.role == SplitRole.TRAIN]
    selected = sorted(
        eligible,
        key=lambda record: difficulty(record, args.seed),
        reverse=args.strategy == "difficult",
    )[: args.count]
    if len(selected) != args.count:
        raise RuntimeError(f"requested {args.count} records but only {len(selected)} are eligible")
    write_manifest(args.output, selected)
    print(f"selected {len(selected)} records into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

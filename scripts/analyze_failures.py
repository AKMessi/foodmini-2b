#!/usr/bin/env python3
"""Classify prediction JSONL records and emit a ranked failure summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.canonical_foods import FoodCanonicalizer
from foodmini.failure_taxonomy import FailureInput, classify_failures, summarize_failures

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    canonicalizer = FoodCanonicalizer.from_files(
        ROOT / "data/taxonomy/canonical_foods.json", ROOT / "data/taxonomy/food_aliases.json"
    )
    labels = [
        classify_failures(FailureInput(**json.loads(line)), canonicalizer)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(
        json.dumps({"examples": len(labels), "ranked_rates": summarize_failures(labels)}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

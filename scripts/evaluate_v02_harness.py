#!/usr/bin/env python3
"""Aggregate FoodMini adapter, merged, BF16, or Q4 prediction JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.canonical_foods import FoodCanonicalizer
from foodmini.evaluation.benchmark import load_jsonl
from foodmini.evaluation.v02_harness import evaluate_parity, evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--parity-with", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions = load_jsonl(args.predictions)
    if args.parity_with:
        output = {
            "format_version": "foodmini-parity-v0.2-alpha",
            "runtime": args.runtime,
            "parity": evaluate_parity(load_jsonl(args.parity_with), predictions),
        }
    else:
        if args.benchmark is None:
            raise ValueError("--benchmark is required unless --parity-with is used")
        canonicalizer = FoodCanonicalizer.from_files(
            ROOT / "data/taxonomy/canonical_foods.json", ROOT / "data/taxonomy/food_aliases.json"
        )
        output = evaluate_predictions(
            load_jsonl(args.benchmark), predictions, canonicalizer, runtime_name=args.runtime
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

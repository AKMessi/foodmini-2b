#!/usr/bin/env python3
"""Evaluate saved predictions and write aggregate plus per-example JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.data.manifest import read_jsonl_objects
from foodmini.evaluation.metrics import evaluate_predictions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    result = evaluate_predictions(read_jsonl_objects(args.predictions))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "aggregate_metrics.json").write_text(
        json.dumps(result.aggregate, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "per_example_predictions.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in result.per_example),
        encoding="utf-8",
    )
    print(json.dumps(result.aggregate, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

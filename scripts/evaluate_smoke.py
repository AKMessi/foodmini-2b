#!/usr/bin/env python3
"""Evaluate paid-smoke predictions against the controlled Phase 2 conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_jsonl_objects, read_manifest
from foodmini.evaluation.smoke import check_controlled_prediction, controlled_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    by_prediction = {item["example_id"]: item.get("parsed") for item in predictions}
    by_source = {item.example_id: item for item in read_manifest(args.manifest)}
    results = []
    for check in read_jsonl_objects(args.checks):
        example_id = check["example_id"]
        if example_id not in by_prediction:
            result = {
                "example_id": example_id,
                "passed": False,
                "failures": ["prediction_missing"],
                "schema_errors": ["prediction missing"],
                "catastrophic_reasons": ["prediction_missing"],
                "missing_required_food_names": [],
                "prohibited_food_hits": [],
                "mass_absolute_errors_g": {},
            }
        else:
            result = check_controlled_prediction(
                check, by_prediction[example_id], by_source[example_id]
            )
        results.append(result)
    report: dict[str, Any] = {
        "aggregate": controlled_summary(results),
        "per_example": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["aggregate"], indent=2, sort_keys=True))
    return 0 if report["aggregate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

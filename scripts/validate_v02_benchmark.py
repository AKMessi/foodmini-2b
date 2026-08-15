#!/usr/bin/env python3
"""Validate a v0.2 validation or sealed production benchmark manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.evaluation.benchmark import load_jsonl, validate_benchmark

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--schema", type=Path, default=ROOT / "schemas/foodmini_v02_benchmark.schema.json"
    )
    args = parser.parse_args()
    records = load_jsonl(args.manifest)
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    errors = validate_benchmark(records, schema)
    print(
        json.dumps(
            {"manifest": str(args.manifest), "records": len(records), "errors": errors}, indent=2
        )
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

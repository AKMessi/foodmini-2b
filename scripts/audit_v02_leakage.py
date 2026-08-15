#!/usr/bin/env python3
"""Refuse a future training run when IDs, groups, or image hashes cross splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.evaluation.benchmark import audit_cross_split_leakage, load_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", action="append", nargs=2, metavar=("NAME", "MANIFEST"), required=True
    )
    parser.add_argument("--perceptual-threshold", type=int, default=5)
    args = parser.parse_args()
    records = {name: load_jsonl(Path(path)) for name, path in args.split}
    issues = audit_cross_split_leakage(records, perceptual_threshold=args.perceptual_threshold)
    print(
        json.dumps(
            {
                "passed": not issues,
                "issues": issues,
                "counts": {key: len(value) for key, value in records.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())

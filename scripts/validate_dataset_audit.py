#!/usr/bin/env python3
"""Validate the structured v0.2 dataset audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.data.dataset_audit import load_dataset_audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    value = load_dataset_audit(args.audit)
    counts: dict[str, int] = {}
    for record in value["records"]:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    print(
        json.dumps(
            {"records": len(value["records"]), "status_counts": counts}, indent=2, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

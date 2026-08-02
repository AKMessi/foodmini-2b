#!/usr/bin/env python3
"""Validate field-level supervision records and canonical-manifest inheritance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.data.manifest import read_manifest
from foodmini.training.supervision import (
    read_supervision_jsonl,
    validate_supervision_manifest_inheritance,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    errors: list[str] = []
    counts: dict[str, int] = {}
    try:
        records = read_supervision_jsonl(args.dataset)
        errors.extend(
            validate_supervision_manifest_inheritance(
                records, read_manifest(args.manifest)
            )
        )
        for record in records:
            counts[record.task_type.value] = counts.get(record.task_type.value, 0) + 1
    except (OSError, KeyError, TypeError, ValueError) as error:
        records = []
        errors.append(str(error))
    report = {
        "valid": not errors,
        "record_count": len(records),
        "task_counts": dict(sorted(counts.items())),
        "errors": errors,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

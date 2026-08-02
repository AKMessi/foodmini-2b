#!/usr/bin/env python3
"""Revalidate parsed teacher outputs against manifest ground labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.data.manifest import read_jsonl_objects, read_manifest
from foodmini.teacher.validation import validate_teacher_output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("parsed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = {record.example_id: record for record in read_manifest(args.manifest)}
    results = []
    for item in read_jsonl_objects(args.parsed):
        record = records.get(item["example_id"])
        decision = validate_teacher_output(item["output"], record)
        results.append({"example_id": item["example_id"], "validation": decision.to_dict()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in results),
        encoding="utf-8",
    )
    rejected = sum(item["validation"]["status"] == "rejected" for item in results)
    print(json.dumps({"count": len(results), "rejected": rejected}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

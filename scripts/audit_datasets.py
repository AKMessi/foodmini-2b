#!/usr/bin/env python3
"""Audit provenance, images, duplicates, and split leakage in a manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.data.audit import audit_records
from foodmini.data.manifest import read_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--perceptual-threshold", type=int, default=5)
    args = parser.parse_args()
    report = audit_records(
        read_manifest(args.manifest, reject_duplicate_ids=False),
        perceptual_threshold=args.perceptual_threshold,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 2 if report.has_critical else 0


if __name__ == "__main__":
    raise SystemExit(main())

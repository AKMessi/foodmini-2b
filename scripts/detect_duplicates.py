#!/usr/bin/env python3
"""Produce a machine-readable duplicate/leakage report without deleting records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.data.audit import audit_records
from foodmini.data.manifest import read_manifest

DUPLICATE_CODES = {
    "duplicate_id",
    "exact_duplicate",
    "exact_checksum_leakage",
    "perceptual_duplicate",
    "perceptual_leakage",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--perceptual-threshold", type=int, default=5)
    args = parser.parse_args()
    audit = audit_records(
        read_manifest(args.manifest, reject_duplicate_ids=False),
        perceptual_threshold=args.perceptual_threshold,
    )
    issues = [issue.to_dict() for issue in audit.issues if issue.code in DUPLICATE_CODES]
    payload = {
        "record_count": audit.record_count,
        "critical_leakage": any(issue["severity"] == "critical" for issue in issues),
        "issues": issues,
        "perceptual_hashes": audit.perceptual_hashes,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 2 if payload["critical_leakage"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Validate a canonical JSONL manifest and report all record errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.data.manifest import ManifestValidationError, read_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        records = read_manifest(args.manifest)
        report = {"valid": True, "record_count": len(records), "errors": []}
        status = 0
    except (OSError, ManifestValidationError) as error:
        report = {"valid": False, "record_count": 0, "errors": [str(error)]}
        status = 1
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

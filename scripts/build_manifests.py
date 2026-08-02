#!/usr/bin/env python3
"""Canonicalize a seed JSONL manifest, optionally verifying local checksums."""

from __future__ import annotations

import argparse
from pathlib import Path

from foodmini.data.manifest import read_manifest, write_manifest
from foodmini.utils.hashing import sha256_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--verify-checksums", action="store_true")
    args = parser.parse_args()
    records = read_manifest(args.source)
    if args.verify_checksums:
        mismatches = []
        for record in records:
            if record.local_image_path and Path(record.local_image_path).is_file():
                actual = sha256_file(Path(record.local_image_path))
                if actual != record.sha256:
                    mismatches.append(record.example_id)
        if mismatches:
            print("checksum mismatches: " + ", ".join(sorted(mismatches)))
            return 1
    write_manifest(args.destination, records)
    print(f"wrote {len(records)} records in deterministic example_id order")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Materialize exactly the frozen v0.2 image set with resume and checksum gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

from foodmini.data.manifest import read_manifest
from foodmini.data.models import ExampleRecord
from foodmini.evaluation.benchmark import load_jsonl
from foodmini.training.v02_records import read_v02_training_records

MIN_FREE_BYTES = 30 * 1024**3
MAX_PLANNED_IMAGE_BYTES = 10 * 1024**2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_required(sources: list[ExampleRecord], required_ids: set[str]) -> list[ExampleRecord]:
    by_id = {record.example_id: record for record in sources}
    missing = sorted(required_ids - set(by_id))
    if missing:
        raise ValueError(f"required images absent from canonical sources: {', '.join(missing[:5])}")
    return [by_id[example_id] for example_id in sorted(required_ids)]


def safe_output(root: Path, relative: str) -> Path:
    output = (root / relative).resolve()
    resolved_root = root.resolve()
    if resolved_root != output and resolved_root not in output.parents:
        raise ValueError(f"image output escapes destination root: {relative}")
    return output


def download(record: ExampleRecord, output: Path, *, resume: bool) -> None:
    if output.is_file() and sha256(output) == record.sha256:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    offset = partial.stat().st_size if resume and partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(record.image_path_or_url, headers=headers)
    with (
        urllib.request.urlopen(request, timeout=60) as response,
        partial.open("ab" if offset else "wb") as handle,
    ):
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    observed = sha256(partial)
    if observed != record.sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{record.example_id}: checksum {observed} != {record.sha256}")
    partial.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, action="append", required=True)
    parser.add_argument("--training-records", type=Path, required=True)
    parser.add_argument("--validation-benchmark", type=Path, required=True)
    parser.add_argument("--destination-root", type=Path, default=Path("."))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.dry_run == args.execute:
        raise ValueError("choose exactly one of --dry-run or --execute")
    training_ids = {
        record.example_id for record in read_v02_training_records(args.training_records)
    }
    validation_ids = {str(record["example_id"]) for record in load_jsonl(args.validation_benchmark)}
    sources = [record for path in args.source_manifest for record in read_manifest(path)]
    records = select_required(sources, training_ids | validation_ids)
    if args.sample:
        records = records[: args.sample]
    planned_bytes = len(records) * MAX_PLANNED_IMAGE_BYTES
    plan = {
        "records": len(records),
        "planned_max_bytes": planned_bytes,
        "minimum_free_reserve_bytes": MIN_FREE_BYTES,
        "destination_root": str(args.destination_root),
        "sample": args.sample,
    }
    print(json.dumps(plan, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    args.destination_root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.destination_root).free - planned_bytes < MIN_FREE_BYTES:
        raise RuntimeError("disk preflight failed; 30 GB reserve would be breached")
    completed: list[dict[str, str]] = []
    for index, record in enumerate(records, 1):
        if record.local_image_path is None:
            raise ValueError(f"{record.example_id}: canonical local image path is absent")
        output = safe_output(args.destination_root, record.local_image_path)
        download(record, output, resume=args.resume)
        completed.append(
            {"example_id": record.example_id, "path": str(output), "sha256": record.sha256}
        )
        print(f"MATERIALIZED {index}/{len(records)}", flush=True)
    provenance = args.destination_root / "artifacts/v0.2/image_materialization.json"
    provenance.parent.mkdir(parents=True, exist_ok=True)
    provenance.write_text(
        json.dumps({"plan": plan, "completed": completed}, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

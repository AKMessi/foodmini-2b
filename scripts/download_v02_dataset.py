#!/usr/bin/env python3
"""Resumable, disk-guarded acquisition for legally approved v0.2 datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MIN_FREE_BYTES = 30 * 1024**3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight(
    destination: Path, required_bytes: int, *, minimum_free: int = MIN_FREE_BYTES
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(destination).free
    if free - required_bytes < minimum_free:
        raise RuntimeError(
            f"disk preflight failed: {free} free bytes, {required_bytes} required, "
            f"{minimum_free} byte reserve"
        )


def download(url: str, output: Path, *, resume: bool) -> None:
    partial = output.with_suffix(output.suffix + ".partial")
    offset = partial.stat().st_size if resume and partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    mode = "ab" if offset else "wb"
    with urllib.request.urlopen(request, timeout=60) as response, partial.open(mode) as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    partial.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--sample", action="store_true", help="plan a metadata/sample subset only")
    parser.add_argument(
        "--sample-url",
        action="append",
        default=[],
        help="approved official subset object URL; repeat for multiple objects",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    catalog: dict[str, dict[str, Any]] = json.loads(
        (ROOT / "data/datasets/v02_download_catalog.json").read_text(encoding="utf-8")
    )
    if args.dataset not in catalog:
        raise ValueError(f"dataset is not approved in the download catalog: {args.dataset}")
    item = catalog[args.dataset]
    sample_urls = list(args.sample_url or item.get("sample_urls", []))
    planned_bytes = 512 * 1024**2 if args.sample else int(item["estimated_bytes"])
    plan = {
        "dataset": args.dataset,
        "destination": str(args.destination),
        "sample": args.sample,
        "planned_bytes": planned_bytes,
        "source": item["source"],
        "licence": item["licence"],
        "sample_urls": sample_urls,
    }
    print(json.dumps(plan, indent=2, sort_keys=True))
    if args.dry_run or not args.execute:
        return 0
    if args.sample and not sample_urls:
        raise RuntimeError("sample execution requires at least one approved --sample-url")
    preflight(args.destination, planned_bytes)
    urls = sample_urls if args.sample else [str(item["url"])]
    outputs: list[Path] = []
    for url in urls:
        output = args.destination / Path(url).name
        download(url, output, resume=args.resume)
        outputs.append(output)
    if not args.sample and item["sha256"] and sha256(outputs[0]) != item["sha256"]:
        raise RuntimeError("download checksum mismatch")
    provenance = {
        **plan,
        "outputs": [{"path": str(output), "sha256": sha256(output)} for output in outputs],
    }
    (args.destination / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

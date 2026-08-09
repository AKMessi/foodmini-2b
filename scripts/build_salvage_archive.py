#!/usr/bin/env python3
"""Build a compact preservation archive without duplicating model weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifacts = ROOT / "artifacts/salvage"

    representative: list[dict[str, Any]] = []
    for name in ("final_q4_predictions.jsonl", "final_bf16_predictions.jsonl"):
        rows = read_jsonl(artifacts / name)
        food = next(row for row in rows if row["expected"]["is_food"])
        nonfood = next(row for row in rows if not row["expected"]["is_food"])
        representative.extend((food, nonfood))
    representative_path = artifacts / "selected_representative_predictions.jsonl"
    representative_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in representative),
        encoding="utf-8",
    )

    selected: list[Path] = []
    for directory in (
        ROOT / "reports/salvage",
        ROOT / "data/manifests",
        ROOT / "prompts",
    ):
        selected.extend(path for path in directory.rglob("*") if path.is_file())
    selected.append(ROOT / "schemas/foodmini_mobile_v1.schema.json")
    selected.extend(path for path in (artifacts / "logs").rglob("*") if path.is_file())
    selected.extend(artifacts.glob("*.summary.json"))
    selected.extend(
        artifacts / name
        for name in (
            "environment.json",
            "source_manifest.json",
            "merge_parity.json",
            "final_runtime_agreements.json",
            "hf_remote_verification.json",
            "cost_live.json",
            "selected_representative_predictions.jsonl",
        )
    )
    merge_manifest = artifacts / "merged/merge_manifest.json"
    if merge_manifest.is_file():
        selected.append(merge_manifest)
    selected = sorted({path for path in selected if path.is_file()})
    if any(path.suffix == ".gguf" or path.name.endswith(".safetensors") for path in selected):
        raise RuntimeError("archive selection unexpectedly contains model weights")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w:gz", compresslevel=9) as archive:
        for path in selected:
            archive.add(path, arcname=path.relative_to(ROOT))
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    checksum_path = args.output.with_suffix(args.output.suffix + ".sha256")
    checksum_path.write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")
    print(
        json.dumps(
            {"path": str(args.output), "bytes": args.output.stat().st_size, "sha256": digest}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

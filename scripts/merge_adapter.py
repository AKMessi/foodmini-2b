#!/usr/bin/env python3
"""Merge a selected FoodMini adapter into the pinned BF16 reference checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from foodmini.utils.hashing import sha256_file

STUDENT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def local_snapshot() -> Path:
    root = Path(os.environ.get("HF_HOME", "/workspace/hf-cache"))
    for candidate in (
        root / "hub" / "models--Qwen--Qwen3.5-2B" / "snapshots" / STUDENT_REVISION,
        root / "models--Qwen--Qwen3.5-2B" / "snapshots" / STUDENT_REVISION,
    ):
        if (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError("pinned local student snapshot not found")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not (args.adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("selected adapter is incomplete")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    snapshot = local_snapshot()
    base = AutoModelForImageTextToText.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map="cpu", local_files_only=True
    )
    merged = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).merge_and_unload()
    args.output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.output, safe_serialization=True, max_shard_size="4GB")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    processor.save_pretrained(args.output)
    files = []
    for path in sorted(args.output.rglob("*")):
        if not path.is_file():
            continue
        files.append(
            {
                "path": str(path.relative_to(args.output)),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    (args.output / "merge_manifest.json").write_text(
        json.dumps(
            {
                "base_revision": STUDENT_REVISION,
                "adapter": str(args.adapter),
                "files": files,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"file_count": len(files), "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Merge a selected FoodMini adapter into the pinned BF16 reference checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from foodmini.utils.hashing import sha256_file

STUDENT_ID = "Qwen/Qwen3.5-2B"
STUDENT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def resolve_base_source() -> tuple[str | Path, str | None, bool]:
    root = Path(os.environ.get("HF_HOME", "/workspace/hf-cache"))
    for candidate in (
        root / "hub" / "models--Qwen--Qwen3.5-2B" / "snapshots" / STUDENT_REVISION,
        root / "models--Qwen--Qwen3.5-2B" / "snapshots" / STUDENT_REVISION,
    ):
        if (candidate / "config.json").is_file() and (
            (candidate / "preprocessor_config.json").is_file()
            or (candidate / "processor_config.json").is_file()
        ):
            return candidate, None, True
    return STUDENT_ID, STUDENT_REVISION, False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter_pos", nargs="?", type=Path)
    parser.add_argument("output_pos", nargs="?", type=Path)
    parser.add_argument("--adapter", dest="adapter_flag", type=Path)
    parser.add_argument("--output", dest="output_flag", type=Path)
    args = parser.parse_args()
    adapter_path = args.adapter_flag or args.adapter_pos
    output_path = args.output_flag or args.output_pos
    if adapter_path is None or output_path is None:
        raise ValueError("provide adapter and output paths (positional or --adapter/--output)")
    if not (adapter_path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"selected adapter is incomplete: {adapter_path}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    source, revision, local_only = resolve_base_source()
    base = AutoModelForImageTextToText.from_pretrained(
        source,
        revision=revision,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=local_only,
    )
    merged = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).merge_and_unload()
    output_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_path, safe_serialization=True, max_shard_size="4GB")
    if (adapter_path / "preprocessor_config.json").is_file() or (
        adapter_path / "processor_config.json"
    ).is_file():
        processor = AutoProcessor.from_pretrained(adapter_path)
    else:
        processor = AutoProcessor.from_pretrained(
            source, revision=revision, local_files_only=local_only
        )
    processor.save_pretrained(output_path)
    files = []
    for path in sorted(output_path.rglob("*")):
        if not path.is_file():
            continue
        files.append(
            {
                "path": str(path.relative_to(output_path)),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    (output_path / "merge_manifest.json").write_text(
        json.dumps(
            {
                "base_revision": STUDENT_REVISION,
                "adapter": str(adapter_path),
                "files": files,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"file_count": len(files), "output": str(output_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

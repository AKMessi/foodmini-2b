#!/usr/bin/env python3
"""Remotely verify private FoodMini Hugging Face release paths and byte sizes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REQUIRED = {
    "FoodMini-2B-Mobile-Q4_K_M.gguf",
    "FoodMini-2B-Mobile-mmproj-F16.gguf",
    "README.md",
    "MODEL_LIMITATIONS.md",
    "EVALUATION_REPORT.md",
    "CONVERSION_REPORT.md",
    "LLAMACPP_RUNTIME.md",
    "foodmini_mobile_v1.schema.json",
    "foodmini_mobile_v1.prompt.txt",
    "manifest.json",
    "checksums.sha256",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(args.repo_id, files_metadata=True)
    siblings = {sibling.rfilename: sibling for sibling in (info.siblings or [])}
    local_paths = {path.name: path for path in args.release_dir.iterdir() if path.is_file()}
    paths: dict[str, Any] = {}
    failures: list[str] = []
    for name in sorted(REQUIRED):
        local = local_paths.get(name)
        remote = siblings.get(name)
        remote_size = remote.size if remote is not None else None
        local_size = local.stat().st_size if local is not None else None
        present = remote is not None
        size_matches = present and local_size == remote_size
        paths[name] = {
            "local_bytes": local_size,
            "remote_bytes": remote_size,
            "present": present,
            "size_matches": size_matches,
        }
        if not present:
            failures.append(f"missing remote path: {name}")
        elif not size_matches:
            failures.append(f"byte-size mismatch: {name}")
    if not info.private:
        failures.append("repository is not private")
    result = {
        "repo_id": args.repo_id,
        "repo_sha": info.sha,
        "private": bool(info.private),
        "required_paths": paths,
        "failures": failures,
        "verified": not failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())

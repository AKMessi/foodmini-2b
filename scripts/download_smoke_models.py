#!/usr/bin/env python3
"""Pinned, resumable student download for the paid smoke; teacher is opt-in only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

STUDENT_ID = "Qwen/Qwen3.5-2B"
STUDENT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
STUDENT_EXPECTED_BYTES = 4_571_274_023
TEACHER_ID = "zy12123/Food-R1"
TEACHER_REVISION = "c70e0d6585b1e81923432df46014d6ce32855e3f"
REQUIRED_STUDENT_FILES = {
    "config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata(repo_id: str, revision: str, token: str | None) -> tuple[Any, int]:
    from huggingface_hub import HfApi

    info = HfApi(token=token).model_info(repo_id, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise RuntimeError(
            f"resolved commit {info.sha!r} does not match requested pin {revision!r}"
        )
    total = 0
    for item in info.siblings or []:
        total += int(item.size or 0)
    return info, total


def _download(
    repo_id: str,
    revision: str,
    cache_dir: Path,
    token: str | None,
) -> Path:
    from huggingface_hub import snapshot_download

    # snapshot_download resumes incomplete cache blobs by default and uses atomic cache writes.
    return Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
        )
    )


def _record_files(snapshot: Path, info: Any) -> list[dict[str, Any]]:
    api_items = {item.rfilename: item for item in info.siblings}
    records: list[dict[str, Any]] = []
    for path in sorted(item for item in snapshot.rglob("*") if item.is_file()):
        relative = path.relative_to(snapshot).as_posix()
        item = api_items.get(relative)
        record: dict[str, Any] = {"path": relative, "bytes": path.stat().st_size}
        if path.stat().st_size <= 64 * 1024 * 1024:
            record["sha256"] = _sha256(path)
        else:
            lfs = getattr(item, "lfs", None)
            record["sha256"] = getattr(lfs, "sha256", None) if lfs is not None else None
            record["checksum_note"] = "Hub metadata checksum; large file was not reread"
        records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("HF_HOME", "/workspace/.cache/huggingface")),
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=Path("artifacts/smoke_qwen35_2b/model_download_manifest.json"),
    )
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument(
        "--include-teacher",
        action="store_true",
        help="separate explicit teacher download; never used by the initial student smoke",
    )
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    print(f"HF cache: {args.cache_dir}")
    print(f"HF_TOKEN: {'set (hidden)' if token else 'not set; public access will be attempted'}")

    repos = [(STUDENT_ID, STUDENT_REVISION)]
    if args.include_teacher:
        if os.environ.get("I_UNDERSTAND_TEACHER_IS_NOT_PART_OF_INITIAL_SMOKE") != "1":
            print("Refusing teacher download without the separate teacher confirmation variable.")
            return 2
        repos.append((TEACHER_ID, TEACHER_REVISION))

    manifest: dict[str, Any] = {"cache_dir": str(args.cache_dir), "repositories": []}
    for repo_id, revision in repos:
        info, projected_bytes = _metadata(repo_id, revision, token)
        print(
            f"Projected repository payload for {repo_id}: "
            f"{projected_bytes:,} bytes ({projected_bytes / 2**30:.3f} GiB)"
        )
        if repo_id == STUDENT_ID and projected_bytes != STUDENT_EXPECTED_BYTES:
            raise RuntimeError(
                "student repository payload changed from the audited pinned-revision size: "
                f"expected {STUDENT_EXPECTED_BYTES}, observed {projected_bytes}"
            )
        disk_probe = args.cache_dir.parent if args.cache_dir.parent.exists() else Path("/workspace")
        free_bytes = shutil.disk_usage(disk_probe).free
        if free_bytes < projected_bytes * 2:
            raise RuntimeError(
                "insufficient free disk for download plus a safe temporary-file margin"
            )
        entry: dict[str, Any] = {
            "model_id": repo_id,
            "requested_revision": revision,
            "resolved_revision": info.sha,
            "projected_bytes": projected_bytes,
            "downloaded": False,
        }
        if not args.metadata_only:
            snapshot = _download(repo_id, revision, args.cache_dir, token)
            if repo_id == STUDENT_ID:
                present = {item.relative_to(snapshot).as_posix() for item in snapshot.rglob("*")}
                missing = sorted(REQUIRED_STUDENT_FILES - present)
                if missing:
                    raise RuntimeError(f"student snapshot is missing required files: {missing}")
                weight_shards = sorted(snapshot.glob("model.safetensors-*-of-*.safetensors"))
                if not weight_shards:
                    raise RuntimeError("student snapshot has no indexed safetensors weight shard")
            entry.update(
                {
                    "downloaded": True,
                    "snapshot_path": str(snapshot),
                    "files": _record_files(snapshot, info),
                }
            )
        manifest["repositories"].append(entry)

    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Download record: {args.record}")
    if args.metadata_only:
        print("Metadata-only mode completed; no model files were downloaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

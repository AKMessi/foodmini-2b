#!/usr/bin/env python3
"""Guarded Hugging Face release publisher for FoodMini-2B v2 GGUF artifacts.

Per AGENTS.md, this script NEVER uploads anything unless `--confirm-upload` is
explicitly passed by the operator along with a valid `HF_TOKEN` environment variable.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

EXPECTED_SHA256 = {
    "FoodMini-2B-v2-BF16.gguf": "7bb6a04436afa0458475342f3d1668c7d1100b9c75943835bc63084eff73a619",
    "FoodMini-2B-v2-mmproj-F16.gguf": "0d659565d4f0e9c05e193d6a89d52884e52d1f2908a6689a8de004a1fdd54d9a",
    "FoodMini-2B-v2-Q4_K_M.gguf": "5aedd7031bf1ad86d858ec928a38a0e248d52e87e631d950449fd5b3dfae48b8",
    "FoodMini-2B-v2-Q5_K_M.gguf": "3e8e1cbb79eebec5b6cb1ce2869c2e622be60ced844cc9e51cffbdb30128e700",
    "FoodMini-2B-v2-Q8_0.gguf": "b1f74ed96d7e45b9fe49e33e8b0a5f053f186f8f17b8ceb84d9e4f191af16c57",
    "foodmini_v2_imatrix.dat": "b6c8832c1ef3daad942eba439c70544dc72e744053cf9b3e3ee5cbd1bd1bc1ed",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gguf-dir",
        type=Path,
        required=True,
        help="Local or Drive directory containing the FoodMini-2B-v2 GGUF files + checksums.sha256",
    )
    parser.add_argument(
        "--repo-id",
        default="AKMESSI/FoodMini-2B-v2-GGUF",
        help="Target Hugging Face model repo ID",
    )
    parser.add_argument(
        "--model-card",
        type=Path,
        default=Path("MODEL_CARD.md"),
        help="Path to MODEL_CARD.md to upload as README.md",
    )
    parser.add_argument("--private", action="store_true", help="Create repo as private first")
    parser.add_argument(
        "--skip-bf16",
        action="store_true",
        help="Skip uploading the 4 GB BF16 GGUF (upload Q4_K_M, Q5_K_M, Q8_0, mmproj-F16, imatrix)",
    )
    parser.add_argument(
        "--confirm-upload",
        action="store_true",
        help="Required explicit confirmation to perform the Hugging Face upload",
    )
    args = parser.parse_args()

    files_to_upload: list[tuple[Path, str]] = []
    for fname, expected_hash in EXPECTED_SHA256.items():
        if args.skip_bf16 and fname.endswith("-BF16.gguf"):
            continue
        fpath = args.gguf_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required artifact: {fpath}")
        actual_hash = sha256_file(fpath)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA-256 mismatch for {fname}: expected {expected_hash}, got {actual_hash}"
            )
        print(f"[VERIFIED SHA-256] {fname} ({fpath.stat().st_size / (1024**2):.1f} MB)")
        files_to_upload.append((fpath, fname))

    checksums_path = args.gguf_dir / "checksums.sha256"
    if checksums_path.is_file():
        files_to_upload.append((checksums_path, "checksums.sha256"))
    if not args.model_card.is_file():
        raise FileNotFoundError(f"Missing model card: {args.model_card}")
    files_to_upload.append((args.model_card, "README.md"))

    if not args.confirm_upload:
        print(
            f"\nDRY RUN PASSED ({len(files_to_upload)} verified files for {args.repo_id}).\n"
            "Re-run with HF_TOKEN set and `--confirm-upload` to publish."
        )
        return 0

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required when --confirm-upload is set")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    for local_path, remote_path in files_to_upload:
        print(f"Uploading {remote_path} -> {args.repo_id} ...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=args.repo_id,
            repo_type="model",
        )
    print(f"Published cleanly to https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

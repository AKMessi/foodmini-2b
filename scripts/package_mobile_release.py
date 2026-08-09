#!/usr/bin/env python3
"""Assemble and checksum the upload-ready FoodMini mobile release directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "FoodMini-2B-Mobile-Q4_K_M.gguf": {
        "bytes": 1_274_396_032,
        "sha256": "31a60320ec1352b88733e7209fc0d1b14608a95771b94eeee60891b1ed5685d4",
    },
    "FoodMini-2B-Mobile-mmproj-F16.gguf": {
        "bytes": 668_226_624,
        "sha256": "cfb43987c1621bfeb184160d7f61f08eb63a362d9e9e691f1e27bdf4fae62e89",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-dir", type=Path, default=Path("/workspace/foodmini-mobile-release")
    )
    args = parser.parse_args()
    release = args.release_dir
    release.mkdir(parents=True, exist_ok=True)

    copies = {
        ROOT / "release/mobile/README.md": release / "README.md",
        ROOT / "release/mobile/MODEL_LIMITATIONS.md": release / "MODEL_LIMITATIONS.md",
        ROOT / "reports/salvage/EVALUATION_REPORT.md": release / "EVALUATION_REPORT.md",
        ROOT / "reports/salvage/CONVERSION_REPORT.md": release / "CONVERSION_REPORT.md",
        ROOT / "reports/salvage/LLAMACPP_RUNTIME.md": release / "LLAMACPP_RUNTIME.md",
        ROOT / "schemas/foodmini_mobile_v1.schema.json": (
            release / "foodmini_mobile_v1.schema.json"
        ),
        ROOT / "prompts/foodmini_mobile_v1.txt": release / "foodmini_mobile_v1.prompt.txt",
    }
    for source, destination in copies.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, destination)

    for name, expected in EXPECTED.items():
        path = release / name
        if path.stat().st_size != expected["bytes"]:
            raise RuntimeError(f"unexpected byte size: {path}")
        if sha256(path) != expected["sha256"]:
            raise RuntimeError(f"unexpected checksum: {path}")

    files: list[dict[str, object]] = []
    for path in sorted(item for item in release.iterdir() if item.name != "checksums.sha256"):
        if path.is_file():
            files.append({"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "release": "FoodMini-2B-Mobile-GGUF",
        "classification": "USABLE_USER_CORRECTED_PROTOTYPE",
        "base_model": "Qwen/Qwen3.5-2B",
        "base_revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "selected_checkpoint": "FoodMini v0.1 step 300",
        "repair_training_required": False,
        "llama_cpp_commit": "272700b360944e40816a7ea13da8cd723119000a",
        "files": files,
    }
    manifest_path = release / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    checksum_paths = sorted(
        path for path in release.iterdir() if path.is_file() and path.name != "checksums.sha256"
    )
    (release / "checksums.sha256").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in checksum_paths), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Create the final machine-readable index without uploading any artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def read_cost_objects(path: Path) -> list[dict[str, Any]]:
    # The killed first watchdog left a sparse NUL gap on the network filesystem. Preserve its raw
    # log separately, but remove only NUL bytes while building the readable combined release log.
    text = path.read_bytes().replace(b"\x00", b"").decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def git_value(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--release", type=Path, default=Path("/workspace/foodmini-final"))
    args = parser.parse_args()
    root = args.root.resolve()
    release = args.release.resolve()
    final = root / "artifacts/final"
    final.mkdir(parents=True, exist_ok=True)

    selected = load_json(final / "selected_metrics/aggregate_metrics.json")
    vanilla = load_json(final / "vanilla_metrics/aggregate_metrics.json")
    gguf = {
        name: load_json(final / f"gguf_{name}_predictions.summary.json")
        for name in ("bf16", "q8", "q5", "q4")
    }
    metrics = {
        "evaluation_manifest_sha256": (
            "eec9e5f5f564dd9c59972d4a2f50d61e43ceb05812b987b948eaf1d32ae04c2a"
        ),
        "selected_checkpoint": 300,
        "selected": selected,
        "vanilla": vanilla,
        "gguf": gguf,
        "gguf_quality_comparison": load_json(final / "gguf_quality_comparison.json"),
        "gguf_reference_comparison": load_json(final / "gguf_reference_comparison.json"),
        "merge_verification": load_json(final / "merge_verification_summary.json"),
        "unscored_fields": [
            "ingredient_precision_recall_f1",
            "mass_range_coverage",
            "uncertainty_coverage",
            "fibre_mae",
        ],
    }
    (final / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    shutil.copyfile(
        final / "selected_metrics/per_example_predictions.jsonl",
        final / "per_example_predictions.jsonl",
    )

    cost_rows: list[dict[str, Any]] = []
    for scope, path in (
        (
            "historical_smoke_final_handoff",
            root / "artifacts/smoke_qwen35_2b/final_handoff_cost_log.jsonl",
        ),
        ("restarted_pod", root / "artifacts/restarted_pod/cost_log.jsonl"),
    ):
        for row in read_cost_objects(path):
            cost_rows.append({"cost_scope": scope, "source": str(path.relative_to(root)), **row})
    (final / "cost_log.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in cost_rows),
        encoding="utf-8",
    )

    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project": "FoodMini-Qwen3.5-2B-v0.1",
        "git_commit": git_value(root, "rev-parse", "HEAD"),
        "git_remote": git_value(root, "remote", "get-url", "origin"),
        "student": {
            "id": "Qwen/Qwen3.5-2B",
            "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        },
        "teacher": {
            "id": "zy12123/Food-R1",
            "revision": "c70e0d6585b1e81923432df46014d6ce32855e3f",
            "generated": 26,
            "accepted": 0,
            "bf16_rejected": 23,
            "bf16_review": 2,
            "q8_feasibility_only": 1,
        },
        "llama_cpp_revision": "272700b360944e40816a7ea13da8cd723119000a",
        "food_r1_llama_cpp_revision": "69e62fc77c911da169cc8726b490028d53bb90fe",
        "production_schema_sha256": (
            "c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97"
        ),
        "manifests": {
            "train": "60088602be49b50cca22e0b7d6decbc33a5855dce0810ba9d4f4ceef97b9b102",
            "validation": "1f6c5f63f5cc585a58d8e33e48509830aa2be2fa95bed225ad74edc8fd27be74",
            "evaluation": "eec9e5f5f564dd9c59972d4a2f50d61e43ceb05812b987b948eaf1d32ae04c2a",
            "calibration": "9c0952ee9705d66efb9f3d04687d21ebb952f1466b07603b2d2d09211f06536c",
        },
        "training": {
            "global_steps": 427,
            "epochs": 1.0,
            "selected_checkpoint": 300,
            "seed": 20260802,
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "trainable_parameters": 16819200,
            "target_module_count": 186,
        },
        "uploads": {"hugging_face": "not attempted: HF_TOKEN and FINAL_HF_REPO absent"},
        "mobile": "conversion script prepared; not converted or device-tested",
    }
    (final / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    manifest_items = []
    for path, status in (
        (release / "adapter", "completed_and_tested"),
        (release / "resume_checkpoint_300", "completed_and_tested"),
        (release / "processor", "completed_and_tested"),
        (release / "merged", "completed_and_tested"),
        (release / "gguf", "completed_and_image_inference_tested_with_quality_regression"),
        (root / "scripts/convert_mlx_macos.sh", "completed_but_not_device_tested"),
    ):
        manifest_items.append(
            {
                "path": str(path),
                "status": status,
                "size_bytes": directory_size(path) if path.is_dir() else path.stat().st_size,
            }
        )
    artifact_manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "items": manifest_items,
        "large_weights_in_final_archive": False,
        "large_weights_preservation_root": str(release),
    }
    (final / "artifact_manifest.json").write_text(
        json.dumps(artifact_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    release_directories = (
        release / "adapter",
        release / "resume_checkpoint_300",
        release / "processor",
        release / "merged",
        release / "gguf",
    )
    release_files = [
        item
        for directory in release_directories
        for item in directory.rglob("*")
        if item.is_file()
    ]
    checksum_targets = [
        *release_files,
        root / "MODEL_CARD.md",
        root / "requirements-lock.txt",
        root / "schemas/food_analysis.schema.json",
        final / "metrics.json",
        final / "per_example_predictions.jsonl",
        final / "provenance.json",
        final / "cost_log.jsonl",
        final / "artifact_manifest.json",
    ]
    checksum_targets = sorted(checksum_targets, key=lambda item: str(item))
    lines = []
    for path in checksum_targets:
        try:
            display = path.relative_to(Path("/workspace"))
        except ValueError:
            display = path
        lines.append(f"{sha256(path)}  {display}")
    (final / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(artifact_manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

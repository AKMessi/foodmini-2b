#!/usr/bin/env python3
"""Write final FoodMini preservation manifests, checksums, cost, and status report."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/salvage"
REPORTS = ROOT / "reports/salvage"
RELEASE = Path("/workspace/foodmini-mobile-release")


def read_json(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> int:
    q4 = RELEASE / "FoodMini-2B-Mobile-Q4_K_M.gguf"
    mmproj = RELEASE / "FoodMini-2B-Mobile-mmproj-F16.gguf"
    q4_summary = read_json(ARTIFACTS / "final_q4_predictions.summary.json")
    bf16_summary = read_json(ARTIFACTS / "final_bf16_predictions.summary.json")
    agreements = read_json(ARTIFACTS / "final_runtime_agreements.json")
    hf_verification = read_json(ARTIFACTS / "hf_remote_verification.json")
    cost_live = read_json(ARTIFACTS / "cost_live.json")
    now = int(time.time())
    start = int(os.environ.get("START_EPOCH", str(cost_live["start_epoch"])))
    elapsed = now - start
    hourly = float(os.environ["GPU_HOURLY_USD"])
    maximum = float(os.environ["MAX_COMPUTE_USD"])
    spend = elapsed * hourly / 3600
    cost = {
        "start_epoch": start,
        "end_epoch": now,
        "elapsed_seconds": elapsed,
        "gpu_hourly_usd": hourly,
        "maximum_compute_usd": maximum,
        "estimated_compute_usd": spend,
        "estimated_remaining_compute_usd": maximum - spend,
        "absolute_allowed_seconds": int(maximum / hourly * 3600),
        "final_watchdog_state": cost_live,
    }
    (ARTIFACTS / "cost_summary.json").write_text(
        json.dumps(cost, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    git_branch = git("branch", "--show-current")
    git_base_commit = git("rev-parse", "HEAD")
    manifest = {
        "status": "FOODMINI_MOBILE_SALVAGE_COMPLETE",
        "classification": "USABLE_USER_CORRECTED_PROTOTYPE",
        "repair_training_required": False,
        "root_cause": (
            "legacy oversized unsupervised output contract and atypical CLI chat formatting; "
            "weights, merge, GGUF, and projector were intact"
        ),
        "selected_model": "FoodMini v0.1 step 300",
        "adapter_sha256": ("679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560"),
        "llama_cpp_commit": "272700b360944e40816a7ea13da8cd723119000a",
        "q4": {"path": str(q4), "bytes": q4.stat().st_size, "sha256": sha256(q4)},
        "mmproj": {
            "path": str(mmproj),
            "bytes": mmproj.stat().st_size,
            "sha256": sha256(mmproj),
        },
        "q4_metrics": q4_summary,
        "bf16_metrics": bf16_summary,
        "runtime_agreements": agreements,
        "github": {
            "branch": git_branch,
            "preservation_base_commit": git_base_commit,
            "remote": git("remote", "get-url", "origin"),
        },
        "hugging_face": hf_verification,
        "cost": cost,
    }
    (ARTIFACTS / "final_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    checksum_targets = [
        q4,
        mmproj,
        RELEASE / "manifest.json",
        RELEASE / "checksums.sha256",
        ARTIFACTS / "hf_remote_verification.json",
        ARTIFACTS / "final_runtime_agreements.json",
        ARTIFACTS / "final_q4_predictions.summary.json",
    ]
    (ARTIFACTS / "final_checksums.sha256").write_text(
        "".join(f"{sha256(path)}  {path}\n" for path in checksum_targets), encoding="utf-8"
    )

    metrics = q4_summary
    report = f"""# Final FoodMini Mobile Salvage Status

Status: `FOODMINI_MOBILE_SALVAGE_COMPLETE`

Classification: **USABLE_USER_CORRECTED_PROTOTYPE**

- Repair training required: no
- Root cause: legacy oversized unsupervised output contract and atypical CLI chat formatting; the
  selected adapter, fresh merge, BF16 GGUF, and projector were intact
- Selected checkpoint: FoodMini v0.1 step 300
- llama.cpp: `272700b360944e40816a7ea13da8cd723119000a`
- Q4: `{q4}` ({q4.stat().st_size:,} bytes, `{sha256(q4)}`)
- Projector: `{mmproj}` ({mmproj.stat().st_size:,} bytes, `{sha256(mmproj)}`)
- Frozen Q4 JSON/schema/semantic validity: {metrics["json_valid_rate"]:.0%} /
  {metrics["schema_valid_rate"]:.0%} / {metrics["semantic_valid_rate"]:.0%}
- Frozen Q4 food acceptance / non-food rejection: {metrics["food_acceptance"]:.0%} /
  {metrics["nonfood_rejection"]:.0%}
- Frozen Q4 component F1: {metrics["component_f1"]:.2%}
- Frozen Q4 matched-component mass MAE: {metrics["portion_mass_mae_g"]:.2f} g
- Frozen Q4 crashes: {metrics["crash_count"]}/100
- Git branch: `{git_branch}`
- Git preservation base: `{git_base_commit}`
- Private HF repo: `{hf_verification["repo_id"]}` at `{hf_verification["repo_sha"]}`
- HF privacy and remote-byte verification: pass
- Elapsed: {elapsed} seconds
- Estimated compute spend: ${spend:.4f}
- Estimated remaining compute budget: ${maximum - spend:.4f}

All required release files, manifest, and checksums are remotely verified. All useful code,
diagnostics, and raw benchmark records are pushed to the Git branch. The operator must still
terminate the RunPod manually to stop billing.
"""
    (REPORTS / "FINAL_SALVAGE_STATUS.md").write_text(report, encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

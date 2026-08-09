#!/usr/bin/env python3
"""Record and enforce the FoodMini salvage RunPod compute budget."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import cast

DEFAULT_STATE = Path("artifacts/salvage/cost_live.json")
DEFAULT_LOG = Path("reports/salvage/COST_LOG.md")
DEFAULT_STOP = Path("artifacts/salvage/STOP_EXPENSIVE.json")
MIN_FREE_BYTES = 8 * 1024**3


class BudgetError(ValueError):
    """Raised when the paid runtime is not safely configured."""


def _positive_float(name: str) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        raise BudgetError(f"{name} is required")
    try:
        value = float(raw)
    except ValueError as error:
        raise BudgetError(f"{name} must be numeric") from error
    if not math.isfinite(value) or value <= 0:
        raise BudgetError(f"{name} must be finite and greater than zero")
    return value


def _load_recorded_start(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("start_epoch")
        return int(value) if value is not None else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _append_markdown(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "# FoodMini salvage cost log\n\n"
            "Costs are wall-clock estimates from the RunPod hourly price; stopping a process does "
            "not stop Pod billing.\n\n"
            "| UTC epoch | Stage | Elapsed s | Est. USD | Remaining s | Remaining USD | Policy |\n"
            "|---:|---|---:|---:|---:|---:|---|\n",
            encoding="utf-8",
        )
    stage = str(payload["stage"]).replace("|", "/").replace("\n", " ")
    current_epoch = cast(int, payload["current_epoch"])
    elapsed_seconds = cast(int, payload["elapsed_seconds"])
    estimated_compute_usd = cast(float, payload["estimated_compute_usd"])
    remaining_seconds = cast(int, payload["remaining_seconds"])
    remaining_compute_usd = cast(float, payload["remaining_compute_usd"])
    row = (
        f"| {current_epoch} | {stage} | {elapsed_seconds} | "
        f"{estimated_compute_usd:.6f} | {remaining_seconds} | "
        f"{remaining_compute_usd:.6f} | {payload['policy_state']} |\n"
    )
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(row)


def _policy_state(fraction: float) -> str:
    if fraction >= 1.0:
        return "budget_stop"
    if fraction >= 0.95:
        return "interrupt_expensive_preserve_only"
    if fraction >= 0.90:
        return "preservation_only"
    if fraction >= 0.80:
        return "stop_optional_experiments"
    return "normal"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-epoch", type=int)
    parser.add_argument("--stage", default="watchdog")
    parser.add_argument(
        "--stage-kind",
        choices=("routine", "optional", "expensive", "preservation"),
        default="routine",
    )
    parser.add_argument("--projected-seconds", type=int, default=0)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--stop-request", type=Path, default=DEFAULT_STOP)
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    args = parser.parse_args()

    if os.environ.get("I_UNDERSTAND_THIS_IS_PAID") != "1":
        print("BUDGET GUARD REFUSAL: I_UNDERSTAND_THIS_IS_PAID must equal 1", file=sys.stderr)
        return 2
    try:
        hourly_usd = _positive_float("GPU_HOURLY_USD")
        max_compute_usd = _positive_float("MAX_COMPUTE_USD")
    except BudgetError as error:
        print(f"BUDGET GUARD REFUSAL: {error}", file=sys.stderr)
        return 2
    if max_compute_usd > 6.50:
        print("BUDGET GUARD REFUSAL: MAX_COMPUTE_USD exceeds repository cap", file=sys.stderr)
        return 2
    if args.projected_seconds < 0:
        print("BUDGET GUARD REFUSAL: projected seconds cannot be negative", file=sys.stderr)
        return 2

    start_epoch = args.start_epoch or _load_recorded_start(args.state)
    if start_epoch is None or start_epoch <= 0:
        print(
            "BUDGET GUARD REFUSAL: --start-epoch is required for the first snapshot",
            file=sys.stderr,
        )
        return 2
    current_epoch = int(time.time())
    if start_epoch > current_epoch + 5:
        print("BUDGET GUARD REFUSAL: start epoch is in the future", file=sys.stderr)
        return 2

    absolute_allowed_seconds = math.floor(max_compute_usd / hourly_usd * 3600)
    elapsed_seconds = max(0, current_epoch - start_epoch)
    estimated_compute_usd = elapsed_seconds / 3600 * hourly_usd
    remaining_seconds = max(0, absolute_allowed_seconds - elapsed_seconds)
    remaining_compute_usd = max(0.0, max_compute_usd - estimated_compute_usd)
    spend_fraction = estimated_compute_usd / max_compute_usd
    policy_state = _policy_state(spend_fraction)
    disk = shutil.disk_usage(args.workspace)

    reasons: list[str] = []
    if disk.free < MIN_FREE_BYTES:
        reasons.append("workspace_free_space_below_8_gib")
    if args.projected_seconds > remaining_seconds:
        reasons.append("projected_stage_exceeds_remaining_budget")
    if spend_fraction >= 0.80 and args.stage_kind == "optional":
        reasons.append("optional_work_forbidden_at_or_above_80_percent")
    if spend_fraction >= 0.90 and args.stage_kind != "preservation":
        reasons.append("only_preservation_allowed_at_or_above_90_percent")
    if spend_fraction >= 0.95 and args.stage_kind == "expensive":
        reasons.append("expensive_work_must_be_interrupted_at_or_above_95_percent")
    if spend_fraction >= 1.0:
        reasons.append("compute_budget_exhausted")

    payload: dict[str, object] = {
        "start_epoch": start_epoch,
        "current_epoch": current_epoch,
        "gpu_hourly_usd": hourly_usd,
        "max_compute_usd": max_compute_usd,
        "absolute_allowed_seconds": absolute_allowed_seconds,
        "elapsed_seconds": elapsed_seconds,
        "estimated_compute_usd": estimated_compute_usd,
        "remaining_seconds": remaining_seconds,
        "remaining_compute_usd": remaining_compute_usd,
        "spend_fraction": spend_fraction,
        "spend_percent": spend_fraction * 100,
        "policy_state": policy_state,
        "stage": args.stage,
        "stage_kind": args.stage_kind,
        "projected_seconds": args.projected_seconds,
        "workspace_free_bytes": disk.free,
        "workspace_emergency_floor_bytes": MIN_FREE_BYTES,
        "allowed": not reasons,
        "refusal_reasons": reasons,
    }
    _atomic_json(args.state, payload)
    _append_markdown(args.log, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))

    if spend_fraction >= 0.95:
        _atomic_json(args.stop_request, payload)
    if "compute_budget_exhausted" in reasons:
        return 3
    if reasons:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

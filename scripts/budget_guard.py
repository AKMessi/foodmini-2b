#!/usr/bin/env python3
"""Print/log budget state and request graceful checkpoint-and-stop at the ceiling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.utils.budget import (
    BudgetConfigurationError,
    BudgetPolicy,
    append_cost_log,
    write_stop_request,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("artifacts/cost_log.jsonl"))
    parser.add_argument(
        "--stop-request", type=Path, default=Path("artifacts/GRACEFUL_STOP_REQUESTED.json")
    )
    parser.add_argument("--projected-hours", type=float, default=0.0)
    parser.add_argument(
        "--checkpoint-buffer-usd",
        type=float,
        default=0.05,
        help="request a graceful stop this many dollars before the compute ceiling",
    )
    parser.add_argument(
        "--warning-percentages",
        default="70,80,90",
        help="comma-separated spend percentages that emit prominent warnings",
    )
    args = parser.parse_args()
    try:
        policy = BudgetPolicy.from_environment()
    except BudgetConfigurationError as error:
        print(f"BUDGET GUARD DISABLED SAFELY: {error}")
        print("No paid stage should start until all budget variables are valid.")
        return 2
    try:
        warning_percentages = sorted(
            {
                float(value.strip())
                for value in args.warning_percentages.split(",")
                if value.strip()
            }
        )
    except ValueError:
        print("BUDGET GUARD DISABLED SAFELY: warning percentages must be numeric")
        return 2
    if args.checkpoint_buffer_usd < 0:
        print("BUDGET GUARD DISABLED SAFELY: checkpoint buffer cannot be negative")
        return 2
    if any(value <= 0 or value >= 100 for value in warning_percentages):
        print("BUDGET GUARD DISABLED SAFELY: warning percentages must be between 0 and 100")
        return 2
    snapshot = policy.snapshot()
    projected_cost = policy.projected_stage_cost(args.projected_hours)
    payload = {
        **snapshot.to_dict(),
        "projected_stage_hours": args.projected_hours,
        "projected_stage_cost_usd": projected_cost,
        "protected_reserve_usd": policy.protected_reserve_usd,
        "compute_ceiling_usd": policy.max_compute_usd,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    append_cost_log(args.log, snapshot)
    spend_percentage = 100.0 * snapshot.estimated_cost_usd / policy.max_compute_usd
    for warning_percentage in warning_percentages:
        if spend_percentage >= warning_percentage:
            print(
                f"*** WARNING: {warning_percentage:g}% SPEND THRESHOLD REACHED "
                f"({spend_percentage:.2f}% used) ***"
            )
    near_ceiling = (
        snapshot.estimated_cost_usd >= policy.max_compute_usd - args.checkpoint_buffer_usd
    )
    if near_ceiling:
        write_stop_request(args.stop_request, snapshot)
        print(
            "GRACEFUL CHECKPOINT-AND-STOP REQUESTED BEFORE THE "
            f"USD {policy.max_compute_usd:.2f} CEILING."
        )
        print("Stopping Python does not stop RunPod billing.")
        print("*** TERMINATE THE RUNPOD POD MANUALLY NOW ***")
        return 3
    if projected_cost > snapshot.remaining_compute_usd:
        print("Projected stage does not fit in the permitted remaining runtime.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

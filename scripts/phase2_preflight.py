#!/usr/bin/env python3
"""Fail-fast CPU preflight for the paid smoke, including partial-label safety."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from foodmini.data.audit import audit_records
from foodmini.data.manifest import read_jsonl_objects, read_manifest
from foodmini.training.supervision import (
    SupervisionTaskType,
    read_supervision_jsonl,
    validate_supervision_manifest_inheritance,
)
from foodmini.utils.budget import BudgetConfigurationError, BudgetPolicy

STUDENT_ID = "Qwen/Qwen3.5-2B"
STUDENT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_checks(checks: list[dict[str, Any]], ids: set[str]) -> list[str]:
    errors: list[str] = []
    check_ids = [str(item.get("example_id", "")) for item in checks]
    if len(check_ids) != len(set(check_ids)):
        errors.append("controlled checks contain duplicate example_id values")
    unknown = sorted(set(check_ids) - ids)
    if unknown:
        errors.append(f"controlled checks reference unknown examples: {unknown}")
    nonfood = {item["example_id"] for item in checks if item.get("is_food") is False}
    if len(nonfood) != 8:
        errors.append(
            f"controlled checks must contain all 8 non-food examples; found {len(nonfood)}"
        )
    for item in checks:
        if item.get("schema_valid_required") is not True:
            errors.append(f"{item.get('example_id')}: schema validity is not mandatory")
        if item.get("physical_bounds_required") is not True:
            errors.append(f"{item.get('example_id')}: physical bounds are not mandatory")
        if item.get("max_catastrophic_flags") != 0:
            errors.append(f"{item.get('example_id')}: catastrophic flag allowance must be zero")
    return errors


def validate_preflight(
    config_path: Path,
    *,
    require_training_dataset: bool,
    require_paid_environment: bool = False,
    environment: dict[str, str] | None = None,
) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    model = config.get("model", {})
    if model.get("id") != STUDENT_ID or model.get("revision") != STUDENT_REVISION:
        errors.append("config does not use the pinned student identity and revision")
    if config.get("production_training_enabled") is not False:
        errors.append("production_training_enabled must be false")
    training = config.get("training", {})
    if int(training.get("max_steps_cap", 10**9)) > 60:
        errors.append("max_steps_cap exceeds 60")
    if training.get("auto_continue_to_full_training") is not False:
        errors.append("automatic continuation to production training is not disabled")

    data = config.get("data", {})
    manifest_path = Path(data["canonical_manifest"])
    checks_path = Path(data["controlled_checks"])
    records = read_manifest(manifest_path)
    if len(records) != 20:
        errors.append(f"canonical smoke manifest has {len(records)} records, expected 20")
    food_count = sum(not item.is_non_food for item in records)
    if (food_count, len(records) - food_count) != (12, 8):
        errors.append("canonical smoke manifest must contain exactly 12 food and 8 non-food")
    audit = audit_records(records)
    if audit.has_critical or audit.warning_count:
        errors.append(
            f"manifest audit has {audit.critical_count} critical and "
            f"{audit.warning_count} warning findings"
        )
    for record in records:
        path = Path(record.local_image_path or "")
        if not path.is_file():
            errors.append(f"{record.example_id}: local image is missing")
        elif _sha256(path) != record.sha256:
            errors.append(f"{record.example_id}: SHA-256 mismatch")
    errors.extend(
        _validate_checks(
            read_jsonl_objects(checks_path), {item.example_id for item in records}
        )
    )

    training_path = Path(data["training_dataset"])
    task_counts: dict[str, int] = {}
    if not training_path.is_file():
        if require_training_dataset:
            errors.append("paid training dataset is absent")
    else:
        try:
            supervision = read_supervision_jsonl(training_path)
            errors.extend(validate_supervision_manifest_inheritance(supervision, records))
            for item in supervision:
                task_counts[item.task_type.value] = task_counts.get(item.task_type.value, 0) + 1
            expected_counts = {
                SupervisionTaskType.PORTION_NUTRITION.value: 3,
                SupervisionTaskType.FOOD_RECOGNITION.value: 9,
                SupervisionTaskType.NON_FOOD.value: 8,
            }
            if task_counts != expected_counts:
                errors.append(
                    f"training supervision task counts differ from required counts: {task_counts}"
                )
        except (OSError, KeyError, TypeError, ValueError) as error:
            errors.append(f"training supervision is invalid: {error}")

    if require_paid_environment:
        values = dict(os.environ) if environment is None else environment
        try:
            BudgetPolicy.from_environment(values).snapshot()
        except BudgetConfigurationError as error:
            errors.append(f"paid environment is invalid: {error}")
        if values.get("I_UNDERSTAND_THIS_IS_PAID") != "1":
            errors.append("I_UNDERSTAND_THIS_IS_PAID=1 is required")

    return {
        "passed": not errors,
        "errors": errors,
        "manifest_records": len(records),
        "food_records": food_count,
        "non_food_records": len(records) - food_count,
        "training_dataset_required": require_training_dataset,
        "training_dataset_present": training_path.is_file(),
        "task_counts": task_counts,
        "paid_environment_required": require_paid_environment,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_qlora.yaml"))
    parser.add_argument("--require-training-dataset", action="store_true")
    parser.add_argument("--require-paid-environment", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate_preflight(
        args.config,
        require_training_dataset=args.require_training_dataset,
        require_paid_environment=args.require_paid_environment,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

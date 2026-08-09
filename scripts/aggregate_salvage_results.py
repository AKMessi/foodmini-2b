#!/usr/bin/env python3
"""Aggregate preserved FoodMini forensic and final benchmark records."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/salvage"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def raw_output(record: dict[str, Any]) -> str:
    if "raw_output" in record:
        return str(record["raw_output"])
    return str(record["result"]["attempts"][-1]["raw_output"])


def decision(record: dict[str, Any]) -> bool | None:
    if record.get("normalized_decision"):
        return record["normalized_decision"] == "FOOD"
    match = re.search(r'"is_food"\s*:\s*(true|false)', raw_output(record), re.IGNORECASE)
    return match.group(1).lower() == "true" if match else None


def output_value(record: dict[str, Any]) -> dict[str, Any] | None:
    result = record.get("result", {})
    value = result.get("output")
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(raw_output(record))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def normalize(value: str) -> str:
    return " ".join(
        "".join(character.lower() if character.isalnum() else " " for character in value).split()
    )


def compare(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    left_by_id = {record["example_id"]: record for record in left}
    right_by_id = {record["example_id"]: record for record in right}
    ids = sorted(left_by_id.keys() & right_by_id.keys())
    decision_scored = decision_agree = exact_components = tp = fp = fn = 0
    for example_id in ids:
        left_record = left_by_id[example_id]
        right_record = right_by_id[example_id]
        left_decision = decision(left_record)
        right_decision = decision(right_record)
        if left_decision is not None and right_decision is not None:
            decision_scored += 1
            decision_agree += int(left_decision == right_decision)
        left_value = output_value(left_record) or {}
        right_value = output_value(right_record) or {}
        left_names = {normalize(item["name"]) for item in left_value.get("foods", [])}
        right_names = {normalize(item["name"]) for item in right_value.get("foods", [])}
        exact_components += int(left_names == right_names)
        tp += len(left_names & right_names)
        fp += len(right_names - left_names)
        fn += len(left_names - right_names)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    component_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "examples": len(ids),
        "decision_scored": decision_scored,
        "classification_agreement": decision_agree / decision_scored if decision_scored else None,
        "exact_component_set_agreement": exact_components / len(ids) if ids else None,
        "component_agreement_precision": precision,
        "component_agreement_recall": recall,
        "component_agreement_f1": component_f1,
    }


def main() -> int:
    binary_names = [
        "binary_base_transformers.jsonl",
        "binary_adapter_transformers.jsonl",
        "binary_merged_transformers.jsonl",
        "binary_bf16_mtmd.jsonl",
        "binary_bf16_server.jsonl",
    ]
    combined: list[dict[str, Any]] = []
    for name in binary_names:
        combined.extend(read_jsonl(ARTIFACTS / name))
    write_jsonl(ARTIFACTS / "binary_predictions.jsonl", combined)

    adapter_binary = read_jsonl(ARTIFACTS / "binary_adapter_transformers.jsonl")
    merged_binary = read_jsonl(ARTIFACTS / "binary_merged_transformers.jsonl")
    write_json(
        ARTIFACTS / "merge_parity.json",
        {
            "selected_adapter_sha256": (
                "679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560"
            ),
            "diagnostic_binary": compare(adapter_binary, merged_binary),
        },
    )

    adapter = read_jsonl(ARTIFACTS / "final_adapter_transformers_predictions.jsonl")
    merged = read_jsonl(ARTIFACTS / "final_merged_transformers_predictions.jsonl")
    bf16 = read_jsonl(ARTIFACTS / "final_bf16_predictions.jsonl")
    q4 = read_jsonl(ARTIFACTS / "final_q4_predictions.jsonl")
    write_json(
        ARTIFACTS / "final_runtime_agreements.json",
        {
            "adapter_vs_merged": compare(adapter, merged),
            "merged_vs_bf16": compare(merged, bf16),
            "bf16_vs_q4": compare(bf16, q4),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

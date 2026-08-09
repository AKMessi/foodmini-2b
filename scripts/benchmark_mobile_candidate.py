#!/usr/bin/env python3
"""Benchmark a FoodMini candidate through the canonical llama.cpp client contract."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

from run_foodmini_llamacpp import infer
from validate_mobile_output import load_mobile_schema

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT = ROOT / "prompts/foodmini_mobile_v1.txt"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def normalize_name(value: str) -> str:
    return " ".join(
        "".join(character.lower() if character.isalnum() else " " for character in value).split()
    )


def memory_snapshot(server_pid: int | None) -> tuple[float | None, float | None]:
    host_mb = None
    if server_pid:
        status = Path(f"/proc/{server_pid}/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    host_mb = float(line.split()[1]) / 1024
                    break
    gpu_mb = None
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    values = [float(line.strip()) for line in completed.stdout.splitlines() if line.strip()]
    if values:
        gpu_mb = max(values)
    return host_mb, gpu_mb


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    food_total = food_correct = nonfood_total = nonfood_correct = 0
    json_valid = schema_valid = semantic_valid = catastrophic = crashes = retries = 0
    tp = fp = fn = 0
    mass_errors: list[float] = []
    mass_pct_errors: list[float] = []
    latencies: list[float] = []
    host_peaks: list[float] = []
    gpu_peaks: list[float] = []
    for record in records:
        expected = record["expected"]
        result = record["result"]
        attempts = result["attempts"]
        selected = next(
            (
                attempt
                for attempt in reversed(attempts)
                if attempt["error"] is None and attempt["validation"]["semantic_valid"]
            ),
            attempts[-1],
        )
        validation = selected["validation"]
        json_valid += int(validation["json_valid"])
        schema_valid += int(validation["schema_valid"])
        semantic_valid += int(validation["semantic_valid"])
        catastrophic += int(not validation["semantic_valid"])
        crashes += int(any(attempt["error"] is not None for attempt in attempts))
        retries += int(result["retry_count"])
        prediction = result["output"] if result["ok"] else None
        predicted_is_food = prediction.get("is_food") if isinstance(prediction, dict) else None
        if expected["is_food"]:
            food_total += 1
            food_correct += int(predicted_is_food is True)
        else:
            nonfood_total += 1
            nonfood_correct += int(predicted_is_food is False)

        expected_by_name = {
            normalize_name(food["name"]): food for food in expected.get("foods", [])
        }
        predicted_by_name = {
            normalize_name(food["name"]): food
            for food in (prediction or {}).get("foods", [])
            if normalize_name(food.get("name", ""))
        }
        expected_names = set(expected_by_name)
        predicted_names = set(predicted_by_name)
        tp += len(expected_names & predicted_names)
        fp += len(predicted_names - expected_names)
        fn += len(expected_names - predicted_names)
        for name in expected_names & predicted_names:
            actual = float(expected_by_name[name]["mass_g"])
            predicted = float(predicted_by_name[name]["mass_g"])
            mass_errors.append(abs(predicted - actual))
            if actual:
                mass_pct_errors.append(abs(predicted - actual) / actual * 100)
        latencies.append(float(result["latency_seconds"]))
        if record.get("peak_host_ram_mb") is not None:
            host_peaks.append(float(record["peak_host_ram_mb"]))
        if record.get("peak_vram_mb") is not None:
            gpu_peaks.append(float(record["peak_vram_mb"]))

    count = len(records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "example_count": count,
        "json_valid_rate": json_valid / count,
        "schema_valid_rate": schema_valid / count,
        "semantic_valid_rate": semantic_valid / count,
        "catastrophic_output_rate": catastrophic / count,
        "food_acceptance": food_correct / food_total if food_total else None,
        "nonfood_rejection": nonfood_correct / nonfood_total if nonfood_total else None,
        "food_nonfood_accuracy": (food_correct + nonfood_correct) / count,
        "component_precision": precision,
        "component_recall": recall,
        "component_f1": f1,
        "component_true_positives": tp,
        "component_false_positives": fp,
        "component_false_negatives": fn,
        "mass_scored_components": len(mass_errors),
        "portion_mass_mae_g": sum(mass_errors) / len(mass_errors) if mass_errors else None,
        "portion_mass_mape_percent": (
            sum(mass_pct_errors) / len(mass_pct_errors) if mass_pct_errors else None
        ),
        "mean_latency_seconds": sum(latencies) / len(latencies),
        "p95_latency_seconds": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_host_ram_mb": max(host_peaks) if host_peaks else None,
        "peak_vram_mb": max(gpu_peaks) if gpu_peaks else None,
        "retry_rate": retries / count,
        "crash_count": crashes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8091/v1/chat/completions")
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--server-pid", type=int)
    args = parser.parse_args()

    manifest = read_jsonl(args.manifest)
    if args.max_examples is not None:
        manifest = manifest[: args.max_examples]
    schema = load_mobile_schema(args.schema) if args.schema else load_mobile_schema()
    prompt = args.prompt.read_text(encoding="utf-8").strip()
    results: list[dict[str, Any]] = []
    for index, source in enumerate(manifest, start=1):
        expected = {
            "is_food": not source["is_non_food"],
            "foods": [
                {"name": name, "mass_g": round(mass)}
                for name, mass in source.get("component_masses_g", {}).items()
            ],
        }
        result = infer(
            Path(source["local_image_path"]),
            url=args.url,
            prompt=prompt,
            schema=schema,
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
        host_mb, gpu_mb = memory_snapshot(args.server_pid)
        results.append(
            {
                "example_id": source["example_id"],
                "variant": args.variant,
                "image_sha256": source["sha256"],
                "expected": expected,
                "result": result,
                "peak_host_ram_mb": host_mb,
                "peak_vram_mb": gpu_mb,
                "runtime_contract": {
                    "temperature": 0,
                    "top_k": 1,
                    "parallel": 1,
                    "prompt_cache": False,
                    "seed": args.seed,
                    "max_tokens": args.max_tokens,
                    "one_image_per_request": True,
                    "json_schema_constrained": True,
                },
            }
        )
        write_jsonl(args.output, results)
        print(f"{args.variant}: {index}/{len(manifest)}", flush=True)
    summary = summarize(results)
    summary["variant"] = args.variant
    summary["manifest"] = str(args.manifest)
    summary["manifest_sha256"] = (
        __import__("hashlib").sha256(args.manifest.read_bytes()).hexdigest()
    )
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["crash_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

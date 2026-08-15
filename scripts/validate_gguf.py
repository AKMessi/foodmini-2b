#!/usr/bin/env python3
"""Run real-image FoodMini GGUF validation with the pinned llama.cpp mtmd CLI."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_manifest
from foodmini.evaluation.safety import catastrophic_reasons
from foodmini.training.formatting import PRODUCTION_SYSTEM_PROMPT
from foodmini.validation import validate_prediction


def child_peak_memory_mb() -> float | None:
    """Return child-process peak RSS where the host exposes it.

    Windows has no ``resource`` module. The validator is still importable and its
    CPU-only contract tests remain runnable there; GPU execution is Linux-only.
    """
    if os.name != "posix":
        return None
    resource_module: Any = importlib.import_module("resource")
    usage = resource_module.getrusage(resource_module.RUSAGE_CHILDREN)
    return float(usage.ru_maxrss) / 1024


def record_image_sha256(record: Any) -> str:
    """Return the canonical manifest checksum field used by ExampleRecord."""
    return str(record.sha256)


def parse_last_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            objects.append(value)
    return (objects[-1], None) if objects else (None, "response contains no valid JSON object")


def gpu_memory_sampler(stop: threading.Event, samples: list[float]) -> None:
    while not stop.wait(0.1):
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in result.stdout.splitlines():
            try:
                samples.append(float(line.strip()))
            except ValueError:
                pass


def build_command(binary: Path, model: Path, mmproj: Path, image: str) -> list[str]:
    """Build arguments accepted by the pinned llama-mtmd-cli revision."""
    # Qwen3.5's exported tool-capable Jinja template raises "No user query found"
    # in mtmd-cli when a separate system message is combined with one-shot -p.
    # Keep the complete production instruction, but place it in the user turn.
    prompt = (
        f"{PRODUCTION_SYSTEM_PROMPT}\n\n"
        "Analyze this image using the complete production food-analysis schema."
    )
    return [
        str(binary),
        "-m",
        str(model),
        "--mmproj",
        str(mmproj),
        "--image",
        image,
        "--prompt",
        prompt,
        "--gpu-layers",
        "99",
        "--ctx-size",
        "4096",
        "--image-min-tokens",
        "1024",
        "--image-max-tokens",
        "1024",
        "--predict",
        "256",
        "--temperature",
        "0",
        "--seed",
        "42",
    ]


def require_success(return_code: int, variant: str, example_id: str) -> None:
    """Fail fast instead of repeating a deterministic runtime crash across the batch."""
    if return_code != 0:
        raise RuntimeError(
            f"{variant} failed for {example_id} with return code {return_code}; batch stopped"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--food-examples", type=int, default=10)
    parser.add_argument("--non-food-examples", type=int, default=5)
    args = parser.parse_args()

    for path in (args.binary, args.model, args.mmproj, args.manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    records = read_manifest(args.manifest)
    non_food = [record for record in records if record.is_non_food][: args.non_food_examples]
    food = [record for record in records if not record.is_non_food][: args.food_examples]
    selected = non_food + food
    if len(non_food) != args.non_food_examples or len(food) != args.food_examples:
        raise ValueError("manifest does not contain the requested food/non-food validation mix")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for index, record in enumerate(selected, 1):
        image = record.local_image_path or record.image_path_or_url
        command = build_command(args.binary, args.model, args.mmproj, image)
        stop = threading.Event()
        gpu_samples: list[float] = []
        sampler = threading.Thread(target=gpu_memory_sampler, args=(stop, gpu_samples), daemon=True)
        before_host = child_peak_memory_mb()
        started = time.perf_counter()
        sampler.start()
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        stop.set()
        sampler.join()
        latency = time.perf_counter() - started
        after_host = child_peak_memory_mb()
        raw = completed.stdout + completed.stderr
        prediction, parse_error = parse_last_object(raw)
        schema_errors = (
            validate_prediction(prediction) if prediction is not None else ["invalid JSON"]
        )
        catastrophic = (
            catastrophic_reasons(prediction) if prediction is not None else ["invalid_json"]
        )
        if prediction is not None and record.is_non_food and prediction.get("is_food") is True:
            catastrophic.append("non_food_food_hallucination")
        if prediction is not None and not record.is_non_food and prediction.get("is_food") is False:
            catastrophic.append("grounded_food_rejected")
        results.append(
            {
                "example_id": record.example_id,
                "expected_is_food": not record.is_non_food,
                "image_sha256": record_image_sha256(record),
                "variant": args.variant,
                "return_code": completed.returncode,
                "raw_text": raw,
                "prediction": prediction,
                "parse_error": parse_error,
                "schema_errors": schema_errors,
                "catastrophic_reasons": sorted(set(catastrophic)),
                "latency_seconds": latency,
                "peak_gpu_memory_mb": max(gpu_samples) if gpu_samples else None,
                "peak_child_host_memory_mb": (
                    max(before_host, after_host)
                    if before_host is not None and after_host is not None
                    else None
                ),
            }
        )
        args.output.write_text(
            "".join(json.dumps(item, sort_keys=True) + "\n" for item in results),
            encoding="utf-8",
        )
        print(f"VALIDATED {index}/{len(selected)}", flush=True)
        require_success(completed.returncode, args.variant, record.example_id)

    valid_json = sum(item["prediction"] is not None for item in results)
    schema_valid = sum(not item["schema_errors"] for item in results)
    catastrophic_count = sum(bool(item["catastrophic_reasons"]) for item in results)
    correct_food_state = sum(
        item["prediction"] is not None
        and item["prediction"].get("is_food") is item["expected_is_food"]
        for item in results
    )
    summary = {
        "variant": args.variant,
        "example_count": len(results),
        "valid_json_rate": valid_json / len(results),
        "schema_valid_rate": schema_valid / len(results),
        "catastrophic_output_rate": catastrophic_count / len(results),
        "food_non_food_accuracy": correct_food_state / len(results),
        "mean_latency_seconds": sum(item["latency_seconds"] for item in results) / len(results),
        "peak_gpu_memory_mb": max(item["peak_gpu_memory_mb"] or 0.0 for item in results),
        "peak_child_host_memory_mb": max(item["peak_child_host_memory_mb"] for item in results),
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

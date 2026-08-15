#!/usr/bin/env python3
"""Run deterministic FoodMini binary forensics through llama-mtmd-cli."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any


def child_peak_host_ram_mb() -> float | None:
    if os.name != "posix":
        return None
    resource_module: Any = importlib.import_module("resource")
    return float(resource_module.getrusage(resource_module.RUSAGE_CHILDREN).ru_maxrss) / 1024


PROMPT = """Look carefully at the image.
Is the primary content edible food or drink?
Answer exactly:
FOOD
or
NOT_FOOD"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalize_decision(text: str) -> str | None:
    matches = re.findall(r"(?m)^\s*(NOT_FOOD|FOOD)\s*$", text.upper())
    return matches[-1] if matches else None


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jinja", action="store_true")
    args = parser.parse_args()

    for path in (args.binary, args.model, args.mmproj, args.manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    records = read_jsonl(args.manifest)
    if args.max_examples is not None:
        records = records[: args.max_examples]
    results: list[dict[str, Any]] = []
    args.prompt_dir.mkdir(parents=True, exist_ok=True)
    rendered = "<|im_start|>user\n<__media__>" + PROMPT + "<|im_end|>\n<|im_start|>assistant\n"
    for index, record in enumerate(records, start=1):
        command = [
            str(args.binary),
            "-m",
            str(args.model),
            "--mmproj",
            str(args.mmproj),
            "--image",
            str(record["local_image_path"]),
            "--prompt",
            PROMPT,
            "--gpu-layers",
            "99",
            "--ctx-size",
            "4096",
            "--parallel",
            "1",
            "--predict",
            str(args.max_new_tokens),
            "--temperature",
            "0",
            "--seed",
            str(args.seed),
        ]
        if args.jinja:
            command.append("--jinja")
        started = time.perf_counter()
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        latency = time.perf_counter() - started
        decision = normalize_decision(completed.stdout)
        expected = "NOT_FOOD" if record["is_non_food"] else "FOOD"
        token_match = re.search(r"with (\d+) new tokens", completed.stderr)
        result = {
            "example_id": record["example_id"],
            "variant": args.variant,
            "expected_decision": expected,
            "rendered_message": rendered,
            "runtime_template_mode": "embedded_jinja" if args.jinja else "built_in_non_jinja",
            "system_prompt": None,
            "user_prompt": PROMPT,
            "image_token_placement": "<__media__> immediately before prompt text in user turn",
            "special_tokens": {
                "eos": {"text": "<|im_end|>", "id": 248046},
                "image": {"text": "<|image_pad|>", "id": 248056},
                "vision_start": {"text": "<|vision_start|>", "id": 248053},
                "vision_end": {"text": "<|vision_end|>", "id": 248054},
            },
            "processor_metadata": {
                "projector": "qwen3vl_merger",
                "image_size": 768,
                "patch_size": 16,
                "spatial_merge": 2,
                "dynamic_image_tokens": True,
                "observed_image_tokens": int(token_match.group(1)) if token_match else None,
            },
            "generation_parameters": {
                "temperature": 0,
                "parallel": 1,
                "seed": args.seed,
                "max_new_tokens": args.max_new_tokens,
                "ctx_size": 4096,
                "prompt_cache": False,
                "image_min_tokens": None,
                "image_max_tokens": None,
                "jinja": args.jinja,
            },
            "command": command,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "raw_output": completed.stdout + completed.stderr,
            "normalized_decision": decision,
            "return_code": completed.returncode,
            "latency_seconds": latency,
            "error": None if completed.returncode == 0 else f"return code {completed.returncode}",
            "correct": decision == expected,
            "peak_child_host_ram_mb": child_peak_host_ram_mb(),
        }
        results.append(result)
        write_jsonl(args.output, results)
        (args.prompt_dir / f"{record['example_id']}.{args.variant}.json").write_text(
            json.dumps(
                {
                    key: result[key]
                    for key in (
                        "example_id",
                        "variant",
                        "rendered_message",
                        "runtime_template_mode",
                        "system_prompt",
                        "user_prompt",
                        "image_token_placement",
                        "special_tokens",
                        "processor_metadata",
                        "generation_parameters",
                        "command",
                    )
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"{args.variant}: {index}/{len(records)}", flush=True)

    food = [record for record in results if record["expected_decision"] == "FOOD"]
    nonfood = [record for record in results if record["expected_decision"] == "NOT_FOOD"]
    summary = {
        "variant": args.variant,
        "records": len(results),
        "food_acceptance": sum(record["normalized_decision"] == "FOOD" for record in food)
        / len(food),
        "nonfood_rejection": sum(record["normalized_decision"] == "NOT_FOOD" for record in nonfood)
        / len(nonfood),
        "accuracy": sum(bool(record["correct"]) for record in results) / len(results),
        "errors": sum(record["return_code"] != 0 for record in results),
        "invalid_decisions": sum(record["normalized_decision"] is None for record in results),
        "mean_latency_seconds": sum(float(record["latency_seconds"]) for record in results)
        / len(results),
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

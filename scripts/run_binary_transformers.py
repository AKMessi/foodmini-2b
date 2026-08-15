#!/usr/bin/env python3
"""Run deterministic FoodMini binary image forensics through Transformers."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from pathlib import Path
from typing import Any


def host_peak_ram_mb() -> float:
    if os.name == "posix":
        resource_module: Any = importlib.import_module("resource")
        return float(resource_module.getrusage(resource_module.RUSAGE_SELF).ru_maxrss) / 1024
    import psutil

    return float(psutil.Process().memory_info().rss) / 1024**2


PROMPT = """Look carefully at the image.
Is the primary content edible food or drink?
Answer exactly:
FOOD
or
NOT_FOOD"""
BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def local_base() -> Path:
    root = Path(os.environ.get("HF_HOME", "/workspace/hf-cache"))
    candidate = root / "hub/models--Qwen--Qwen3.5-2B/snapshots" / BASE_REVISION
    if not (candidate / "config.json").is_file():
        raise FileNotFoundError(candidate)
    return candidate


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalize_decision(text: str) -> str | None:
    normalized = "_".join(text.upper().strip().replace("-", "_").split())
    if normalized == "NOT_FOOD" or normalized.startswith("NOT_FOOD_"):
        return "NOT_FOOD"
    if normalized == "FOOD" or normalized.startswith("FOOD_"):
        return "FOOD"
    return None


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_path = args.model or local_base()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    records = read_jsonl(args.manifest)
    if args.max_examples is not None:
        records = records[: args.max_examples]
    args.prompt_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        image = record["local_image_path"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        rendered = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_record: dict[str, Any] = {
            "example_id": record["example_id"],
            "variant": args.variant,
            "messages": messages,
            "rendered_chat_template": rendered,
            "chat_template": processor.tokenizer.chat_template,
            "system_prompt": None,
            "user_prompt": PROMPT,
            "image_token_placement": "first user-content item before prompt text",
            "special_tokens_map": processor.tokenizer.special_tokens_map,
        }
        raw_output = ""
        decision = None
        error = None
        latency = None
        input_tokens = None
        rendered_input = None
        try:
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            input_tokens = int(inputs["input_ids"].shape[1])
            rendered_input = processor.tokenizer.decode(
                inputs["input_ids"][0], skip_special_tokens=False
            )
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(  # type: ignore[misc]
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
            latency = time.perf_counter() - started
            tail = generated[:, inputs["input_ids"].shape[1] :]
            raw_output = processor.batch_decode(tail, skip_special_tokens=True)[0]
            decision = normalize_decision(raw_output)
        except Exception as caught:  # Preserve per-image failures for forensic classification.
            error = f"{caught.__class__.__name__}: {caught}"
        prompt_record["rendered_model_input"] = rendered_input
        (args.prompt_dir / f"{record['example_id']}.{args.variant}.json").write_text(
            json.dumps(prompt_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        expected = "NOT_FOOD" if record["is_non_food"] else "FOOD"
        results.append(
            {
                "example_id": record["example_id"],
                "variant": args.variant,
                "expected_decision": expected,
                "rendered_message": rendered,
                "system_prompt": None,
                "user_prompt": PROMPT,
                "image_token_placement": "first user-content item before prompt text",
                "generation_parameters": {
                    "temperature": 0,
                    "do_sample": False,
                    "seed": args.seed,
                    "max_new_tokens": args.max_new_tokens,
                    "use_cache": True,
                },
                "input_tokens": input_tokens,
                "raw_output": raw_output,
                "normalized_decision": decision,
                "latency_seconds": latency,
                "error": error,
                "correct": decision == expected,
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2,
                "peak_host_ram_mb": host_peak_ram_mb(),
            }
        )
        write_jsonl(args.output, results)
        print(f"{args.variant}: {index}/{len(records)}", flush=True)

    food = [record for record in results if record["expected_decision"] == "FOOD"]
    nonfood = [record for record in results if record["expected_decision"] == "NOT_FOOD"]
    summary = {
        "variant": args.variant,
        "records": len(results),
        "food_acceptance": (
            sum(record["normalized_decision"] == "FOOD" for record in food) / len(food)
            if food
            else None
        ),
        "nonfood_rejection": (
            sum(record["normalized_decision"] == "NOT_FOOD" for record in nonfood) / len(nonfood)
            if nonfood
            else None
        ),
        "accuracy": sum(bool(record["correct"]) for record in results) / len(results),
        "errors": sum(record["error"] is not None for record in results),
        "invalid_decisions": sum(record["normalized_decision"] is None for record in results),
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

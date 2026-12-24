#!/usr/bin/env python3
"""Benchmark compact FoodMini output through adapter-loaded or merged Transformers."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmark_mobile_candidate import summarize, write_jsonl
from validate_mobile_output import load_mobile_schema, validate_mobile_output

resource: Any = importlib.import_module("resource") if os.name == "posix" else None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT = ROOT / "prompts/foodmini_mobile_v1.txt"


def build_json_schema_logits_processor(tokenizer: Any, schema: dict[str, Any]) -> Any:
    """Build a JSON-schema constrained logits processor for Transformers parity with llama.cpp."""
    try:
        from outlines.processors import JSONLogitsProcessor

        return JSONLogitsProcessor(json.dumps(schema), tokenizer)
    except ImportError:
        pass
    try:
        import llguidance  # type: ignore[import-not-found]
        from llguidance.hf import from_tokenizer  # type: ignore[import-not-found]
        from llguidance.torch import LLMatcher  # type: ignore[import-not-found]

        _ = (llguidance, from_tokenizer, LLMatcher)
    except ImportError:
        pass
    raise RuntimeError(
        "--constrained-decoding requested, but neither `outlines` nor `llguidance` is installed. "
        "Install `outlines` (or run through llama-server) so Transformers and GGUF share the exact "
        "same JSON-schema grammar."
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def expected_output(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "is_food": not source["is_non_food"],
        "foods": [
            {"name": name, "mass_g": round(mass)}
            for name, mass in source.get("component_masses_g", {}).items()
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-pixels", type=int, default=262144)
    parser.add_argument("--constrained-decoding", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    schema = load_mobile_schema(args.schema) if args.schema else load_mobile_schema()
    prompt = args.prompt.read_text(encoding="utf-8").strip()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    # Pin image resolution identically to training and llama.cpp mmproj evaluation.
    size = processor.image_processor.size
    size["longest_edge"] = int(args.max_pixels)
    size["shortest_edge"] = min(int(size.get("shortest_edge", args.max_pixels)), int(args.max_pixels))
    logits_processor = (
        [build_json_schema_logits_processor(processor.tokenizer, schema)]
        if args.constrained_decoding
        else None
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    sources = read_jsonl(args.manifest)
    if args.max_examples is not None:
        sources = sources[: args.max_examples]
    results: list[dict[str, Any]] = []
    for index, source in enumerate(sources, start=1):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": source["local_image_path"]},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        started = time.perf_counter()
        error = None
        raw_output = ""
        try:
            with torch.inference_mode():
                generate_kwargs: dict[str, Any] = {
                    "max_new_tokens": args.max_tokens,
                    "do_sample": False,
                    "use_cache": True,
                    "pad_token_id": processor.tokenizer.eos_token_id,
                }
                if logits_processor is not None:
                    generate_kwargs["logits_processor"] = logits_processor
                generated = model.generate(**inputs, **generate_kwargs)
            tail = generated[:, inputs["input_ids"].shape[1] :]
            raw_output = processor.batch_decode(tail, skip_special_tokens=True)[0]
        except Exception as caught:  # Preserve failures as benchmark records.
            error = f"{caught.__class__.__name__}: {caught}"
        latency = time.perf_counter() - started
        validation = validate_mobile_output(raw_output, schema)
        result = {
            "ok": error is None and validation.semantic_valid,
            "output": validation.value if error is None and validation.semantic_valid else None,
            "failure": None if error is None and validation.semantic_valid else {"error": error},
            "attempts": [
                {
                    "attempt": 1,
                    "http_status": 200 if error is None else 0,
                    "raw_response": raw_output,
                    "raw_output": raw_output,
                    "response": {},
                    "validation": asdict(validation),
                    "error": error,
                    "latency_seconds": latency,
                }
            ],
            "retry_count": 0,
            "latency_seconds": latency,
        }
        results.append(
            {
                "example_id": source["example_id"],
                "variant": args.variant,
                "image_sha256": source["sha256"],
                "expected": expected_output(source),
                "result": result,
                "peak_host_ram_mb": (
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                    if resource is not None
                    else None
                ),
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2,
                "runtime_contract": {
                    "temperature": 0,
                    "seed": args.seed,
                    "max_tokens": args.max_tokens,
                    "max_pixels": args.max_pixels,
                    "enable_thinking": False,
                    "one_image_per_request": True,
                    "json_schema_constrained": bool(args.constrained_decoding),
                },
            }
        )
        write_jsonl(args.output, results)
        print(f"{args.variant}: {index}/{len(sources)}", flush=True)
    summary = summarize(results)
    summary["variant"] = args.variant
    summary["manifest"] = str(args.manifest)
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["crash_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

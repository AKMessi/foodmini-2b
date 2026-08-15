#!/usr/bin/env python3
"""Run v0.2 benchmark inference via Transformers or a pinned llama.cpp server."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from foodmini.evaluation.benchmark import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
PROMPT = (ROOT / "prompts/foodmini_mobile_v1.txt").read_text(encoding="utf-8")
MOBILE_SCHEMA = json.loads(
    (ROOT / "schemas/foodmini_mobile_v1.schema.json").read_text(encoding="utf-8")
)


@dataclass(frozen=True)
class MobileValidation:
    value: dict[str, Any] | None
    schema_valid: bool
    semantic_valid: bool


def validate_mobile_output(raw: str) -> MobileValidation:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return MobileValidation(None, False, False)
    if not isinstance(value, dict):
        return MobileValidation(None, False, False)
    schema_valid = not list(Draft202012Validator(MOBILE_SCHEMA).iter_errors(value))
    semantic_valid = schema_valid and (
        (value["is_food"] is False and value["foods"] == [])
        or (value["is_food"] is True and bool(value["foods"]))
    )
    return MobileValidation(value, schema_valid, semantic_valid)


def image_data_uri(path_or_url: str) -> str:
    if path_or_url.startswith(("http://", "https://")):
        with urllib.request.urlopen(path_or_url, timeout=60) as response:
            payload = response.read()
            content_type = response.headers.get_content_type()
    else:
        path = Path(path_or_url)
        payload = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{content_type};base64,{base64.b64encode(payload).decode('ascii')}"


def server_runner(url: str) -> Callable[[str], tuple[str, dict[str, Any]]]:
    schema = json.loads(
        (ROOT / "schemas/foodmini_mobile_v1.schema.json").read_text(encoding="utf-8")
    )

    def run(image: str) -> tuple[str, dict[str, Any]]:
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_data_uri(image)}},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            "temperature": 0,
            "top_k": 1,
            "seed": 42,
            "max_tokens": 128,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "json_schema": schema,
        }
        request = urllib.request.Request(
            f"{url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            value = json.load(response)
        choice = value["choices"][0]
        return str(choice["message"]["content"]), {"finish_reason": choice.get("finish_reason")}

    return run


def transformers_runner(
    model_id: str, revision: str | None, adapter: Path | None
) -> tuple[Callable[[str], tuple[str, dict[str, Any]]], Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, device_map="auto"
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def run(image: str) -> tuple[str, dict[str, Any]]:
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}],
            }
        ]
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model.generate(  # type: ignore[misc]
                **encoded, max_new_tokens=128, do_sample=False
            )
        generated = output[0, encoded["input_ids"].shape[-1] :]
        raw = processor.tokenizer.decode(generated, skip_special_tokens=True)
        truncated = (
            len(generated) >= 128 and generated[-1].item() != processor.tokenizer.eos_token_id
        )
        return raw, {"finish_reason": "length" if truncated else "stop"}

    return run, torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--backend", choices=("transformers", "llamacpp-server"), required=True)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--server-url", default="http://127.0.0.1:8091")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.dry_run == args.execute:
        raise ValueError("choose exactly one of --dry-run or --execute")
    benchmark = load_jsonl(args.benchmark)
    if args.dry_run:
        print(
            json.dumps(
                {"backend": args.backend, "examples": len(benchmark), "output": str(args.output)},
                indent=2,
            )
        )
        return 0
    torch_module = None
    if args.backend == "transformers":
        if not args.model:
            raise ValueError("--model is required for Transformers")
        run, torch_module = transformers_runner(args.model, args.revision, args.adapter)
    else:
        run = server_runner(args.server_url)
    import psutil

    results: list[dict[str, Any]] = []
    for expected in benchmark:
        started = time.perf_counter()
        error = None
        raw = ""
        metadata: dict[str, Any] = {}
        try:
            raw, metadata = run(str(expected["image"]["path_or_url"]))
        except Exception as caught:
            error = f"{type(caught).__name__}: {caught}"
        latency = time.perf_counter() - started
        validation = validate_mobile_output(raw) if error is None else None
        result = {
            "example_id": expected["example_id"],
            "raw_text": raw,
            "prediction": validation.value if validation else None,
            "schema_valid": validation.schema_valid if validation else False,
            "semantic_valid": validation.semantic_valid if validation else False,
            "catastrophic": validation is None or not validation.semantic_valid,
            "truncated": metadata.get("finish_reason") == "length",
            "repeated": False,
            "image_ingestion_ok": error is None,
            "latency_seconds": latency,
            "peak_gpu_memory_mb": (
                torch_module.cuda.max_memory_allocated() / 1024**2
                if torch_module is not None
                else None
            ),
            "peak_host_memory_mb": psutil.Process().memory_info().rss / 1024**2,
            "retries": 0,
            "crash": error is not None,
            "error": error,
        }
        results.append(result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            "".join(json.dumps(item, sort_keys=True) + "\n" for item in results), encoding="utf-8"
        )
        print(f"EVALUATED {len(results)}/{len(benchmark)}", flush=True)
    return int(any(item["crash"] for item in results))


if __name__ == "__main__":
    raise SystemExit(main())

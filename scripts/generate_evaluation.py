#!/usr/bin/env python3
"""Generate resumable production-schema predictions on a frozen manifest."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_manifest
from foodmini.training.formatting import FormatTaxMode, OptionalContext, Qwen35ConversationAdapter
from foodmini.utils.jsonl import AppendOnlyJsonl
from foodmini.validation import load_schema, load_schema_v2

STUDENT_ID = "Qwen/Qwen3.5-2B"
STUDENT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def resolve_model_source(merged: Path | None) -> tuple[str | Path, str | None, bool]:
    """Return (path_or_id, revision, local_files_only), auto-downloading on Colab when needed."""
    if merged is not None:
        return merged, None, True
    root = Path(os.environ.get("HF_HOME", "/workspace/hf-cache"))
    for candidate in (
        root / "hub" / "models--Qwen--Qwen3.5-2B" / "snapshots" / STUDENT_REVISION,
        root / "models--Qwen--Qwen3.5-2B" / "snapshots" / STUDENT_REVISION,
    ):
        if (candidate / "config.json").is_file() and (
            (candidate / "preprocessor_config.json").is_file()
            or (candidate / "processor_config.json").is_file()
        ):
            return candidate, None, True
    return STUDENT_ID, STUDENT_REVISION, False


def parse_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None, "response contains no JSON object"
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        return None, str(error)
    return (value, None) if isinstance(value, dict) else (None, "JSON value is not an object")


def expected_output(record: Any) -> dict[str, Any]:
    if record.is_non_food:
        return {
            "is_food": False,
            "foods": [],
            "uncertainties": [],
            "direct_nutrition_estimate": None,
        }
    foods = [
        {"name": label.name, "estimated_mass_g": label.estimated_mass_g}
        for label in record.food_labels
        if label.estimated_mass_g is not None
    ]
    nutrition = None
    if record.nutrition_labels is not None:
        nutrition = {
            key: value
            for key, value in record.nutrition_labels.__dict__.items()
            if value is not None
        }
    return {
        "is_food": True,
        "foods": foods,
        "measured_total_mass_g": record.measured_total_mass_g,
        "uncertainties": [],
        "direct_nutrition_estimate": nutrition,
    }


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--merged", type=Path)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-pixels", type=int, default=262144)
    parser.add_argument("--contract", choices=("v1", "v2"), default="v1")
    parser.add_argument(
        "--format-tax-mode",
        choices=("direct_json", "analysis_then_json"),
        default="direct_json",
    )
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--constrained-decoding", action="store_true")
    parser.add_argument("--geometry-volumes", type=Path)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    if args.adapter is not None and args.merged is not None:
        raise ValueError("--adapter and --merged are mutually exclusive")
    model_source, model_revision, local_only = resolve_model_source(args.merged)
    if args.adapter is not None and (
        (args.adapter / "preprocessor_config.json").is_file()
        or (args.adapter / "processor_config.json").is_file()
    ):
        processor = AutoProcessor.from_pretrained(args.adapter)
    else:
        processor = AutoProcessor.from_pretrained(
            model_source, revision=model_revision, local_files_only=local_only
        )
    size = processor.image_processor.size
    size["longest_edge"] = args.max_pixels
    size["shortest_edge"] = min(int(size.get("shortest_edge", args.max_pixels)), args.max_pixels)
    quantization = (
        None
        if (args.merged is not None or args.contract == "v2")
        else BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_source,
        revision=model_revision,
        quantization_config=quantization,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=local_only,
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    output = AppendOnlyJsonl(args.output, key_field="example_id")
    adapter = Qwen35ConversationAdapter()
    format_mode = FormatTaxMode(args.format_tax_mode)
    logits_processor = None
    if args.constrained_decoding:
        active_schema = (
            load_schema(args.schema)
            if args.schema is not None
            else (load_schema_v2() if args.contract == "v2" else load_schema())
        )
        try:
            from outlines.processors import JSONLogitsProcessor

            logits_processor = [JSONLogitsProcessor(json.dumps(active_schema), processor.tokenizer)]
        except Exception as err:
            print(
                f"WARNING: constrained decoding unavailable for this outlines/schema combo ({err}); "
                "continuing with greedy decoding and strict post-validation.",
                flush=True,
            )
            logits_processor = None

    geometry_volumes: dict[str, float | None] = {}
    if args.geometry_volumes is not None and args.geometry_volumes.is_file():
        geometry_volumes = json.loads(args.geometry_volumes.read_text(encoding="utf-8"))

    records = read_manifest(args.manifest)
    if args.max_examples is not None:
        records = records[: args.max_examples]
    for index, record in enumerate(records, 1):
        if output.contains(record.example_id):
            continue
        image_ref = record.local_image_path or record.image_path_or_url
        if not Path(image_ref).is_file():
            print(f"WARNING: skipping missing image {image_ref} ({record.example_id})", flush=True)
            continue
        vol = geometry_volumes.get(record.example_id)
        ctx = OptionalContext(plate_volume_cm3=float(vol)) if vol is not None else None
        messages = (
            adapter.v2_messages(image=image_ref, mode=format_mode, context=ctx)
            if args.contract == "v2"
            else adapter.production_messages(image=image_ref)
        )
        try:
            try:
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)
            except TypeError:
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)
        except Exception as img_err:
            print(f"WARNING: skipping unreadable image {image_ref} ({img_err})", flush=True)
            continue
        started = time.perf_counter()
        with torch.inference_mode():
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
                "use_cache": True,
            }
            if logits_processor is not None:
                gen_kwargs["logits_processor"] = logits_processor
            generated = model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - started
        tail = generated[:, inputs["input_ids"].shape[1] :]
        text = processor.batch_decode(tail, skip_special_tokens=True)[0]
        prediction, parse_error = parse_object(text)
        peak_host = None
        if os.name == "posix":
            resource_module: Any = importlib.import_module("resource")
            maximum_rss = resource_module.getrusage(resource_module.RUSAGE_SELF).ru_maxrss
            peak_host = float(maximum_rss) / 1024
        output.append(
            {
                "example_id": record.example_id,
                "variant": args.variant,
                "expected": expected_output(record),
                "raw_text": text,
                "prediction": prediction,
                "parse_error": parse_error,
                "latency_seconds": latency,
                "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
                "peak_host_memory_mb": peak_host,
                "model_or_adapter_size_bytes": (
                    directory_size(args.adapter)
                    if args.adapter is not None
                    else (
                        directory_size(args.merged)
                        if args.merged is not None
                        else None
                    )
                ),
            }
        )
        if index % 10 == 0:
            print(f"GENERATED {index}/{len(records)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

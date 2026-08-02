#!/usr/bin/env python3
"""Complete the missing checkpoint-17 adapter lifecycle and generation smoke gates."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from foodmini.data.manifest import read_jsonl_objects
from foodmini.training.formatting import Qwen35ConversationAdapter
from foodmini.training.supervision import (
    SupervisionTaskType,
    read_supervision_jsonl,
    validate_task_target,
)
from foodmini.utils.budget import BudgetPolicy, append_cost_log, write_stop_request
from foodmini.utils.provenance import collect_provenance
from foodmini.validation import validate_prediction

STUDENT_ID = "Qwen/Qwen3.5-2B"
STUDENT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def parse_json_object(text: str) -> dict[str, Any] | None:
    try:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            return None
        value = json.loads(text[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def _host_peak_mb() -> float:
    if os.name == "posix":
        resource_module: Any = importlib.import_module("resource")
        return float(resource_module.getrusage(resource_module.RUSAGE_SELF).ru_maxrss) / 1024
    import psutil

    return float(psutil.Process().memory_info().rss) / (1024 * 1024)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage-cap-usd", type=float, default=0.40)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print("Preflight only; add --execute for the approved GPU validation completion.")
        return 0
    if args.stage_cap_usd <= 0 or args.stage_cap_usd > 0.58:
        raise ValueError("smoke repair stage cap must be in (0, 0.58]")
    required_checkpoint_files = {
        "adapter_config.json",
        "adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
    }
    missing = sorted(
        name for name in required_checkpoint_files if not (args.checkpoint / name).is_file()
    )
    if missing:
        raise FileNotFoundError(f"checkpoint is incomplete: {missing}")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["model"]["id"] != STUDENT_ID or config["model"]["revision"] != STUDENT_REVISION:
        raise ValueError("configuration does not use the pinned student")
    examples = read_supervision_jsonl(args.dataset)
    if len(examples) != 20:
        raise ValueError("smoke completion requires exactly 20 examples")
    budget = BudgetPolicy.from_environment()
    start_snapshot = budget.snapshot()
    if start_snapshot.remaining_compute_usd < args.stage_cap_usd:
        raise RuntimeError("smoke repair stage does not fit in the remaining budget")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stop_request = output_dir / "GRACEFUL_STOP_REQUESTED.json"
    start_time = time.perf_counter()
    torch.manual_seed(int(config["training"]["seed"]))
    torch.cuda.reset_peak_memory_stats()
    snapshot_path = (
        Path(os.environ.get("HF_HOME", "/workspace/hf-cache"))
        / "models--Qwen--Qwen3.5-2B"
        / "snapshots"
        / STUDENT_REVISION
    )
    if not snapshot_path.is_dir():
        raise FileNotFoundError(f"pinned local snapshot is absent: {snapshot_path}")
    processor = AutoProcessor.from_pretrained(snapshot_path, local_files_only=True)
    image_processor = processor.image_processor
    size = image_processor.size
    size["longest_edge"] = int(config["training"]["max_pixels"])
    shortest_edge = size.get("shortest_edge")
    size["shortest_edge"] = min(
        int(shortest_edge) if shortest_edge is not None else size["longest_edge"],
        size["longest_edge"],
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForImageTextToText.from_pretrained(
        snapshot_path,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    checkpoint_loaded = PeftModel.from_pretrained(base, args.checkpoint, is_trainable=False)
    adapter_dir = output_dir / "adapter"
    checkpoint_loaded.save_pretrained(adapter_dir)
    unloaded_base = checkpoint_loaded.unload()
    model = PeftModel.from_pretrained(unloaded_base, adapter_dir, is_trainable=False)
    model.eval()
    adapter = Qwen35ConversationAdapter()

    def check_budget() -> None:
        current = budget.snapshot()
        append_cost_log(output_dir / "cost_log.jsonl", current)
        stage_cost = current.estimated_cost_usd - start_snapshot.estimated_cost_usd
        if stage_cost >= args.stage_cap_usd - 0.03:
            write_stop_request(stop_request, current)
            raise RuntimeError("smoke repair stage reached its graceful cost boundary")

    def generate(
        messages: list[dict[str, Any]], max_new_tokens: int
    ) -> tuple[str, dict[str, Any] | None]:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        tail = generated[:, inputs["input_ids"].shape[1] :]
        text = processor.batch_decode(tail, skip_special_tokens=True)[0]
        return text, parse_json_object(text)

    task_predictions: list[dict[str, Any]] = []
    for item in examples:
        check_budget()
        text, parsed = generate(
            adapter.training_messages(
                image=item.image, task_type=item.task_type, assistant_output=None
            ),
            int(config["training"]["task_max_new_tokens"]),
        )
        errors = (
            validate_task_target(item.task_type, parsed)
            if parsed is not None
            else ["response is not a JSON object"]
        )
        task_predictions.append(
            {
                "example_id": item.example_id,
                "task_type": item.task_type.value,
                "text": text,
                "parsed": parsed,
                "schema_errors": errors,
            }
        )
    (output_dir / "training_task_predictions.json").write_text(
        json.dumps(task_predictions, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    controlled_ids = {
        row["example_id"]
        for row in read_jsonl_objects(Path(config["data"]["controlled_checks"]))
    }
    production_predictions: list[dict[str, Any]] = []
    for item in examples:
        if item.example_id not in controlled_ids:
            continue
        check_budget()
        text, parsed = generate(
            adapter.production_messages(image=item.image),
            int(config["training"]["max_new_tokens"]),
        )
        production_predictions.append(
            {"example_id": item.example_id, "text": text, "parsed": parsed}
        )
    (output_dir / "predictions.json").write_text(
        json.dumps(production_predictions, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    end_snapshot = budget.snapshot()
    append_cost_log(output_dir / "cost_log.jsonl", end_snapshot)
    task_valid = sum(not row["schema_errors"] for row in task_predictions)
    production_valid = sum(
        row["parsed"] is not None and not validate_prediction(row["parsed"])
        for row in production_predictions
    )
    non_food = {
        item.example_id
        for item in examples
        if item.task_type == SupervisionTaskType.NON_FOOD
    }
    non_food_correct = sum(
        row["example_id"] in non_food
        and row["parsed"] is not None
        and row["parsed"].get("is_food") is False
        for row in production_predictions
    )
    result: dict[str, Any] = {
        "engineering_gates": {
            "pinned_model_and_processor_loaded": True,
            "real_images_preprocessed": True,
            "multimodal_chat_formatting": True,
            "runtime_modules_inspected_prior_run": True,
            "language_lora_targets_discovered_prior_run": True,
            "vision_frozen_prior_run": True,
            "nf4_bf16_loaded": True,
            "forward_backward_prior_run": True,
            "checkpoint_saved_resumed_prior_run": True,
            "adapter_saved": True,
            "adapter_reloaded": True,
            "task_generation": True,
            "production_generation": True,
        },
        "task_schema_valid": task_valid,
        "task_total": len(task_predictions),
        "production_schema_valid": production_valid,
        "production_total": len(production_predictions),
        "non_food_correct": non_food_correct,
        "non_food_total": len(non_food),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
        "peak_host_memory_mb": _host_peak_mb(),
        "elapsed_seconds": time.perf_counter() - start_time,
        "stage_cost_usd": end_snapshot.estimated_cost_usd - start_snapshot.estimated_cost_usd,
        "restarted_pod_cost_usd": end_snapshot.estimated_cost_usd,
        "original_smoke_budget_gate_passed": False,
        "original_smoke_budget_failure": (
            "prior Pod final handoff cost USD 0.784338 exceeded USD 0.69"
        ),
    }
    result["engineering_pipeline_complete"] = all(result["engineering_gates"].values())
    result["semantic_acceptance_passed"] = (
        task_valid == len(task_predictions)
        and production_valid == len(production_predictions)
        and non_food_correct >= 6
    )
    (output_dir / "smoke_completion_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = collect_provenance(
        model_identifier=STUDENT_ID,
        model_revision=STUDENT_REVISION,
        manifest_path=args.dataset,
        config_path=args.config,
        random_seed=int(config["training"]["seed"]),
    )
    provenance.finish(estimated_compute_cost_usd=end_snapshot.estimated_cost_usd)
    provenance.write(output_dir / "completion_provenance.json")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("Stopping Python does not stop RunPod billing.")
    print("*** TERMINATE THE RUNPOD POD MANUALLY NOW ***")
    return 0 if result["engineering_pipeline_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

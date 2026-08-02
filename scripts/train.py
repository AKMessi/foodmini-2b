#!/usr/bin/env python3
"""Guarded QLoRA smoke entrypoint; imports GPU libraries only after explicit execution."""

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
from foodmini.training.collation import make_multimodal_collator
from foodmini.training.formatting import Qwen35ConversationAdapter, assistant_start_index
from foodmini.training.lifecycle import SmokeLifecycle
from foodmini.training.module_discovery import discover_lora_targets
from foodmini.training.supervision import (
    SupervisionTaskType,
    TrainingSupervisionRecord,
    read_supervision_jsonl,
    validate_task_target,
)
from foodmini.utils.budget import (
    BudgetConfigurationError,
    BudgetPolicy,
    append_cost_log,
    write_stop_request,
)
from foodmini.utils.provenance import collect_provenance
from foodmini.validation import validate_prediction

STUDENT_ID = "Qwen/Qwen3.5-2B"
STUDENT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def _parse_json(text: str) -> dict[str, Any] | None:
    try:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            return None
        value = json.loads(text[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def _task_counts(examples: list[TrainingSupervisionRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in examples:
        counts[item.task_type.value] = counts.get(item.task_type.value, 0) + 1
    return dict(sorted(counts.items()))


def _validate_config(
    config: dict[str, Any], examples: list[TrainingSupervisionRecord]
) -> dict[str, int]:
    if config["model"]["id"] != STUDENT_ID or config["model"]["revision"] != STUDENT_REVISION:
        raise ValueError("smoke config must use the pinned Qwen3.5-2B identity and revision")
    if len(examples) != 20 or int(config["data"]["train_examples"]) != 20:
        raise ValueError("mandatory smoke dataset must contain exactly 20 examples")
    food = sum(item.task_type != SupervisionTaskType.NON_FOOD for item in examples)
    if food != 12 or len(examples) - food != 8:
        raise ValueError("mandatory smoke mixture must contain exactly 12 food and 8 non-food")
    if int(config["training"]["max_steps_cap"]) > 60:
        raise ValueError("smoke max_steps_cap cannot exceed 60")
    counts = _task_counts(examples)
    expected = {
        str(key): int(value)
        for key, value in config["data"]["supervision_task_counts"].items()
    }
    if counts != expected:
        raise ValueError(f"smoke task counts are {counts}, expected {expected}")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--execute-smoke",
        action="store_true",
        help="explicit operator authorization to load the model and run the paid smoke test",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    examples = read_supervision_jsonl(args.dataset)
    task_counts = _validate_config(config, examples)
    print("SUPERVISION TASK COUNTS: " + json.dumps(task_counts, sort_keys=True))
    if not args.execute_smoke:
        print(
            "Preflight passed. No weights loaded and no training run. "
            "Add --execute-smoke only on the approved Pod."
        )
        return 0

    try:
        budget = BudgetPolicy.from_environment()
    except BudgetConfigurationError as error:
        print(f"BUDGET CONFIGURATION ERROR: {error}")
        return 2
    projected = budget.projected_stage_cost(float(config["budget"]["hard_runtime_hours"]))
    print(f"PROJECTED SMOKE COST: USD {projected:.4f}")
    if projected > min(0.69, budget.snapshot().remaining_compute_usd):
        print("Refusing execution: projected stage cost exceeds the smoke or remaining budget cap.")
        return 2

    # Heavy imports are below the authorization and budget gates by design.
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
        from transformers.trainer_utils import get_last_checkpoint
    except ImportError as error:
        print(f"UNSUPPORTED TRAINING LIBRARY COMBINATION: {error}")
        print("Smoke test failed before model loading; no success result was written.")
        return 2

    stop_request_path = args.output_dir / "GRACEFUL_STOP_REQUESTED.json"

    class BudgetStopCallback(TrainerCallback):
        """Log every optimizer step and ask Trainer to save/stop near the ceiling."""

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            snapshot = budget.snapshot()
            append_cost_log(args.output_dir + "/cost_log.jsonl", snapshot)
            stage_cap = min(budget.max_compute_usd, float(config["budget"]["hard_cost_cap_usd"]))
            if snapshot.estimated_cost_usd >= stage_cap - 0.03:
                write_stop_request(stop_request_path, snapshot)
                control.should_save = True
                control.should_training_stop = True
            return control

    started = time.perf_counter()
    lifecycle = SmokeLifecycle()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "task_counts.json").write_text(
        json.dumps(task_counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = collect_provenance(
        model_identifier=STUDENT_ID,
        model_revision=STUDENT_REVISION,
        manifest_path=args.dataset,
        config_path=args.config,
        random_seed=int(config["training"]["seed"]),
    )
    torch.manual_seed(int(config["training"]["seed"]))
    processor = AutoProcessor.from_pretrained(STUDENT_ID, revision=STUDENT_REVISION)
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = int(config["training"]["max_pixels"])
    elif image_processor is not None and isinstance(getattr(image_processor, "size", None), dict):
        size = dict(image_processor.size)
        size["longest_edge"] = int(config["training"]["max_pixels"])
        shortest_edge = size.get("shortest_edge")
        size["shortest_edge"] = min(
            int(shortest_edge) if shortest_edge is not None else size["longest_edge"],
            size["longest_edge"],
        )
        image_processor.size = size
    else:
        raise RuntimeError("real processor does not expose a supported pixel-count bound")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        STUDENT_ID,
        revision=STUDENT_REVISION,
        quantization_config=quantization,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    lifecycle.mark("model_loaded")
    module_inventory = [
        {"name": name, "type": module.__class__.__name__}
        for name, module in model.named_modules()
    ]
    (args.output_dir / "model_modules.json").write_text(
        json.dumps(module_inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lifecycle.mark("module_inspected")
    for name, parameter in model.named_parameters():
        if any(marker in name.lower() for marker in ("vision", "visual", "image", "vit")):
            parameter.requires_grad = False
    model.gradient_checkpointing_enable()
    discovery = discover_lora_targets(model)
    (args.output_dir / "lora_targets.json").write_text(
        json.dumps(discovery.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lifecycle.mark("lora_targets_discovered")
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=list(discovery.selected_targets),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    adapter = Qwen35ConversationAdapter()
    prepared: list[dict[str, Any]] = []
    for item in examples:
        messages = adapter.training_messages(
            image=item.image,
            task_type=item.task_type,
            assistant_output=item.grounded_target,
        )
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        if encoded["input_ids"].shape[-1] > int(config["training"]["max_length"]):
            raise RuntimeError(
                "encoded example exceeds max_length; image tokens were not truncated"
            )
        prompt_messages = adapter.training_messages(
            image=item.image,
            task_type=item.task_type,
            assistant_output=None,
        )
        prompt_encoded = processor.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        if prompt_encoded["input_ids"].shape[-1] > int(config["training"]["max_length"]):
            raise RuntimeError("prompt exceeds max_length; image tokens were not truncated")
        response_start = assistant_start_index(
            encoded["input_ids"][0].tolist(), prompt_encoded["input_ids"][0].tolist()
        )
        encoded = {key: value.squeeze(0) for key, value in encoded.items()}
        encoded["labels"] = encoded["input_ids"].clone()
        encoded["labels"][:response_start] = -100
        prepared.append(encoded)
    lifecycle.mark("images_loaded")
    multimodal_collator = make_multimodal_collator(processor, torch)

    first = {key: value.unsqueeze(0).to(model.device) for key, value in prepared[0].items()}
    output = model(**first)
    lifecycle.mark("forward")
    output.loss.backward()
    lifecycle.mark("backward")
    model.zero_grad(set_to_none=True)

    common: dict[str, Any] = dict(
        output_dir=str(args.output_dir / "checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=int(config["training"]["gradient_accumulation_steps"]),
        learning_rate=float(config["training"]["learning_rate"]),
        bf16=True,
        gradient_checkpointing=True,
        save_strategy="steps",
        save_steps=1,
        logging_steps=1,
        report_to=[],
        seed=int(config["training"]["seed"]),
    )
    debug_config = config["training"]["overfit_debug"]
    debug_food = [
        encoded
        for source, encoded in zip(examples, prepared, strict=True)
        if source.task_type != SupervisionTaskType.NON_FOOD
    ][: int(debug_config["required_food_examples"])]
    debug_nonfood = [
        encoded
        for source, encoded in zip(examples, prepared, strict=True)
        if source.task_type == SupervisionTaskType.NON_FOOD
    ][: int(debug_config["required_non_food_examples"])]
    debug_dataset = debug_food + debug_nonfood
    if bool(debug_config["enabled"]) and len(debug_dataset) != int(debug_config["examples"]):
        raise RuntimeError(
            "could not construct the required deterministic 2-food/2-non-food debug set"
        )
    stage_one_dataset = debug_dataset if bool(debug_config["enabled"]) else prepared
    stage_one_steps = int(debug_config["max_steps"]) if bool(debug_config["enabled"]) else 1
    stage_one = Trainer(
        model=model,
        args=TrainingArguments(max_steps=stage_one_steps, **common),
        train_dataset=stage_one_dataset,
        data_collator=multimodal_collator,
        callbacks=[BudgetStopCallback()],
    )
    stage_one.train()
    lifecycle.mark("checkpoint_saved")
    lifecycle.mark("bounded_stop")
    if stop_request_path.exists():
        model.save_pretrained(args.output_dir / "emergency_adapter")
        provenance.finish(estimated_compute_cost_usd=budget.snapshot().estimated_cost_usd)
        provenance.write(args.output_dir / "provenance.json")
        print("Graceful budget stop completed after checkpoint and emergency adapter save.")
        print("Stopping Python does not stop RunPod billing.")
        print("*** TERMINATE THE RUNPOD POD MANUALLY NOW ***")
        return 3
    checkpoint = get_last_checkpoint(common["output_dir"])
    if checkpoint is None:
        raise RuntimeError("Trainer did not produce the required resumable checkpoint")
    resumed_common = {**common, "save_steps": int(config["training"]["save_steps"])}
    resumed = Trainer(
        model=model,
        args=TrainingArguments(
            max_steps=int(config["training"]["max_steps_cap"]), **resumed_common
        ),
        train_dataset=prepared,
        data_collator=multimodal_collator,
        callbacks=[BudgetStopCallback()],
    )
    resumed.train(resume_from_checkpoint=checkpoint)
    lifecycle.mark("checkpoint_resumed")
    if stop_request_path.exists():
        model.save_pretrained(args.output_dir / "emergency_adapter")
        provenance.finish(estimated_compute_cost_usd=budget.snapshot().estimated_cost_usd)
        provenance.write(args.output_dir / "provenance.json")
        print("Graceful budget stop completed after checkpoint and emergency adapter save.")
        print("Stopping Python does not stop RunPod billing.")
        print("*** TERMINATE THE RUNPOD POD MANUALLY NOW ***")
        return 3
    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    lifecycle.mark("adapter_saved")
    base_model = model.unload()
    reloaded = PeftModel.from_pretrained(base_model, adapter_dir)
    lifecycle.mark("adapter_reloaded")

    training_task_valid = 0
    training_task_predictions = []
    for item in examples:
        messages = adapter.training_messages(
            image=item.image,
            task_type=item.task_type,
            assistant_output=None,
        )
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(reloaded.device)
        with torch.no_grad():
            generated = reloaded.generate(
                **inputs,
                max_new_tokens=int(config["training"]["task_max_new_tokens"]),
                do_sample=False,
            )
        tail = generated[:, inputs["input_ids"].shape[1] :]
        text = processor.batch_decode(tail, skip_special_tokens=True)[0]
        parsed = _parse_json(text)
        errors = (
            validate_task_target(item.task_type, parsed)
            if isinstance(parsed, dict)
            else ["response is not a JSON object"]
        )
        training_task_valid += int(not errors)
        training_task_predictions.append(
            {
                "example_id": item.example_id,
                "task_type": item.task_type.value,
                "text": text,
                "parsed": parsed,
                "schema_errors": errors,
            }
        )
    lifecycle.mark("training_task_generation")
    lifecycle.training_task_schema_valid_rate = training_task_valid / len(examples)
    (args.output_dir / "training_task_predictions.json").write_text(
        json.dumps(training_task_predictions, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    controlled_ids = {
        item["example_id"] for item in read_jsonl_objects(Path(config["data"]["controlled_checks"]))
    }
    controlled_examples = [item for item in examples if item.example_id in controlled_ids]
    if len(controlled_examples) != len(controlled_ids):
        raise RuntimeError("controlled production examples are missing from the training dataset")
    schema_valid = 0
    nonfood_correct = 0
    predictions = []
    for item in controlled_examples:
        messages = adapter.production_messages(image=item.image)
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(reloaded.device)
        if inputs["input_ids"].shape[-1] > int(config["training"]["max_length"]):
            raise RuntimeError("generation prompt exceeds max_length; generation was not started")
        with torch.no_grad():
            generated = reloaded.generate(
                **inputs,
                max_new_tokens=int(config["training"]["max_new_tokens"]),
                do_sample=False,
            )
        tail = generated[:, inputs["input_ids"].shape[1] :]
        text = processor.batch_decode(tail, skip_special_tokens=True)[0]
        parsed = _parse_json(text)
        valid = parsed is not None and not validate_prediction(parsed)
        schema_valid += int(valid)
        if item.task_type == SupervisionTaskType.NON_FOOD:
            nonfood_correct += int(bool(parsed and parsed.get("is_food") is False))
        predictions.append({"example_id": item.example_id, "text": text, "parsed": parsed})
    lifecycle.mark("structured_generation")
    lifecycle.schema_valid_generation_rate = schema_valid / len(controlled_examples)
    lifecycle.non_food_total = 8
    lifecycle.non_food_correct = nonfood_correct
    lifecycle.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    if os.name == "posix":
        resource_module: Any = importlib.import_module("resource")
        maximum_rss = resource_module.getrusage(resource_module.RUSAGE_SELF).ru_maxrss
        lifecycle.peak_host_memory_mb = maximum_rss / 1024
    else:
        import psutil

        lifecycle.peak_host_memory_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    lifecycle.elapsed_seconds = time.perf_counter() - started
    lifecycle.estimated_cost_usd = budget.snapshot().estimated_cost_usd
    (args.output_dir / "predictions.json").write_text(
        json.dumps(predictions, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "smoke_result.json").write_text(
        json.dumps(
            {"passed": lifecycle.passed, "failures": lifecycle.failures(), **lifecycle.__dict__},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    provenance.finish(estimated_compute_cost_usd=lifecycle.estimated_cost_usd)
    provenance.write(args.output_dir / "provenance.json")
    print("Stopping Python does not stop RunPod billing.")
    print("*** TERMINATE THE RUNPOD POD MANUALLY NOW ***")
    return 0 if lifecycle.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

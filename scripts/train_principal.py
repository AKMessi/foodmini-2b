#!/usr/bin/env python3
"""Run the single budget-guarded principal FoodMini QLoRA experiment."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from foodmini.training.collation import make_multimodal_collator
from foodmini.training.formatting import Qwen35ConversationAdapter, assistant_start_index
from foodmini.training.module_discovery import discover_lora_targets
from foodmini.training.supervision import read_supervision_jsonl
from foodmini.utils.budget import BudgetPolicy, append_cost_log, write_stop_request
from foodmini.utils.provenance import collect_provenance

STUDENT_ID = "Qwen/Qwen3.5-2B"
STUDENT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def local_snapshot() -> Path:
    root = Path(os.environ.get("HF_HOME", "/workspace/hf-cache"))
    candidates = (
        root / "hub" / "models--Qwen--Qwen3.5-2B" / "snapshots" / STUDENT_REVISION,
        root / "models--Qwen--Qwen3.5-2B" / "snapshots" / STUDENT_REVISION,
    )
    for candidate in candidates:
        if (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError("the pinned Qwen3.5-2B snapshot is absent from the local cache")


def host_peak_mb() -> float:
    if os.name == "posix":
        resource_module: Any = importlib.import_module("resource")
        return float(resource_module.getrusage(resource_module.RUSAGE_SELF).ru_maxrss) / 1024
    import psutil

    return float(psutil.Process().memory_info().rss) / (1024 * 1024)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_examples = read_supervision_jsonl(args.train_dataset)
    validation_examples = read_supervision_jsonl(args.validation_dataset)
    if config["model"]["id"] != STUDENT_ID or config["model"]["revision"] != STUDENT_REVISION:
        raise ValueError("principal configuration does not use the pinned student")
    if len(train_examples) != int(config["data"]["max_train_examples"]):
        raise ValueError("principal training count differs from its frozen configuration")
    print(
        json.dumps(
            {
                "train_examples": len(train_examples),
                "validation_examples": len(validation_examples),
                "max_steps": config["training"]["max_steps"],
            },
            sort_keys=True,
        )
    )
    if not args.execute:
        print("Preflight passed; add --execute to begin the authorized principal run.")
        return 0

    budget = BudgetPolicy.from_environment()
    start_snapshot = budget.snapshot()
    minimum_remaining = float(config["budget"]["minimum_start_remaining_usd"])
    if start_snapshot.remaining_compute_usd < minimum_remaining:
        raise RuntimeError("insufficient protected budget remains for the principal experiment")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    external_stop = Path("artifacts/restarted_pod/GRACEFUL_STOP_REQUESTED.json")
    local_stop = output_dir / "GRACEFUL_STOP_REQUESTED.json"
    reserve = float(config["budget"]["finalization_reserve_usd"])

    class BudgetStopCallback(TrainerCallback):
        def on_step_end(self, trainer_args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            snapshot = budget.snapshot()
            append_cost_log(output_dir / "cost_log.jsonl", snapshot)
            if external_stop.exists() or snapshot.remaining_compute_usd <= reserve:
                if not local_stop.exists():
                    write_stop_request(local_stop, snapshot)
                control.should_save = True
                control.should_training_stop = True
            return control

    started = time.perf_counter()
    seed = int(config["training"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    snapshot_path = local_snapshot()
    processor = AutoProcessor.from_pretrained(snapshot_path, local_files_only=True)
    image_processor = processor.image_processor
    size = image_processor.size
    size["longest_edge"] = int(config["training"]["max_pixels"])
    size["shortest_edge"] = min(
        int(size.get("shortest_edge", size["longest_edge"])), size["longest_edge"]
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        snapshot_path,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    for name, parameter in model.named_parameters():
        if any(marker in name.lower() for marker in ("vision", "visual", "image", "vit")):
            parameter.requires_grad = False
    model.gradient_checkpointing_enable()
    discovery = discover_lora_targets(model)
    (output_dir / "lora_targets.json").write_text(
        json.dumps(discovery.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lora = config["model"]["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora["rank"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=list(discovery.selected_targets),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    (output_dir / "trainable_parameters.json").write_text(
        json.dumps(
            {"trainable": trainable, "loaded_total": total, "fraction": trainable / total},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    adapter = Qwen35ConversationAdapter()

    def prepare(item: Any) -> dict[str, Any]:
        messages = adapter.training_messages(
            image=item.image, task_type=item.task_type, assistant_output=item.grounded_target
        )
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        prompt = processor.apply_chat_template(
            adapter.training_messages(
                image=item.image, task_type=item.task_type, assistant_output=None
            ),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        limit = int(config["training"]["max_length"])
        if encoded["input_ids"].shape[-1] > limit or prompt["input_ids"].shape[-1] > limit:
            raise RuntimeError(f"{item.example_id}: encoded record exceeds max_length")
        start = assistant_start_index(
            encoded["input_ids"][0].tolist(), prompt["input_ids"][0].tolist()
        )
        output = {key: value.squeeze(0) for key, value in encoded.items()}
        output["labels"] = output["input_ids"].clone()
        output["labels"][:start] = -100
        return output

    prepared_train = []
    preprocessing_started = time.perf_counter()
    for index, item in enumerate(train_examples, 1):
        prepared_train.append(prepare(item))
        if index % 100 == 0:
            print(f"PREPARED TRAIN {index}/{len(train_examples)}", flush=True)
    selected_validation = validation_examples[: int(config["training"]["validation_examples"])]
    prepared_validation = [prepare(item) for item in selected_validation]
    (output_dir / "preprocessing.json").write_text(
        json.dumps(
            {
                "train_examples": len(prepared_train),
                "validation_examples": len(prepared_validation),
                "elapsed_seconds": time.perf_counter() - preprocessing_started,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    training = config["training"]
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            max_steps=int(training["max_steps"]),
            per_device_train_batch_size=int(training["micro_batch_size"]),
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
            learning_rate=float(training["learning_rate"]),
            warmup_ratio=float(training["warmup_ratio"]),
            weight_decay=float(training["weight_decay"]),
            max_grad_norm=float(training["max_grad_norm"]),
            bf16=True,
            gradient_checkpointing=True,
            eval_strategy="steps",
            eval_steps=int(training["evaluation_steps"]),
            save_strategy="steps",
            save_steps=int(training["save_steps"]),
            save_total_limit=3,
            logging_steps=int(training["logging_steps"]),
            report_to=[],
            seed=seed,
            data_seed=seed,
            remove_unused_columns=False,
        ),
        train_dataset=prepared_train,
        eval_dataset=prepared_validation,
        data_collator=make_multimodal_collator(processor, torch),
        callbacks=[BudgetStopCallback()],
    )
    train_result = trainer.train()
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(output_dir / "processor")
    end_snapshot = budget.snapshot()
    append_cost_log(output_dir / "cost_log.jsonl", end_snapshot)
    result = {
        "completed_requested_steps": trainer.state.global_step >= int(training["max_steps"]),
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "trainable_parameters": trainable,
        "selected_targets": list(discovery.selected_targets),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
        "peak_host_memory_mb": host_peak_mb(),
        "elapsed_seconds": time.perf_counter() - started,
        "start_cost_usd": start_snapshot.estimated_cost_usd,
        "end_cost_usd": end_snapshot.estimated_cost_usd,
        "stage_cost_usd": end_snapshot.estimated_cost_usd - start_snapshot.estimated_cost_usd,
        "budget_stop_requested": local_stop.exists() or external_stop.exists(),
    }
    (output_dir / "training_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = collect_provenance(
        model_identifier=STUDENT_ID,
        model_revision=STUDENT_REVISION,
        manifest_path=args.train_dataset,
        config_path=args.config,
        random_seed=seed,
    )
    provenance.finish(estimated_compute_cost_usd=end_snapshot.estimated_cost_usd)
    provenance.write(output_dir / "provenance.json")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

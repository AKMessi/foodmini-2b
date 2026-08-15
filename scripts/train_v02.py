#!/usr/bin/env python3
"""CPU-preflighted v0.2 continuation trainer; GPU execution requires explicit gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from foodmini.evaluation.benchmark import audit_cross_split_leakage, load_jsonl
from foodmini.training.formatting import assistant_start_index
from foodmini.training.v02_config import ADAPTER_SHA256, load_v02_config
from foodmini.training.v02_records import (
    V02TaskType,
    assistant_loss_mask,
    effective_loss_weights,
    read_v02_training_records,
    serialize_target,
    weighted_task_order,
)
from foodmini.v02_model_selection import CandidateMetrics, rank_candidates

TASK_PROMPTS = {
    V02TaskType.RECOGNITION_ONLY: (
        "Return only visible food component names as compact JSON. Never add grams."
    ),
    V02TaskType.RECOGNITION_AND_MASS: (
        "Return only food/non-food, visible components, and measured-style approximate grams in "
        "the compact deployed schema."
    ),
    V02TaskType.NON_FOOD: (
        "Return exactly compact JSON with is_food false and an empty foods array."
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_weighted_records(config: dict[str, Any]) -> list[Any]:
    records = read_v02_training_records(Path(config["data"]["train_records"]))
    data_config = yaml.safe_load(
        Path(config["data"]["sampling_config"]).read_text(encoding="utf-8")
    )
    sampling = data_config["sampling"]
    records = weighted_task_order(
        records,
        {
            V02TaskType.RECOGNITION_AND_MASS: float(sampling["measured_mass_weight"]),
            V02TaskType.RECOGNITION_ONLY: float(sampling["recognition_weight"]),
            V02TaskType.NON_FOOD: float(sampling["non_food_weight"]),
        },
        int(config["training"]["seed"]),
    )
    return records


def load_loss_weights(
    config: dict[str, Any], records: list[Any]
) -> tuple[dict[str, float], dict[str, Any]]:
    data_config = yaml.safe_load(
        Path(config["data"]["sampling_config"]).read_text(encoding="utf-8")
    )
    sampling = data_config["sampling"]
    task_weights = {
        V02TaskType.RECOGNITION_AND_MASS: float(sampling["measured_mass_weight"]),
        V02TaskType.RECOGNITION_ONLY: float(sampling["recognition_weight"]),
        V02TaskType.NON_FOOD: float(sampling["non_food_weight"]),
    }
    weights = effective_loss_weights(
        records,
        task_weights,
        dish_balanced=bool(sampling.get("dish_balanced", False)),
    )
    return weights, sampling


def cpu_dry_run(config: dict[str, Any]) -> dict[str, Any]:
    records = load_weighted_records(config)
    if not records:
        raise ValueError("training record manifest is empty")
    sample = records[: min(12, len(records))]
    serialized = [serialize_target(item) for item in sample]
    masks = [assistant_loss_mask(len(text) + 5, 5) for text in serialized]
    loss_weights, sampling = load_loss_weights(config, records)
    baseline = CandidateMetrics("baseline", 0.60, 0.65, 0.72, 0.99, 0.99, 40, 60, 1.0, 0.5)
    candidate = CandidateMetrics(
        "fixture-checkpoint", 0.61, 0.66, 0.72, 0.99, 0.99, 39, 58, 1.0, 0.6
    )
    ranked = rank_candidates([candidate], baseline)
    return {
        "training_records": len(records),
        "sampled_records": len(sample),
        "task_counts": {
            task.value: sum(item.task_type == task for item in records) for task in V02TaskType
        },
        "serialized_targets": len(serialized),
        "loss_masks_valid": all(mask.count(1) > 0 and mask[:5] == [-100] * 5 for mask in masks),
        "checkpoint_ranking_winner": ranked[0].checkpoint,
        "dish_balanced": bool(sampling.get("dish_balanced", False)),
        "loss_weight_total_by_task": {
            task.value: sum(
                loss_weights[item.example_id] for item in records if item.task_type == task
            )
            for task in V02TaskType
        },
    }


def execute(config: dict[str, Any], adapter_dir: Path, output_dir: Path) -> None:
    if os.environ.get("I_UNDERSTAND_THIS_IS_PAID") != "1":
        raise RuntimeError("paid execution acknowledgement is absent")
    if (
        config["model"]["adaptation"] != "language_lora_continuation"
        and os.environ.get("ALLOW_MULTIMODAL_REPAIR") != "1"
    ):
        raise RuntimeError("optional multimodal repair gate is absent")
    if sha256(adapter_dir / "adapter_model.safetensors") != ADAPTER_SHA256:
        raise RuntimeError("starting adapter SHA-256 mismatch")

    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required only for --execute")
    records = load_weighted_records(config)
    loss_weights, _ = load_loss_weights(config, records)
    processor = AutoProcessor.from_pretrained(
        config["model"]["id"], revision=config["model"]["revision"]
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForImageTextToText.from_pretrained(
        config["model"]["id"],
        revision=config["model"]["revision"],
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
    markers = tuple(config["model"].get("projector_parameter_markers", ()))
    if markers:
        for name, parameter in model.named_parameters():
            if any(marker in name for marker in markers):
                parameter.requires_grad = True
    model.gradient_checkpointing_enable()

    def prepare(record: Any, sample_weight: float) -> dict[str, Any]:
        system = TASK_PROMPTS[record.task_type]
        prompt_messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": record.image},
                    {"type": "text", "text": "Analyze this image for the declared task only."},
                ],
            },
        ]
        full_messages = prompt_messages + [
            {"role": "assistant", "content": [{"type": "text", "text": serialize_target(record)}]}
        ]
        prompt = processor.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        full = processor.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        start = assistant_start_index(
            full["input_ids"][0].tolist(), prompt["input_ids"][0].tolist()
        )
        output = {key: value.squeeze(0) for key, value in full.items()}
        output["labels"] = output["input_ids"].clone()
        output["labels"][:start] = -100
        output["sample_weight"] = torch.tensor(sample_weight, dtype=torch.float32)
        return output

    prepared = [prepare(record, loss_weights[record.example_id]) for record in records]
    training = config["training"]

    class LossWeightedTrainer(Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            del num_items_in_batch
            sample_weight = inputs.pop("sample_weight")
            outputs = model(**inputs)
            loss = outputs["loss"] * sample_weight.float().mean()
            return (loss, outputs) if return_outputs else loss

    trainer = LossWeightedTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            num_train_epochs=float(training["epochs"]),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=float(training["learning_rate"]),
            warmup_ratio=float(training["warmup_ratio"]),
            weight_decay=float(training["weight_decay"]),
            bf16=True,
            gradient_checkpointing=True,
            save_strategy="steps",
            save_steps=int(training["save_steps"]),
            save_total_limit=int(training["save_total_limit"]),
            logging_steps=int(training["logging_steps"]),
            report_to=[],
            seed=int(training["seed"]),
            remove_unused_columns=False,
        ),
        train_dataset=prepared,
    )
    trainer.train()
    model.save_pretrained(output_dir / "adapter")
    processor.save_pretrained(output_dir / "processor")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v02_language_lora"))
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.cpu_dry_run == args.execute:
        raise ValueError("choose exactly one of --cpu-dry-run or --execute")
    config = load_v02_config(args.config)
    train_records = load_jsonl(Path(config["data"]["train_records"]))
    validation = load_jsonl(Path(config["data"]["validation_benchmark"]))
    leakage = audit_cross_split_leakage({"train": train_records, "validation": validation})
    if leakage:
        raise RuntimeError("leakage audit failed: " + "; ".join(leakage))
    if args.cpu_dry_run:
        print(json.dumps(cpu_dry_run(config), indent=2, sort_keys=True))
        return 0
    if args.adapter_dir is None:
        raise ValueError("--adapter-dir is required for --execute")
    execute(config, args.adapter_dir, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

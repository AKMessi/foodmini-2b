#!/usr/bin/env python3
"""Contract v2 multimodal SFT trainer with vision-projector LoRA, numeric token weighting, and smoke gate."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml

from foodmini.training.collation import make_multimodal_collator
from foodmini.training.formatting import (
    FormatTaxMode,
    OptionalContext,
    Qwen35ConversationAdapter,
    assistant_start_index,
)
from foodmini.training.module_discovery import discover_lora_targets
from foodmini.validation import validate_prediction_v2

NUMERIC_OR_BUCKET_RE = re.compile(r"^\s*(?:\d+|\d+-\d+g|gt_500g)\s*$")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke-20", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=str)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_rows = read_jsonl(args.train_jsonl)
    val_rows = read_jsonl(args.val_jsonl)
    if args.smoke_20:
        train_rows = train_rows[:20]
        val_rows = val_rows[:8]

    # CPU-side round-trip validation of 100% of training targets before touching GPU
    for row in train_rows:
        errs = validate_prediction_v2(row["canonical_json"])
        if errs:
            raise ValueError(f"invalid v2 target in {row['example_id']}: {errs}")

    preflight = {
        "experiment_id": cfg["experiment_id"],
        "model_id": cfg["model"]["id"],
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "include_projector": bool(cfg["model"].get("include_projector", True)),
        "vision_top_k_blocks": int(cfg["model"].get("vision_top_k_blocks", 0)),
        "max_pixels": int(cfg["training"]["max_pixels"]),
        "numeric_loss_weight": float(cfg["training"].get("numeric_loss_weight", 2.5)),
        "smoke_20": bool(args.smoke_20),
    }
    print(json.dumps(preflight, indent=2, sort_keys=True))
    if not args.execute:
        print("Preflight passed; add --execute on GPU to begin training.")
        return 0

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    started = time.perf_counter()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["training"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    model_id = cfg["model"]["id"]
    revision = cfg["model"].get("revision")
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    max_pixels = int(cfg["training"]["max_pixels"])
    processor.image_processor.size["longest_edge"] = max_pixels
    processor.image_processor.size["shortest_edge"] = min(
        int(processor.image_processor.size.get("shortest_edge", max_pixels)), max_pixels
    )

    use_4bit = bool(cfg["model"].get("load_in_4bit", False))
    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if use_4bit
        else None
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quant_cfg,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    include_projector = bool(cfg["model"].get("include_projector", True))
    vision_top_k = int(cfg["model"].get("vision_top_k_blocks", 0))
    discovery = discover_lora_targets(
        model,
        include_projector=include_projector,
        vision_top_k_blocks=vision_top_k,
    )
    (output_dir / "lora_targets.json").write_text(
        json.dumps(discovery.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lora_cfg = cfg["model"]["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora_cfg["rank"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            target_modules=list(discovery.selected_targets),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )

    adapter = Qwen35ConversationAdapter()
    mode = FormatTaxMode(cfg["training"].get("format_tax_mode", "direct_json"))
    max_length = int(cfg["training"]["max_length"])

    def _apply_template(msgs: list[dict[str, Any]], *, add_gen: bool) -> Any:
        try:
            return processor.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=add_gen,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )
        except TypeError:
            return processor.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=add_gen,
                return_dict=True,
                return_tensors="pt",
            )

    def prepare(row: dict[str, Any]) -> dict[str, Any] | None:
        if not Path(row["image"]).is_file():
            return None
        ctx_raw = row.get("context")
        ctx = OptionalContext(**ctx_raw) if isinstance(ctx_raw, dict) else None
        full_msgs = adapter.v2_messages(
            image=row["image"],
            assistant_output=row["target"],
            mode=mode,
            analysis_text=row.get("analysis_text"),
            context=ctx,
        )
        prompt_msgs = adapter.v2_messages(
            image=row["image"],
            assistant_output=None,
            mode=mode,
            context=ctx,
        )
        encoded = _apply_template(full_msgs, add_gen=False)
        prompt = _apply_template(prompt_msgs, add_gen=True)
        if encoded["input_ids"].shape[-1] > max_length:
            return None
        start = assistant_start_index(
            encoded["input_ids"][0].tolist(), prompt["input_ids"][0].tolist()
        )
        out = {k: v.squeeze(0) for k, v in encoded.items()}
        labels = out["input_ids"].clone()
        labels[:start] = -100
        out["labels"] = labels
        return out

    prepared_train = [x for r in train_rows if (x := prepare(r)) is not None]
    prepared_val = [x for r in val_rows if (x := prepare(r)) is not None]
    if not prepared_train:
        raise RuntimeError("zero valid training examples after preprocessing")

    # Precompute token IDs representing digits/mass buckets for auxiliary loss weighting
    numeric_weight = float(cfg["training"].get("numeric_loss_weight", 2.5))
    numeric_token_ids: set[int] = set()
    if numeric_weight > 1.0:
        vocab = processor.tokenizer.get_vocab()
        for tok_str, tok_id in vocab.items():
            cleaned = tok_str.replace("Ġ", "").replace("▁", "")
            if cleaned and (cleaned.isdigit() or NUMERIC_OR_BUCKET_RE.match(cleaned)):
                numeric_token_ids.add(int(tok_id))
    numeric_id_tensor = torch.tensor(sorted(numeric_token_ids), dtype=torch.long)

    class WeightedNumericTrainer(Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            labels = inputs.get("labels")
            if labels is None or numeric_weight <= 1.0:
                outputs = model(**inputs)
                loss = outputs.loss
                return (loss, outputs) if return_outputs else loss
            forward_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            outputs = model(**forward_inputs)
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            per_tok = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(shift_labels)
            valid_mask = shift_labels != -100
            weights = valid_mask.to(per_tok.dtype)
            if numeric_id_tensor.numel() > 0:
                is_num = torch.isin(shift_labels, numeric_id_tensor.to(shift_labels.device))
                weights = torch.where(valid_mask & is_num, weights * numeric_weight, weights)
            loss = (per_tok * weights).sum() / weights.sum().clamp_min(1.0)
            return (loss, outputs) if return_outputs else loss

    tr = cfg["training"]
    max_steps = 8 if args.smoke_20 else int(tr.get("max_steps", -1))
    num_epochs = 2.0 if args.smoke_20 else float(tr.get("num_train_epochs", 2.0))
    eff_batch = max(1, int(tr["micro_batch_size"]) * int(tr["gradient_accumulation_steps"]))
    est_total_steps = (
        max_steps
        if max_steps > 0
        else max(1, math.ceil(len(prepared_train) / eff_batch * num_epochs))
    )
    warmup_ratio = float(tr["warmup_ratio"])
    warmup_steps = max(1, int(round(est_total_steps * warmup_ratio)))

    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": int(tr["micro_batch_size"]),
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(tr["gradient_accumulation_steps"]),
        "learning_rate": float(tr["learning_rate"]),
        "lr_scheduler_type": str(tr.get("lr_scheduler_type", "cosine")),
        "warmup_steps": warmup_steps,
        "weight_decay": float(tr["weight_decay"]),
        "max_grad_norm": float(tr["max_grad_norm"]),
        "bf16": True,
        "gradient_checkpointing": True,
        "eval_steps": 4 if args.smoke_20 else int(tr["evaluation_steps"]),
        "save_strategy": "steps",
        "save_steps": 4 if args.smoke_20 else int(tr["save_steps"]),
        "save_total_limit": 3,
        "logging_steps": 1 if args.smoke_20 else int(tr["logging_steps"]),
        "report_to": [],
        "seed": seed,
        "data_seed": seed,
        "remove_unused_columns": False,
    }
    if "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in ta_params:
        ta_kwargs["evaluation_strategy"] = "steps"
    # Drop any argument removed in newer transformers 5.x releases cleanly
    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_params}

    trainer = WeightedNumericTrainer(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=prepared_train,
        eval_dataset=prepared_val,
        data_collator=make_multimodal_collator(processor, torch),
    )

    resume_ckpt = args.resume_from_checkpoint
    if not resume_ckpt and not args.smoke_20:
        ckpt_root = output_dir / "checkpoints"
        if ckpt_root.is_dir():
            existing = sorted(
                (p for p in ckpt_root.glob("checkpoint-*") if p.is_dir()),
                key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
            )
            if existing:
                resume_ckpt = str(existing[-1])
                print(f"Auto-resuming from latest checkpoint: {resume_ckpt}", flush=True)

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    processor.save_pretrained(output_dir / "processor")

    elapsed = time.perf_counter() - started
    cu_rate = float(os.environ.get("COLAB_CU_PER_HOUR", "0.0"))
    summary = {
        **preflight,
        "global_step": trainer.state.global_step,
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
        "elapsed_seconds": round(elapsed, 2),
        "estimated_colab_cu": round(cu_rate * elapsed / 3600.0, 4) if cu_rate > 0 else None,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

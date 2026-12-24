#!/usr/bin/env python3
"""GRPO / DAPO verifiable-reward RLVR trainer for FoodMini v2 with immutable rollout logs."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import yaml

from foodmini.nutrition.linker import UsdaEntityLinker
from foodmini.training.formatting import FormatTaxMode, OptionalContext, Qwen35ConversationAdapter
from foodmini.training.rewards import compute_v2_reward
from foodmini.utils.jsonl import AppendOnlyJsonl


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--usda-reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows = read_jsonl(args.train_jsonl)
    linker = UsdaEntityLinker.from_json(args.usda_reference)
    print(
        json.dumps(
            {
                "experiment_id": cfg["experiment_id"],
                "prompts": len(rows),
                "group_size": int(cfg["grpo"]["num_generations"]),
                "beta": float(cfg["grpo"]["beta"]),
                "lr": float(cfg["grpo"]["learning_rate"]),
                "max_steps": args.max_steps or int(cfg["grpo"]["max_steps"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not args.execute:
        print("GRPO preflight passed; add --execute on A100/G4 GPU to launch RLVR.")
        return 0

    import warnings

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    warnings.filterwarnings("ignore", message=".*gradient_checkpointing.*")

    started = time.perf_counter()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rollout_log = AppendOnlyJsonl(output_dir / "rollouts_immutable.jsonl", key_field="rollout_id")

    seed = int(cfg["grpo"]["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model_id = cfg["model"]["id"]
    revision = cfg["model"].get("revision")
    if (args.sft_adapter / "preprocessor_config.json").is_file() or (
        args.sft_adapter / "processor_config.json"
    ).is_file():
        processor = AutoProcessor.from_pretrained(args.sft_adapter)
    elif (args.sft_adapter.parent / "processor").is_dir():
        processor = AutoProcessor.from_pretrained(args.sft_adapter.parent / "processor")
    else:
        processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    max_pixels = int(cfg["grpo"].get("max_pixels", 393216))
    processor.image_processor.size["longest_edge"] = max_pixels
    processor.image_processor.size["shortest_edge"] = min(
        int(processor.image_processor.size.get("shortest_edge", max_pixels)), max_pixels
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    # Load SFT adapter first to snapshot KL reference weights, then auto-resume if GRPO checkpoints exist.
    policy = PeftModel.from_pretrained(base_model, args.sft_adapter, is_trainable=True)
    ref_state = {
        k: v.detach().clone().cpu()
        for k, v in policy.named_parameters()
        if v.requires_grad
    }

    start_step = 1
    existing_ckpts = sorted(
        (p for p in output_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if existing_ckpts:
        latest = existing_ckpts[-1]
        resume_step = int(latest.name.split("-")[-1])
        print(f"Auto-resuming GRPO from {latest} (next step={resume_step + 1})", flush=True)
        policy.load_adapter(str(latest), adapter_name="default", is_trainable=True)
        start_step = resume_step + 1

    policy.train()

    grpo = cfg["grpo"]
    group_size = int(grpo["num_generations"])
    beta = float(grpo["beta"])
    lr = float(grpo["learning_rate"])
    max_new_tokens = int(grpo["max_new_tokens"])
    temperature = float(grpo.get("temperature", 0.7))
    max_steps = args.max_steps or int(grpo["max_steps"])
    save_steps = int(grpo.get("save_steps", 50))
    clip_low = float(grpo.get("clip_low", 0.2))
    clip_high = float(grpo.get("clip_high", 0.28))  # DAPO clip-higher

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    adapter = Qwen35ConversationAdapter()
    mode = FormatTaxMode(grpo.get("format_tax_mode", "direct_json"))

    rng = random.Random(seed)
    pool = list(rows)
    rng.shuffle(pool)
    step_metrics: list[dict[str, Any]] = []
    audit_samples: list[dict[str, Any]] = []

    for step in range(start_step, max_steps + 1):
        row = pool[(step - 1) % len(pool)]
        if not Path(row["image"]).is_file():
            continue
        ctx_raw = row.get("context")
        ctx = OptionalContext(**ctx_raw) if isinstance(ctx_raw, dict) else None
        prompt_msgs = adapter.v2_messages(
            image=row["image"],
            assistant_output=None,
            mode=mode,
            context=ctx,
        )
        try:
            prompt_inputs = processor.apply_chat_template(
                prompt_msgs,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            ).to(policy.device)
        except TypeError:
            prompt_inputs = processor.apply_chat_template(
                prompt_msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(policy.device)
        prompt_len = int(prompt_inputs["input_ids"].shape[1])

        policy.eval()
        if hasattr(base_model, "gradient_checkpointing_disable"):
            base_model.gradient_checkpointing_disable()
        completions_ids: list[torch.Tensor] = []
        rewards: list[float] = []
        breakdowns: list[dict[str, Any]] = []

        eos_id = processor.tokenizer.eos_token_id
        with torch.no_grad():
            batched_ok = False
            try:
                gen_batch = policy.generate(
                    **prompt_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    num_return_sequences=group_size,
                    use_cache=True,
                    pad_token_id=eos_id,
                )
                raw_seqs = [gen_batch[g, prompt_len:] for g in range(group_size)]
                batched_ok = True
            except (RuntimeError, ValueError, IndexError):
                torch.cuda.empty_cache()
                raw_seqs = []
            if not batched_ok:
                for _ in range(group_size):
                    gen = policy.generate(
                        **prompt_inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=0.95,
                        use_cache=True,
                        pad_token_id=eos_id,
                    )
                    raw_seqs.append(gen[0, prompt_len:])

            expected = {
                "is_food": row["target"]["is_food"],
                "foods": row["target"]["foods"],
                "measured_total_mass_g": row.get("measured_total_mass_g")
                or sum(f["estimated_mass_g"] for f in row["target"]["foods"]),
                "direct_nutrition_estimate": row.get("measured_nutrition"),
            }
            for g, raw_seq in enumerate(raw_seqs):
                # Trim trailing pad/eos duplicates cleanly
                if eos_id is not None:
                    eos_pos = (raw_seq == eos_id).nonzero(as_tuple=False)
                    if eos_pos.numel() > 0:
                        raw_seq = raw_seq[: int(eos_pos[0].item()) + 1]
                text = processor.decode(raw_seq, skip_special_tokens=True)
                rb = compute_v2_reward(text, expected, linker=linker)
                completions_ids.append(raw_seq)
                rewards.append(rb.total)
                breakdowns.append(rb.to_dict())
                rollout_rec = {
                    "rollout_id": f"step{step}_g{g}_{row['example_id']}",
                    "step": step,
                    "example_id": row["example_id"],
                    "raw_completion": text,
                    "reward": rb.to_dict(),
                }
                rollout_log.append(rollout_rec)
                if len(audit_samples) < 50 and g == 0:
                    audit_samples.append(rollout_rec)

        mean_r = sum(rewards) / len(rewards)
        std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
        # DAPO dynamic sampling: skip degenerate zero-variance groups
        if std_r < 1e-4:
            step_metrics.append({"step": step, "mean_reward": mean_r, "skipped_zero_var": True})
            continue
        advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

        if hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()
        policy.train()
        optimizer.zero_grad()
        total_loss_val = 0.0
        for comp_ids, adv in zip(completions_ids, advantages, strict=True):
            if comp_ids.numel() == 0:
                continue
            comp_len = int(comp_ids.numel())
            full_ids = torch.cat([prompt_inputs["input_ids"][0], comp_ids], dim=0).unsqueeze(0)
            attn = torch.ones_like(full_ids)
            model_inputs: dict[str, Any] = {
                "input_ids": full_ids,
                "attention_mask": attn,
            }
            for k, v in prompt_inputs.items():
                if k in {"input_ids", "attention_mask"}:
                    continue
                if isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape[1] == prompt_len:
                    pad_tail = torch.zeros((v.shape[0], comp_len), dtype=v.dtype, device=v.device)
                    model_inputs[k] = torch.cat([v, pad_tail], dim=1)
                else:
                    model_inputs[k] = v
            logits = policy(**model_inputs).logits[:, prompt_len - 1 : -1, :]
            log_probs = torch.log_softmax(logits, dim=-1)
            tok_lp = log_probs.gather(-1, comp_ids.view(1, -1, 1)).squeeze(-1).mean()
            # Clipped policy gradient objective with DAPO asymmetric bounds
            ratio = torch.exp(tok_lp - tok_lp.detach())
            clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
            pg_loss = -torch.min(ratio * adv, clipped * adv) / group_size
            pg_loss.backward()
            total_loss_val += float(pg_loss.detach().cpu())

        # L2 KL-proxy anchor toward SFT LoRA parameters (cheap & memory-safe on 40GB A100)
        if beta > 0.0:
            kl_anchor = torch.tensor(0.0, device=policy.device)
            for name, param in policy.named_parameters():
                if param.requires_grad and name in ref_state:
                    kl_anchor = kl_anchor + ((param - ref_state[name].to(param.device)) ** 2).mean()
            (beta * kl_anchor).backward()

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        valid_rate = sum(1 for b in breakdowns if b["valid_v2"]) / len(breakdowns)
        rec = {
            "step": step,
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "valid_rate": round(valid_rate, 4),
            "loss": round(total_loss_val, 5),
        }
        step_metrics.append(rec)
        if step % 10 == 0 or step == 1:
            print(json.dumps(rec, sort_keys=True), flush=True)
        if step % save_steps == 0:
            ckpt_dir = output_dir / f"checkpoint-{step}"
            policy.save_pretrained(ckpt_dir)
            processor.save_pretrained(ckpt_dir)

    final_dir = output_dir / "adapter"
    policy.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    processor.save_pretrained(output_dir / "processor")
    (output_dir / "audit_50_rollouts.jsonl").write_text(
        "".join(json.dumps(x, sort_keys=True) + "\n" for x in audit_samples),
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - started
    cu_rate = float(os.environ.get("COLAB_CU_PER_HOUR", "0.0"))
    summary = {
        "steps_completed": max_steps,
        "elapsed_seconds": round(elapsed, 2),
        "estimated_colab_cu": round(cu_rate * elapsed / 3600.0, 4) if cu_rate > 0 else None,
        "step_metrics": step_metrics,
    }
    (output_dir / "grpo_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"steps_completed": max_steps, "elapsed_seconds": round(elapsed, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

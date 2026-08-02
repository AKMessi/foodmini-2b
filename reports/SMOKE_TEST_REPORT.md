# Paid GPU smoke test report

Date: 2026-08-02 UTC

Outcome: **failed; gracefully stopped at the smoke budget boundary**.

## Verified before GPU execution

- Pinned student and processor resolved at revision
  `15852e8c16360a2fea060d615a32b45270f8a8fc` with the audited 4,571,274,023-byte payload.
- Production schema retained SHA-256
  `c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97`.
- All 20 image files and SHA-256 values passed; task counts were exactly 3 portion-nutrition,
  9 recognition, and 8 non-food.
- Licence/provenance audit had zero warnings or critical findings. Exact/perceptual duplicate and
  leakage checks had zero findings. All 20 supervision records passed the field-source contract;
  no absent annotation was serialized as a target.

## GPU gates reached

- Real Qwen3.5 processor and NF4/BF16 model load succeeded on the RTX 4090.
- The real processor loaded and preprocessed all 20 images with a 262,144-pixel upper bound.
- Runtime module inventory and language-only LoRA target reports were written; vision modules were
  excluded and vision parameters were frozen by the guarded training path.
- The explicit multimodal forward pass and backward pass succeeded without OOM.
- The deterministic 8-step debug stage completed. Checkpoints were saved, and the main stage resumed
  from the checkpoint and reached optimizer step 17 (well below the 60-step cap).
- At the stage boundary, the callback saved checkpoint 17 and `emergency_adapter`, wrote provenance,
  and exited with code 3. Run-end estimated cost was USD 0.66171 after 57m29s of Pod lifetime.
- Required post-run validation and local archival extended total Pod lifetime to 1h02m07s and the
  completion snapshot to USD 0.71439. This exceeds the USD 0.69 smoke acceptance cap by USD 0.02439;
  it is recorded as an additional mandatory failure, not hidden or treated as a budget increase.

## Failures and repairs

1. PyTorch 2.13.0+cu130 could not initialize on driver 550/CUDA 12.4. The dependency lock was pinned
   to CUDA 12.4-compatible PyTorch 2.6.0 and setup was rerun successfully.
2. The pinned model uses an indexed one-shard safetensors layout and has no `generation_config.json`.
   Download validation was corrected to require the index plus at least one indexed weight shard.
3. The real processor represents `size` as a `SizeDict`, not a built-in dict. The bounding path now
   uses its actual mutable mapping-like contract.
4. Trainer collation flattened `image_grid_thw`; it now stacks grid rows while concatenating visual
   patches. The corrected run trained successfully.

Each failure and retry is preserved in the setup, paid-smoke, training, and watchdog logs. Regression
assertions were added for the environment lock, sharded model layout, processor size contract, and
visual grid collation.

## Mandatory gates not reached

- Normal adapter save and adapter reload were not demonstrated (only the emergency adapter exists).
- Task-specific structured generation was not run.
- Complete production-schema generation was not run.
- Controlled schema validation and eight-image non-food evaluation were not run.
- Consequently, 6/8 non-food rejection and zero-catastrophic-output criteria were not measured.
- `predictions.json`, `controlled_evaluation.json`, and `smoke_result.json` do not exist.
- Peak VRAM and peak host memory were not finalized by the early-return path. A live observation during
  training was 8,130 MiB VRAM, but this is not claimed as the peak.
- Total estimated Pod cost at completion exceeded USD 0.69.

Because mandatory acceptance gates are missing, this smoke test did not pass and does not authorize
teacher generation or production training.

## Restarted-Pod engineering completion

Date: 2026-08-02 UTC. The current operator directive authorized a bounded repair on the restarted
Pod. The repair reused checkpoint 17 and did not repeat training. It corrected a genuine production
prompt implementation error: the prompt referred to the schema without spelling out its field names.
The complete required keys and exact non-food branch are now explicit, and a regression test locks
that behavior.

The repaired path demonstrated normal adapter save, adapter unload/reload, 20 task-specific
generations, and 17 controlled production generations. All 20 task outputs passed their task schema.
The adapter lifecycle and generation pipeline are therefore engineering-complete. Measured repair
runtime was 301.88 seconds, incremental restarted-Pod cost was USD 0.072606, peak allocated VRAM was
1,982.30 MiB, and peak host RSS was 5,179.73 MiB.

Semantic acceptance still failed and is not hidden: only 6/17 controlled outputs passed the complete
production schema; the controlled evaluator counted 11 catastrophic outputs. Non-food rejection was
6/8 and met that isolated gate. Most food failures emitted `is_food: true` with an empty food list and
null nutrition, reflecting destructive transfer from partial-schema smoke supervision. Two non-food
generations did not yield a JSON object. These are quality failures, not missing execution evidence.

The historical USD 0.69 smoke budget gate remains failed because the prior Pod's final handoff cost
was USD 0.784338. It was not retroactively rewritten. Under the restarted repair allocation, the
engineering pipeline is valid but the 20-example adapter is semantically unacceptable and must not be
selected as the final model.

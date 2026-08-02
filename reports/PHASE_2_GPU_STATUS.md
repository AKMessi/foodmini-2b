# Phase 2 GPU status

Current status: **ENGINEERING_SMOKE_COMPLETE_SEMANTIC_ACCEPTANCE_FAILED**

The `BLOCKED_AFTER_GPU_SMOKE` state below is retained as the historical incoming state. The
restarted-Pod repair completed the missing engineering lifecycle without repeating training; the
adapter still failed semantic production acceptance and was not promoted.

The paid 20-example smoke established real Qwen3.5 NF4/BF16 load, real vision preprocessing, safe
language-only LoRA discovery, frozen-vision forward/backward, checkpoint save, and checkpoint resume.
The budget callback stopped at estimated USD 0.66171 and preserved checkpoint 17 plus an emergency
adapter.

Required post-run validation and backup completed at an estimated total Pod cost of USD 0.71439 after
1h02m07s, USD 0.02439 beyond the acceptance cap. The actual GPU run itself stopped at USD 0.66171;
the overage accrued during required local reporting and archival while the Pod remained billable.

The phase remains blocked because adapter reload, task-specific generation, complete production-schema
generation, controlled evaluation, non-food rejection, catastrophic-output checks, and finalized peak
memory metrics were not completed. Food-R1 was not downloaded, no teacher labels were generated, no
production training/merge/quantization began, and nothing was uploaded.

No further paid retry is authorized in this phase. Preserve and download the local archive and its
SHA-256 sidecar, then terminate the RunPod manually.

## Restarted-Pod update

Status: **ENGINEERING_SMOKE_COMPLETE_SEMANTIC_ACCEPTANCE_FAILED**

The current operator directive supplied new bounded approval. Checkpoint 17 was reused for the exact
missing adapter-save/reload and generation lifecycle; no repeat training occurred. Engineering gates
are now complete, with 20/20 task-schema-valid generations. Controlled production quality remains
weak at 6/17 schema-valid, 11 catastrophic, and 6/8 correct non-food rejections. See
`artifacts/smoke_qwen35_2b/smoke_completion_result.json`, `predictions.json`,
`training_task_predictions.json`, and `controlled_evaluation.json`.

The repair used 301.88 seconds and USD 0.072606 additional restarted-Pod cost. Peak allocated VRAM was
1,982.30 MiB and peak host RSS was 5,179.73 MiB. The former USD 0.69 historical budget failure remains
recorded. The smoke adapter is informative only; it is not a final-checkpoint candidate.

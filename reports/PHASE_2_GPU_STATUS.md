# Phase 2 GPU status

Status: **BLOCKED_AFTER_GPU_SMOKE**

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

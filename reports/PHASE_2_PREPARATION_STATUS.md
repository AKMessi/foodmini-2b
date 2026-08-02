# Phase 2 preparation status

Status: **Phase 2B CPU gates complete; awaiting explicit approval for the paid GPU smoke**.

## Completed locally

- Created and audited exactly 12 food plus 8 non-food real images.
- Recorded exact SHA-256, dHash, source page, source revision, creator, licence, role, and label scope.
- Added controlled checks covering every non-food image and representative grounded food identities.
- Pinned the proposed Python 3.11 environment and all direct smoke dependencies.
- Added idempotent setup, student-only pinned download, cost-gated orchestration, backup, artifact-list,
  controlled-evaluation, and cleanup infrastructure.
- Kept Food-R1 behind a separate unused flag and confirmation; it is not part of the initial smoke.
- Kept production training and external upload disabled.

## Reviewed partial-supervision resolution

The operator approved field-level partial supervision in Phase 2B. The complete production contract at
`schemas/food_analysis.schema.json` is unchanged. Training instead uses three strict task schemas:

- 3 `portion_nutrition` examples containing only measured Nutrition5k fields actually present;
- 9 `food_recognition` examples containing only grounded food state and names;
- 8 `non_food` examples containing the exact complete non-food response.

Every serialized target leaf is declared supervised and has a recorded source. Every omitted semantic
field is explicitly unsupervised with a reason. Nutrition5k fibre, fabricated mass ranges, unlabelled
ingredients, unlabelled cooking methods, and unmeasured recognition-only nutrition never enter a
target. The paid preflight validates this contract before model download.

## Unresolved GPU compatibility risks

- The 84-package Python 3.11/Linux lock resolves, but PyTorch 2.13.0, CUDA 13 packages,
  Transformers 5.14.1, PEFT 0.20.0, and bitsandbytes 0.50.0 have not been installed or exercised
  together on the selected RunPod image.
- Real `Qwen3_5ForConditionalGeneration` processor fields, bounded image resizing, variable visual
  patch collation, BF16 NF4 loading, gradient checkpointing, and hybrid Gated DeltaNet fallback-kernel
  memory remain unproven until the smoke runs.
- Runtime module discovery has not proved that the language-side target set is accepted by PEFT, or
  that adapter reload and Trainer checkpoint resume work for this architecture.
- The 24 GB RTX 4090 estimate is not an OOM guarantee. Driver/CUDA mismatch or slow fallback kernels
  could consume the one-hour cost envelope.
- Prompt-only strict JSON may fail the 100% controlled schema-validity gate. Such a result is a failed
  smoke, not permission to weaken the production schema.
- MLX Swift conversion and iPhone memory/latency remain later deployment tests.

## Resource estimates (not proven)

- Student repository payload at the pinned revision: 4,571,274,023 bytes (4.257 GiB).
- Recommended free disk: 40 GiB; hard setup gate: 30 GiB.
- Expected peak VRAM on an RTX 4090 24 GB: approximately 16–23 GiB, unverified.
- Expected total time after setup: roughly 35–60 minutes, depending on Hub bandwidth and kernels.
- At USD 0.69/hour: roughly USD 0.40–0.69, with a hard USD 0.69 smoke ceiling measured from actual
  Pod creation time.

No model was downloaded, no GPU process or RunPod Pod was started, no upload occurred, and no money was
spent in Phase 2 or Phase 2B. Exact Phase 2B validation results and changed files are recorded in
`reports/PHASE_2B_STATUS.md`.

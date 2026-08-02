# Research plan

## Objective and success criteria

Build the strongest useful food VLM possible at approximately 2B scale while preserving USD 1.50 of the USD 8 balance. The app, not the VLM, remains authoritative for nutrition lookup. Model success is measured on:

- food/non-food rejection;
- component recall and identity accuracy;
- ingredient precision, with hidden ingredients not hallucinated as visible;
- component and total mass MAE plus interval coverage;
- cooking-method precision conditioned on stated visual evidence;
- strict JSON validity and semantic consistency;
- mobile latency, memory, thermal stability and artifact size.

## Phase boundaries

### Phase 0 — complete

Primary-source research, licensing audit, student/teacher verification, schema, repository scaffold, experiment design and budget. No weights/data downloaded, no paid service used, and no training performed.

### Phase 1 — proposed, operator approval required

1. Create a 20-image rights-cleared smoke set: 12 food, 8 non-food. Prefer operator-owned images and physically weigh the food examples where practical.
2. Install an exact locked Linux/CUDA environment and load `Qwen/Qwen3.5-2B` at the pinned revision.
3. Save untuned baseline predictions and raw Food-R1 teacher predictions. Never normalize in place.
4. Run one forward/backward batch with frozen vision and language-only QLoRA adapters.
5. Train the 20 examples with a 60-step cap, save/reload the adapter, and require 100% syntactic/schema-valid output on the smoke set.
6. Stop for operator review. This is not a generalization result.

### Later phases — not authorized

After a successful smoke gate, a separate approval can authorize a small train/validation run, ablations, quantization, and phone tests. GRPO/RL is explicitly out of scope until SFT and deployment are proven; it is too expensive and unstable for the current budget.

## Recommended first training experiment

Run `qwen35_2b_qlora_smoke_20` from `configs/smoke_qlora.yaml`:

- official pinned Qwen3.5-2B student;
- NF4 double-quantized frozen base;
- frozen vision encoder;
- rank-16 LoRA only on runtime-enumerated `model.language_model` linear modules;
- 20 rights-cleared examples, 3 epochs / maximum 60 optimizer steps;
- batch 1, gradient accumulation 4, gradient checkpointing;
- processor-driven image handling, at most 262,144 pixels per image;
- `max_length=None` to avoid truncating visual tokens;
- compare against the exact untuned baseline with the same prompt/decoding settings.

Do not call this run successful merely because loss falls. Required gates:

- processor and image inputs work without remote custom code;
- trainable-module report contains no vision parameters;
- finite loss and gradients;
- adapter save/reload reproduces output;
- 20/20 outputs parse and pass schema/semantic checks;
- at least 6/8 non-food images are rejected;
- no evaluation or official Nutrition5k test sample appears in training.

## Next experiment if the smoke passes

Proposed only: 256 training examples and 64 validation examples, with balanced food/non-food and an Indian-food slice. Use grounded/operator labels first, then a manifest-selected Nutrition5k training subset. Use Food-R1 outputs as parallel features for disagreement review, not replacements. One epoch plus at most one corrective epoch; no RL.

The 64 validation examples are never used for prompt selection after they become the scored validation split. A separate untouched test set is required before making performance claims.

## Compute and budget

RunPod's [published pricing page](https://www.runpod.io/pricing) listed a secure-cloud RTX 4090 24 GB at USD 0.69/hour and an RTX A5000 at USD 0.27/hour on the audit date. Availability and storage can change, so verify the console price immediately before launch and record it.

| Work item | GPU-hour estimate | Hard cap | Cost at USD 0.69/h |
|---|---:|---:|---:|
| Mandatory 20-example smoke, including inference and save/reload | 0.5–1.0 | 1.0 h | USD 0.35–0.69 |
| First 256/64 supervised experiment after approval | 1.5–3.0 | 3.0 h | USD 1.04–2.07 |
| Evaluation, adapter merge and quantization checks | 0.5–1.0 | 1.0 h | USD 0.35–0.69 |
| Contingency for one failed environment/retry | — | USD 1.50 | up to USD 1.50 |
| **Proposed planned maximum** | — | — | **USD 4.95** |

This leaves USD 1.55 within the USD 6.50 planned-compute ceiling and protects the separate USD 1.50 emergency reserve. Storage/idle time must be counted; terminate the pod when not actively using the GPU. Estimates are planning ranges, not completed measurements.

## Label strategy

Each field carries provenance:

- `measured`: physical scale or trusted dataset measurement;
- `human_visible`: annotator can directly ground it in pixels;
- `database_derived`: deterministic mapping from identity and grams;
- `teacher_estimated`: verbatim Food-R1 output;
- `normalized_teacher`: parsed/standardized teacher field;
- `unknown`.

Loss weighting should prefer measured mass and human-visible identity/ingredients. Teacher disagreement should widen uncertainty or trigger review. Never reward confident hidden-ingredient guesses.

## Experiment ledger requirements

For every paid run, preserve configuration, git commit, package lock, model/dataset revisions, sample manifest, baseline outputs, raw teacher outputs, logs, checkpoint checksum, metrics, actual wall-clock/GPU hours, and actual cost. Planned work stays labeled planned until these artifacts exist.

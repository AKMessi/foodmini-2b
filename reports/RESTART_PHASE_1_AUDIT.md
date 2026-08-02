# Restarted Pod Phase 1 audit

Date: 2026-08-02 UTC  
Status: **audit complete; stopped at the repository operator-review gate**

## Preserved state

- Git began clean at `dcd692c07575a888695bf2c83180fb7ad679defd`, matching `origin/main`.
- The pinned Qwen3.5-2B cache is present and resolves revision
  `15852e8c16360a2fea060d615a32b45270f8a8fc`. Its manifest records 13 files and a
  4,571,274,023-byte repository payload.
- Food-R1 weights and GGUF files are absent. No teacher output exists.
- Smoke checkpoint 17 contains adapter, optimizer, scheduler, RNG, trainer, and training-argument
  state. The adapter safetensors opens successfully with 372 tensors and 16,819,200 elements.
- Checkpoint 17 and `emergency_adapter` adapter weights are byte-identical with SHA-256
  `d8d2446255c00cf474ce1eba98c86ab269035f1090f07644cb0e1e5e388a98f2`.
- Trainer state records step 17 and epoch 3.4 in the resumed 60-step smoke stage. This is an
  interrupted engineering smoke, not a completed principal training result.
- No `predictions.json`, `controlled_evaluation.json`, `smoke_result.json`, baseline prediction,
  or evaluation metrics artifact exists.
- The live smoke artifact directory is intact. It was not restored from an archive.

## Backup verification

The final smoke archive was verified in place without extraction:

`/workspace/foodmini-backups/foodmini-smoke-20260802T054221Z.tar.gz`

Its measured SHA-256 is
`a059f52ae5a7c8160f3a47ee22ca5ba6e9cd11a6f79d9dbc5492aa52696977d1`, matching its sidecar and
the required checksum. The archive lists successfully. Three earlier archives and the staging tree
remain preserved; none was deleted or rebuilt.

## Exact smoke blocker classification

The prior attempts preserved four repaired technical failures: CUDA/PyTorch compatibility,
indexed-shard download validation, processor `SizeDict` handling, and `image_grid_thw` collation.
The final paid attempt then proved real NF4/BF16 load, multimodal preprocessing, runtime LoRA target
discovery, frozen-vision forward/backward, checkpoint save, and resume through step 17.

The remaining failed gates classify as:

- **checkpoint lifecycle failure:** normal adapter save/reload was not reached; only the emergency
  adapter was saved;
- **generation failure:** task-specific and full production-schema generation were not run;
- **schema/semantic acceptance unmeasured:** controlled schema validity, non-food rejection, and
  catastrophic-output gates have no predictions to score;
- **measurement lifecycle failure:** finalized peak VRAM and host-memory values were not emitted;
- **budget criterion failure:** final handoff recorded 1.136722 hours / USD 0.784338, above the old
  USD 0.69 smoke acceptance cap.

This is not evidence of a model/runtime incompatibility. It is an early-return lifecycle problem plus
an exhausted prior smoke budget. A future approved repair should reuse checkpoint 17 and run the
minimum adapter-reload/generation/controlled-evaluation path rather than repeat training.

## Dynamic restarted-Pod budget

The ambient restarted-Pod variables correctly state USD 0.70/hour, USD 5.80 maximum additional
spend, and USD 1.50 protected reserve. The previous Pod's latest cost record is USD 0.784338. Because
the repository also caps total planned project compute at USD 6.50, the stricter effective ceiling for
this restarted Pod is therefore USD 5.715662, not the nominal USD 5.80. At the initial restart
snapshot, USD 0.213239 had accrued and USD 5.502423 remained under that stricter ceiling.
The Phase 1 end snapshot at `2026-08-02T06:18:03Z` recorded 0.438850 hours, USD 0.307195 restarted-Pod
spend, and USD 5.408467 remaining under the effective ceiling.

If a later phase is approved, the bounded allocation from that snapshot is:

| Work | Maximum budget |
|---|---:|
| Smoke lifecycle repair and minimum controlled validation | USD 0.25 |
| Legally clean data construction and bounded teacher generation | USD 1.10 |
| Principal student training | USD 2.50 |
| Evaluation, selection, merge, GGUF/MLX preparation | USD 0.95 |
| Final preservation and contingency | USD 0.70 |
| Unallocated rounding margin | USD 0.002423 |

These are ceilings, not authorization or completed expenditure. The external watchdog runs every 30
seconds, warns at 70/80/90%, and uses the effective USD 5.715662 ceiling. It requests graceful
checkpoint-and-stop at USD 5.015662, preserving USD 0.70 for evaluation and artifact preservation.
It never terminates or deletes the Pod.

## CPU validation

The preserved training environment lacked the repository's development-only test tools. Pytest
9.1.1, Ruff 0.16.1, and Mypy 1.20.2 plus their small Python dependencies were installed into the
existing venv; no model or dataset was downloaded. One new watchdog regression test was added. The
repository then passed:

- 75 pytest tests with zero failures;
- Ruff over the full repository;
- Mypy over `src` and `scripts` with a fresh cache;
- Python byte compilation for `src`, `scripts`, and `tests`;
- Bash syntax validation for every shell script;
- the Phase 0 structural regression;
- canonical smoke manifest, licence/provenance, exact/perceptual duplicate, leakage, and partial
  supervision revalidation with zero findings;
- `git diff --check`, credential-pattern scan, and tracked-file size scan.

The 4.55 GB base safetensors header opens successfully and exposes 632 tensors. Checkpoint 17's
optimizer, scheduler, RNG, and training-argument ZIP containers all pass CRC validation. PyTorch's
safe `weights_only=True` loader does not admit the checkpoint RNG's NumPy reconstruction type by
default, so no unsafe pickle load was used merely to claim integrity.

## Phase boundary

Repository `AGENTS.md` requires a review stop after every phase and explicitly says Phase 2B is local
CPU work only. It prohibits model downloads, paid GPU work, teacher generation, and production
training without a new operator approval. No model was loaded and no GPU kernel was launched during
this restart audit. The next safe operation, after approval, is the minimal checkpoint-17 smoke
lifecycle repair; teacher generation and principal training remain gated on that smoke passing.

Stopping Python, Codex, tmux, Jupyter, or SSH does not stop RunPod billing. The operator must terminate
the Pod manually in RunPod when work is paused or complete.

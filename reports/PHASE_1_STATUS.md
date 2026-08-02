# FoodMini-2B Phase 1 status

Date: 2026-08-02

## Outcome

Phase 1 implements the CPU-side pipeline needed to prepare and police the mandatory 20-example GPU
smoke. Phase 0 model identities, revisions, licence conclusions, dataset restrictions, and MLX Swift
deployment preference remain unchanged. Phase 1 did not download or execute either model, download a
large dataset, train, upload, or spend money.

## Implemented

- strict food/non-food output schema, semantic physical checks, and valid/invalid fixtures;
- typed canonical source/label/licence/provenance records and deterministic manifest I/O;
- exact and perceptual duplicate checks, missing-image/provenance/licence audits, and cross-split
  leakage failure status;
- resumable append-only teacher generation records, separated raw/parsed/filtered outputs, endpoint
  mode, lazy future local Transformers backend, versioned evidence-only prompt, metadata, retries, and
  latency;
- conservative teacher scoring with schema, mass range, grounded label, component total, calorie,
  uncertainty, catastrophic, and accept/reject/review decisions;
- mixture construction from grounded, recognition/decomposition, accepted teacher, general retention,
  and non-food records with evaluation/rejected-teacher exclusion;
- isolated Qwen processor conversation adapter and compact schema-valid assistant JSON;
- guarded QLoRA entrypoint with runtime linear-module discovery, vision/output exclusions, lifecycle
  gates, adapter/checkpoint/reload/resume paths, structured generation, provenance, and budget callback;
- comprehensive evaluation metrics and central catastrophic-output definition;
- deterministic synthetic nutrition grounding with aliases and raw/cooked states;
- independently testable budget calculations, logs, graceful stop sentinel, Pod termination warning,
  and no automatic Pod deletion;
- reusable run provenance for code, configuration, data, environment, package, GPU, time, seed, and
  cost metadata.

## Decisions preserved

- Student pin: `Qwen/Qwen3.5-2B` at
  `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- Teacher pin: `zy12123/Food-R1` at
  `c70e0d6585b1e81923432df46014d6ce32855e3f`.
- Preferred mobile deployment: MLX Swift LM Qwen3.5 Vision path, not llama.cpp, pending real export and
  device testing.
- Teacher labels are noisy supervision. Grounded labels take precedence and immutable raw teacher
  responses are retained.
- Dataset training permission and redistribution permission remain distinct. Research-only and
  uncertain datasets remain blocked from commercial assumptions.
- Maximum planned compute remains USD 6.50 with a protected USD 1.50 reserve. The first smoke is
  separately capped at USD 0.69.

## Not completed (by design)

- No real Qwen model architecture has been loaded, so selected LoRA modules are not yet known.
- No forward, backward, adapter reload, checkpoint resume, or generation has been demonstrated on the
  pinned checkpoint.
- No Food-R1 endpoint or local backend has been exercised.
- No MLX conversion or iPhone inference has been performed.
- No 20-image smoke manifest has been created because Phase 1 does not authorize dataset downloads and
  no operator-supplied image set was present.
- No full training is authorized or automatically started.

## Phase boundary

Stop here for operator review. The command in `GPU_SMOKE_SPEC.md` is a future Phase 2 action and was not
run.

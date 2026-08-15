# FoodMini v0.2 Repository Audit

Audit date: 2026-08-15 IST  
Branch point: `main` at `6eb9f41d5bfb838dc4addcab1bd707a907a5e063`

## Facts and measured repository state

The repository is a Python 3.10+ research scaffold with typed source records, JSONL manifests,
task-specific partial-supervision schemas, a Qwen chat serializer/collator, budget guards, dataset
provenance audits, evaluation metrics, and guarded GPU entry points. The successful mobile salvage is
merged into `main`; v0.2 work is isolated on `v0.2-alpha`.

The deployed contract is `schemas/foodmini_mobile_v1.schema.json`: food/non-food plus an array of
visible component names and integer grams. Nutrition lookup remains in
`src/foodmini/nutrition/grounding.py`, outside model generation. The v0.1 training path is based on
`src/foodmini/training/` and `scripts/train_principal.py`. Dataset records and split/provenance checks
live in `src/foodmini/data/`. Existing evaluation logic is in `src/foodmini/evaluation/metrics.py`,
`scripts/evaluate.py`, and the salvage benchmark scripts.

Frozen v0.1 source manifests contain 1,708 training, 123 validation, and 204 evaluation records.
Their SHA-256 values are respectively `a035796bed4e1fefdc42c267d080f1c235dbc8797c771745688cef7c4c4eca64`,
`a5c2ee9c5b04cd6eaa58ad782a3ca79970af42fa9d5831618921cb4a17489d6c`, and
`c451be4ebf58d00473008abd0f191498fb325c431db059c4ef07024722d9701e`.
The immutable salvage regression manifests contain 40 diagnostic and 100 final examples. v0.2 will
not edit their expected labels or use the final 100 for checkpoint selection.

## Reusable components

- `ExampleRecord`, manifest readers/writers, SHA-256/dHash helpers, provenance checks, and budget
  guards are reusable.
- The partial-supervision schemas already establish the crucial principle that absent labels are not
  guessed. The v0.2 training contract can make the task type more explicit while preserving it.
- Qwen assistant-only masking and the multimodal collator are reusable after a CPU-only fixture test.
- The pinned base revision, step-300 adapter, merge procedure, compact llama.cpp runtime contract,
  and immutable regression set are well documented and reusable.
- Deterministic nutrition grounding is reusable behind a provider interface.

## Obsolete v0.1 assumptions

- Exact normalized strings are insufficient as the only component identity metric.
- Raw MAPE over tiny ingredients is not a useful primary portion metric.
- Validation loss and the legacy 100-image set must not select v0.2 checkpoints.
- The original giant output contract, inferred cooking prose, uncertainty ranges, direct nutrition
  generation, and forced 1,024 image tokens are not part of v0.2 supervision.
- A single RGB frame per measured dish leaves lawful within-dish visual diversity unused; any added
  views must remain grouped by dish and be deduplicated.

## Licensing and provenance state

The repository distinguishes source revision, licence text, provenance URL, creator, raw manifests,
derived training records, and frozen splits. Existing Nutrition5k and Commons records are frozen for
v0.1. A code or annotation licence is not treated as proof that underlying images permit commercial
training. v0.2 dataset decisions therefore require a source-by-source audit and an explicit status.

## Measured evaluation weakness

The Q4 salvage benchmark achieved 100% JSON/schema/semantic validity, 100% food acceptance and
non-food rejection, and zero crashes. Exact component precision was 59.92%, recall 31.88%, and F1
41.62%; matched-name mass MAE was 40.84 g at 154 scored components. Component recall is the primary
v0.2 optimization target. The 552.05% MAPE is dominated by tiny components and must be replaced by a
coverage-aware metric family.

## Required extensions

The v0.2 work must extend `src/foodmini/evaluation/` with canonical identity, portion aggregation,
failure classification, machine-readable evaluation, and end-to-end nutrition metrics; extend
`src/foodmini/data/` with benchmark and group-aware leakage contracts; extend
`src/foodmini/training/` with explicit `recognition_only`, `recognition_and_mass`, and `non_food`
records; and add v0.2 schemas, taxonomy data, configs, CLI scripts, tests, and handoff reports.

## Engineering constraints

Only 13.3 GB was free on `D:` at audit time, below the 30 GB repository safety floor. No dataset or
model download is safe in this mission. Download tools may be prepared and dry-run, but payload
materialization is deferred. No GPU, CUDA, RunPod, model inference, GGUF work, or paid action is
authorized.

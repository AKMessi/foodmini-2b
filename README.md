# FoodMini-2B

FoodMini-2B is a research project to build a practical food vision-language model for 4-bit, on-device inference on iPhone 14 Pro and newer devices. The model should reject non-food images, identify every visible food component and visible ingredient, estimate component and total mass with honest ranges, infer cooking methods only from visible evidence, and emit strict JSON. Nutrition is primarily a deterministic database-lookup concern; model-generated calories and macros are secondary comparison fields.

## v0.1 controlled-run outcome

The bounded v0.1 run completed one 427-step grounded QLoRA epoch and selected checkpoint 300 using
frozen validation. The adapter improves frozen-test food/non-food accuracy (74.02% to 77.94%),
component F1 (10.78% to 22.99%), and portion MAE (59.18 g to 45.13 g), but strict production-schema
validity remains only 10.78% and catastrophic outputs remain 89.71%. This is a preserved research
checkpoint, not a production-safe food model.

The merged Hugging Face model is verified against adapter inference. Multimodal BF16, Q8_0,
Q5_K_M, and Q4_K_M GGUF files load and ingest images at the pinned llama.cpp revision, but exhibit a
large food-rejection regression versus Transformers. An Apple-Silicon MLX conversion script is
prepared; no MLX conversion or iPhone test is claimed. See [the final evaluation](reports/EVALUATION_REPORT.md),
[model selection](reports/MODEL_SELECTION.md), and [model card](MODEL_CARD.md).

## Phase 0 decision

The recommended student is [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B), pinned for research reproducibility to Hugging Face revision `15852e8c16360a2fea060d615a32b45270f8a8fc` as observed on 2026-08-02. It is the official post-trained, native multimodal 2B checkpoint, uses `Qwen3_5ForConditionalGeneration`, and includes the official Qwen vision processor files. Its model repository declares Apache-2.0.

The verified teacher is [`zy12123/Food-R1`](https://huggingface.co/zy12123/Food-R1), revision `c70e0d6585b1e81923432df46014d6ce32855e3f`. It is a full Qwen3-VL-8B-derived checkpoint: its BF16 tensor index is 17,534,247,392 bytes, despite a misleading Hugging Face UI parameter display. Teacher outputs are weak supervision and must be preserved verbatim beside any normalized labels.

No model, dataset, or package was downloaded and no training was performed in Phase 0.

## Phase 1 status

The CPU-side pipeline for the mandatory 20-example smoke is implemented and tested. It includes the
strict schema, typed manifests and leakage audits, immutable teacher-output handling, teacher filtering,
mixture construction, mocked Qwen formatting, runtime LoRA target discovery, a guarded QLoRA entrypoint,
evaluation, synthetic nutrition grounding, budget protection, and run provenance. No model or large
dataset was downloaded, no GPU was used, and no money was spent.

The GPU smoke has not run. See `reports/GPU_SMOKE_SPEC.md` for its exact future pass criteria and guarded
operator command.

## Phase 2 preparation status

The cleared 20-image set, controlled checks, pinned Linux dependency lock, student-only downloader,
RunPod setup/orchestrator, cost gate, artifact backup, and CPU tests are complete. Phase 2B resolves the
reviewed incomplete-label blocker with separate, task-specific training contracts. The production
inference schema remains unchanged and complete; training targets contain only grounded fields. The
smoke mixture is exactly 3 `portion_nutrition`, 9 `food_recognition`, and 8 `non_food` records. No model
weights, GPU, Pod, upload, or paid service was used.

## Repository map

- `configs/`: disabled-by-default experiment plans and immutable model revisions.
- `schemas/`: the strict production JSON Schema plus valid and invalid fixtures.
- `schemas/training/`: strict task-specific schemas for grounded partial supervision.
- `data/manifests/`: provenance, license, split, and checksum manifest guidance.
- `scripts/`: manifest, teacher, mixture, training, evaluation, budget, and validation entrypoints.
- `src/foodmini/`: typed pipeline implementation.
- `tests/`: CPU-compatible schema, data, teacher, training, evaluation, nutrition, budget, and
  provenance tests.
- `reports/`: Phase 0 audits and Phase 1 architecture, smoke, test, and status reports.
- `artifacts/`: artifact policy; model weights and dataset payloads stay untracked.

## Local validation

Python 3.10 or newer is required.

```powershell
python -m pip install -e ".[dev]"
python scripts/validate_prediction.py schemas/fixtures/valid_food.json
python -m pytest
python -m ruff check .
python -m mypy src scripts
```

Installing the `train` extra is intentionally deferred to the future approved RunPod smoke. The package
versions in `pyproject.toml` are compatibility candidates, not a claim that end-to-end Qwen3.5
multimodal QLoRA has passed.

## Read first

- [Research plan](reports/RESEARCH_PLAN.md)
- [Model audit](reports/MODEL_AUDIT.md)
- [Dataset audit](reports/DATASET_AUDIT.md)
- [Deployment audit](reports/DEPLOYMENT_AUDIT.md)
- [Phase 0 status](reports/PHASE_0_STATUS.md)
- [Pipeline architecture](reports/PIPELINE_ARCHITECTURE.md)
- [GPU smoke specification](reports/GPU_SMOKE_SPEC.md)
- [CPU test report](reports/CPU_TEST_REPORT.md)
- [Phase 1 status](reports/PHASE_1_STATUS.md)
- [Phase 2 preparation status](reports/PHASE_2_PREPARATION_STATUS.md)
- [Partial-supervision design](reports/PARTIAL_SUPERVISION_DESIGN.md)
- [Phase 2B status](reports/PHASE_2B_STATUS.md)
- [Smoke dataset audit](reports/SMOKE_DATASET_AUDIT.md)
- [RunPod execution plan](reports/RUNPOD_EXECUTION_PLAN.md)

## Post-training path to production (plan, not results)

- [Post-training and benchmarking plan](reports/POST_TRAINING_PRODUCTION_PLAN.md) — root-cause audit of
  v0.1, target definition, cost model, and the phased plan.
- [Immediate action list](reports/POST_TRAINING_ACTION_LIST.md) — the free, CPU-only first tier.
- [Literature review](reports/POST_TRAINING_LITERATURE_REVIEW.md) — method-by-method ROI assessment.

The central finding is that v0.1's 89.71% catastrophic-output rate is dominated by a
training/inference contract mismatch, not by model capacity: the released checkpoint was trained on a
different JSON object than the one it is scored on. The salvage grammar-constrained run already
reaches 100% schema validity and 0% catastrophes. Nothing in these documents is a claim of completed
work.

The permanent operating constraints are in [AGENTS.md](AGENTS.md). Phase 2B stops before any paid GPU
action for operator review.

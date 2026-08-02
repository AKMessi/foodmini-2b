# Phase 2B status

Status: **ready for a separately approved paid GPU smoke**. Phase 2B itself remained local and CPU
only. No model was downloaded, no GPU or RunPod Pod was started, nothing was uploaded, and no money was
spent.

## Task composition

- 3 `portion_nutrition` records: the measured Nutrition5k examples.
- 9 `food_recognition` records: the recognition-only food examples.
- 8 `non_food` records: the exact complete non-food target.
- 0 `full_food_schema` records.

## Supervised and unsupervised fields

Across records, `is_food` is supervised 20 times. Food name is supervised in all 12 food records.
Measured component mass, measured total mass, calories, protein, carbohydrates, and fat are supervised
only in the 3 Nutrition5k records. The complete non-food branch (`is_food`, empty `foods`, empty
`uncertainties`, and null direct nutrition) is supervised only in the 8 non-food records.

For all 12 food records, mass range, confidence, cooking method, visible ingredients, uncertainty text,
and fibre are explicitly unsupervised. Component and total mass plus all nutrition fields are also
unsupervised for the 9 recognition records. No missing field is serialized into a training target.

## Evidence that no label was fabricated

- All 20 records pass their task-specific JSON Schema.
- All 85 serialized target leaves have an exact target path, supervised semantic field, approved
  grounded source kind, and source reference.
- The validator rejects a target value that is undeclared, unsourced, sourced from an unapproved kind,
  or prohibited by its task policy.
- Nutrition5k fibre does not appear in any measured target.
- Exact mass does not generate a mass range.
- Recognition targets contain only `is_food` and names.
- Non-food targets exactly match the complete production non-food branch.
- The production schema SHA-256 remains
  `c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97` and is locked by test.

## Validation results

- Pytest: 71 passed, 0 failed, 0 skipped.
- Ruff: passed.
- Mypy: passed across 44 source/script files.
- Compileall: passed.
- Bash syntax: passed for every shell script.
- Phase 0 regression check: passed.
- Structured files: 28 JSON, 3 JSONL, 5 YAML, and 1 TOML parsed; JSON Schemas passed their
  meta-schema check.
- Smoke manifest/audit/duplicate checks: passed with zero warnings, critical findings, duplicates, or
  leakage findings.
- Supervision validation: passed with 20 records and exact 3/9/8 counts.
- Paid CPU preflight: passed when supplied valid budget variables and
  `I_UNDERSTAND_THIS_IS_PAID=1`; it did not download anything.

Intermediate failures were not skipped: a tuple/list mutation error in one test fixture, a malformed
one-off statistics command, and one Ruff line-length finding were corrected and rerun.

## Commands executed

Repository inspection used `Get-Content`, `Select-String`, `rg`, `rg --files`, `git status --short`,
`git diff --stat`, `git diff --name-only`, and `git ls-files --others --exclude-standard`. The action
and validation commands were:

```text
$env:PYTHONPATH='src'; python scripts/build_training_dataset.py data/manifests/smoke_20.jsonl configs/smoke_qlora.yaml data/training/smoke_20.jsonl
$env:PYTHONPATH='src'; python -m pytest tests/test_partial_supervision.py tests/test_training.py tests/test_phase2_preparation.py -q
$env:PYTHONPATH='src'; python -m pytest tests/test_partial_supervision.py -q
$env:PYTHONPATH='src'; python scripts/validate_supervision.py data/training/smoke_20.jsonl --manifest data/manifests/smoke_20.jsonl --report artifacts/phase2b/supervision_validation.json
$env:GPU_HOURLY_USD='0.69'; $env:MAX_COMPUTE_USD='6.50'; $env:PROTECTED_RESERVE_USD='1.50'; $env:POD_START_TIMESTAMP=(Get-Date).ToUniversalTime().ToString('o'); $env:I_UNDERSTAND_THIS_IS_PAID='1'; python scripts/phase2_preflight.py --config configs/smoke_qlora.yaml --require-training-dataset --require-paid-environment --report artifacts/phase2b/preflight_paid_gate.json
$env:PYTHONPATH='src'; <read-only Python supervision summary>
python -m pytest
python -m ruff check .
python -m mypy src scripts --no-incremental
python -m compileall -q src scripts tests
bash -n scripts/*.sh
python scripts/check_phase0.py
$env:PYTHONPATH='src'; <read-only structured JSON/JSONL/YAML/TOML/schema validation>
$env:PYTHONPATH='src'; python scripts/validate_manifest.py data/manifests/smoke_20.jsonl --report artifacts/phase2b/manifest_validation.json
$env:PYTHONPATH='src'; python scripts/audit_datasets.py data/manifests/smoke_20.jsonl --report artifacts/phase2b/dataset_audit.json
$env:PYTHONPATH='src'; python scripts/detect_duplicates.py data/manifests/smoke_20.jsonl --report artifacts/phase2b/duplicate_report.json
```

The supervision-summary command first failed because a reason-valued mapping was passed to
`Counter.update`; its corrected form passed. The first repository-wide Ruff run found one long line;
the corrected rerun passed.

## Phase 2B files created

```text
data/training/smoke_20.jsonl
reports/PARTIAL_SUPERVISION_DESIGN.md
reports/PHASE_2B_STATUS.md
schemas/training/food_recognition.schema.json
schemas/training/non_food.schema.json
schemas/training/portion_nutrition.schema.json
scripts/validate_supervision.py
src/foodmini/training/collation.py
src/foodmini/training/supervision.py
tests/test_partial_supervision.py
```

## Phase 2B files changed

```text
AGENTS.md
README.md
configs/smoke_qlora.yaml
data/manifests/smoke_controlled_checks.jsonl
reports/CPU_TEST_REPORT.md
reports/GPU_SMOKE_SPEC.md
reports/PIPELINE_ARCHITECTURE.md
reports/PHASE_2_PREPARATION_STATUS.md
reports/RUNPOD_EXECUTION_PLAN.md
reports/SMOKE_ACCEPTANCE_CRITERIA.md
reports/SMOKE_DATASET_AUDIT.md
scripts/build_training_dataset.py
scripts/phase2_preflight.py
scripts/run_smoke.sh
scripts/start_paid_smoke.sh
scripts/train.py
src/foodmini/evaluation/metrics.py
src/foodmini/training/__init__.py
src/foodmini/training/dataset_builder.py
src/foodmini/training/formatting.py
src/foodmini/training/lifecycle.py
tests/test_phase2_preparation.py
tests/test_training.py
```

The broader uncommitted worktree also contains the previously completed Phase 2 preparation files and
images; they are listed in `reports/PHASE_2_PREPARATION_STATUS.md` and were preserved.

## Future paid command and resource estimate

After entering the RunPod repository, setting the documented variables, and running
`bash scripts/setup_runpod.sh`, the exact paid launch is:

```bash
export I_UNDERSTAND_THIS_IS_PAID=1
bash scripts/start_paid_smoke.sh
```

Expected elapsed time is 35–60 minutes. At USD 0.69/hour, expected cost is USD 0.40–0.69, with the
smoke hard-capped at USD 0.69. The student payload is 4,571,274,023 bytes (4.257 GiB); 40 GiB free disk
is recommended and 30 GiB is the setup floor. Expected peak VRAM is approximately 16–23 GiB on a
24 GiB RTX 4090, not yet proven.

## Remaining GPU compatibility risks

- The pinned dependency combination has not been installed together on the eventual CUDA image.
- Real Qwen3.5 vision preprocessing, hybrid architecture kernels, NF4/BF16, gradient checkpointing,
  variable visual patch collation, and 24 GiB fit are unverified.
- Runtime LoRA target discovery may find no PEFT-safe language-side target set.
- Real forward/backward, adapter save/reload, checkpoint resume, and task/production generation have
  not run.
- Prompt-only production JSON may miss the 100% schema-validity gate.
- MLX Swift conversion and iPhone inference remain later work.

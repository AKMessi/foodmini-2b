# Phase 1 CPU test report

Date: 2026-08-02 (Asia/Calcutta)

No model weights, large datasets, GPU jobs, paid services, or uploads were used. Tests use JSON
fixtures, mock processor/model objects, temporary files, and a project-authored synthetic nutrition
table.

## Covered behavior

- valid food and non-food schema branches;
- negative/out-of-range/reversed/aggregate mass failures and nutrition bounds;
- manifest round trips, validation locations, duplicate IDs, exact duplicates, and split leakage;
- missing images and licence/provenance audit paths;
- teacher schema/physical/calorie/label filtering and evidence-only prompt behavior;
- nutrition aliases, raw/cooked separation, scaling, deterministic totals, and unresolved foods;
- component/ingredient/mass/nutrition/non-food/safety evaluation metrics;
- malformed and valid budget calculation;
- required run provenance and immutable resumable JSONL output;
- mocked Qwen chat-template formatting and runtime LoRA module discovery;
- checkpoint/resume smoke-state pass prevention;
- evaluation-record and rejected-teacher exclusion from mixtures.

## Final results

- Unit tests: `45 passed in 4.26s`; zero failures, skips, or xfails.
- Ruff: all checks passed.
- Mypy library pass: success across 25 source files.
- Mypy entrypoint pass: success across 12 script files.
- Python syntax compilation: success for `src`, `scripts`, and `tests`.
- Structured file validation: 17 JSON files, `pyproject.toml`, five YAML configs, and the Draft 2020-12
  JSON Schema validated successfully.
- CLI import/help validation: all 10 Phase 1 Python CLIs loaded with `PYTHONPATH=src`.
- Schema CLI: valid fixture accepted and invalid negative-mass fixture rejected.
- Bash syntax: `gpu_watchdog.sh` and `run_smoke.sh` passed `bash -n` once. A later repeat encountered a
  Windows WSL `HCS_E_CONNECTION_TIMEOUT`; no shell file had changed between the successful syntax pass
  and that environment-level timeout.

No failing test was skipped or suppressed. Intermediate pytest runs found one test-fixture expectation
issue (an empty ingredient set) which was corrected, after which the suite passed. Intermediate Ruff
and Mypy findings were fixed and the final passes are clean.

## Final validation commands

```text
python -m pytest
python -m ruff check .
python -m mypy src --no-incremental
python -m mypy scripts --no-incremental
python -m compileall -q src scripts tests
bash -n scripts/gpu_watchdog.sh scripts/run_smoke.sh
python scripts/check_phase0.py
python scripts/validate_prediction.py schemas/fixtures/valid_food.json
```

JSON/TOML/YAML validation used Python standard-library `json`/`tomllib`, PyYAML, and
`Draft202012Validator.check_schema`. No network access was involved.

## Phase 2 preparation addendum

Date: 2026-08-02 (Asia/Calcutta). No model weights, full dataset, GPU process, paid service, Pod, or
upload was used. Twenty small cleared image files total 4,576,120 bytes. One metadata-only Hugging Face
API call verified the pinned student commit and 4,571,274,023-byte repository payload without fetching
weights. Dependency resolution used package metadata; it did not install the resolved training stack.
The resolver downloaded a 24.8 MiB managed CPython 3.11 helper into the local uv cache; this was not a
model, dataset, repository artifact, GPU action, paid service, or RunPod action.

Final Phase 2 results:

- Unit tests: `56 passed in 4.64s`; zero failures, skips, or xfails.
- Ruff: all checks passed.
- Mypy: success across 41 source/script files with `--no-incremental`.
- Python syntax compilation: success for `src`, `scripts`, and `tests`.
- Bash syntax: every `scripts/*.sh` file passed `bash -n`.
- Phase 0 structural regression: passed.
- Structured files: 23 JSON files, two JSONL files, five YAML files, one TOML file, and two JSON
  Schemas parsed; both schemas passed their declared meta-schema check.
- Smoke manifest: 20 valid records, zero audit warnings/critical findings, zero duplicate/leakage
  findings, and all stored SHA-256/dHash values matched local files.
- CPU Phase 2 preflight: passed. Paid-data preflight: exited 2 with the intended missing-grounded-target
  blocker before any download.

Intermediate findings were not skipped: the first Phase 2 pytest run had one host-memory lifecycle
fixture failure; Ruff and Mypy surfaced additional style/type findings during iteration. All were fixed.
The first two dependency-lock resolutions failed because `tokenizers==0.23.0` has no
resolvable release for the target even though current metadata advertised that boundary; the compatible
released `tokenizers==0.22.2` was pinned and the 84-package Linux/Python 3.11 lock then resolved.

## Phase 2B addendum

Date: 2026-08-02 (Asia/Calcutta). No model weights, GPU process, Pod, upload, or paid service was used.

- Unit tests: `71 passed in 4.50s`; zero failures, skips, or xfails.
- Ruff: all checks passed.
- Mypy: success across 44 source/script files with `--no-incremental`.
- Python syntax compilation: success for `src`, `scripts`, and `tests`.
- Bash syntax: every `scripts/*.sh` file passed `bash -n`.
- Phase 0 structural regression: passed without loading a model or dataset.
- Structured validation: 28 JSON, 3 JSONL, 5 YAML, and 1 TOML file parsed; every JSON Schema passed
  Draft 2020-12 meta-schema validation.
- Supervision validator: 20 valid rows with exact counts of 3 `portion_nutrition`, 9
  `food_recognition`, and 8 `non_food`.
- Paid preflight: passed CPU-side with valid test environment values and explicit confirmation. The
  preflight made no download.
- Manifest revalidation: 20 valid records, zero audit warnings/critical findings, and zero
  exact/perceptual duplicate or leakage findings.

Intermediate findings were fixed, not suppressed: one focused test used list mutation on a tuple;
one stats helper passed a reason-valued mapping directly to `Counter.update`; and the first full Ruff
run found one 103-character line. The tuple test and Ruff finding were corrected. The stats helper was
rerun correctly and does not affect repository code.

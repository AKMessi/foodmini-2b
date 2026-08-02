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

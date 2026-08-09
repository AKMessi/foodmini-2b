# FoodMini mobile salvage — Phase 1 baseline tests

## Outcome

The complete existing CPU test suite passes after installing the repository's declared development
dependencies into the ignored local `.venv`. No production code or existing test was changed to
obtain the pass.

## Environment-as-found baseline

The first baseline commands failed before test collection because the disposable Pod had none of
the declared development tools installed:

- `python -m pytest`: `No module named pytest`
- `python -m ruff`: `No module named ruff`
- `python -m mypy`: `No module named mypy`

This is recorded as an environment/tooling gap, not a repository test failure. The lightweight
project and `dev` extras were then installed into `.venv`; no model weights or training stack were
downloaded during Phase 1.

## Final Phase 1 results

- unit/schema/dataset/inference-helper suite: **84 passed, 1 skipped** in 10.41 seconds
- skip: the optional Torch collator test because Torch is not installed inside `.venv`
- Ruff lint (`ruff check .`): **passed**
- mypy (`mypy src scripts`): **passed**, 59 source files checked
- new salvage watchdog syntax, lint, formatting and typing: **passed**
- Ruff formatting (`ruff format --check .`): **failed baseline**, 22 legacy files would be
  reformatted and 92 are already formatted

The 22 formatting failures predate salvage work. They are preserved as baseline debt rather than
mechanically rewriting unrelated project files. Newly added salvage code is formatted.

## Scope

The full CPU suite covers schema validation, manifest integrity, dataset construction, provenance,
partial supervision, evaluation metrics, teacher filtering, budget enforcement, and inference/GGUF
helper behavior. No GPU test or model inference was run in this phase.

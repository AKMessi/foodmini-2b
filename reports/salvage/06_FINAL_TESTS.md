# Final Repository Checks

Executed after the compact contract, benchmark harness, packaging, and remote-verification tooling
were added:

- `ruff check src scripts tests`: pass;
- `ruff format --check` on all salvage-touched Python files: pass (12 files formatted);
- `mypy src scripts`: pass (70 source files);
- `pytest -q`: 89 passed, 1 skipped (90 collected), no failures.

The repository-wide formatting baseline still contains unrelated legacy files that were documented
in Phase 1. They were not mechanically reformatted because that would create unrelated churn; every
file added or modified by salvage passes the formatter check.

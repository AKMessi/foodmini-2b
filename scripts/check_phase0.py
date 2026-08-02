"""Run download-free structural checks for the Phase 0 repository."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = (
    "AGENTS.md",
    "README.md",
    "pyproject.toml",
    "reports/RESEARCH_PLAN.md",
    "reports/MODEL_AUDIT.md",
    "reports/DATASET_AUDIT.md",
    "reports/DEPLOYMENT_AUDIT.md",
    "reports/PHASE_0_STATUS.md",
)


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from foodmini.validation import load_schema, validate_prediction

    failures: list[str] = []
    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            failures.append(f"missing required file: {relative}")

    schema = load_schema()
    for name in ("valid_food.json", "valid_non_food.json"):
        path = ROOT / "schemas" / "fixtures" / name
        with path.open(encoding="utf-8") as handle:
            errors = validate_prediction(json.load(handle), schema)
        failures.extend(f"{name}: {error}" for error in errors)

    if failures:
        print("\n".join(failures))
        return 1
    print("Phase 0 structural checks passed; no model or dataset was loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

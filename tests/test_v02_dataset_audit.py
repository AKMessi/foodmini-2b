import json
from pathlib import Path

import pytest

from foodmini.data.dataset_audit import load_dataset_audit

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_audit_is_structurally_valid() -> None:
    audit = load_dataset_audit(ROOT / "artifacts/v0.2/dataset_audit.json")
    assert len(audit["records"]) == 7
    assert {record["status"] for record in audit["records"]} >= {
        "RESEARCH_ONLY",
        "REQUIRES_MANUAL_LICENSE_REVIEW",
    }


def test_dataset_audit_rejects_unknown_status(tmp_path: Path) -> None:
    source = json.loads((ROOT / "artifacts/v0.2/dataset_audit.json").read_text(encoding="utf-8"))
    source["records"][0]["status"] = "MAYBE"
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid status"):
        load_dataset_audit(path)

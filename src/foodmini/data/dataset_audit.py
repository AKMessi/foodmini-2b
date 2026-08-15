"""Validation for the machine-readable v0.2 dataset-rights audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STATUSES = {
    "APPROVED",
    "APPROVED_WITH_ATTRIBUTION",
    "RESEARCH_ONLY",
    "REQUIRES_MANUAL_LICENSE_REVIEW",
    "REJECTED",
}
REQUIRED_FIELDS = {
    "id",
    "name",
    "status",
    "official_source",
    "paper",
    "size",
    "labels",
    "mass_measured",
    "nutrition_origin",
    "domain",
    "commercial_use",
    "training_use",
    "redistribution",
    "attribution",
    "download_size",
    "usefulness",
    "proposed_role",
}


def load_dataset_audit(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("records"), list):
        raise ValueError("dataset audit must contain a records array")
    seen: set[str] = set()
    for index, record in enumerate(value["records"], 1):
        if not isinstance(record, dict):
            raise ValueError(f"record {index} must be an object")
        missing = sorted(REQUIRED_FIELDS - set(record))
        extra = sorted(set(record) - REQUIRED_FIELDS)
        if missing or extra:
            raise ValueError(f"record {index}: missing={missing}, extra={extra}")
        if record["status"] not in STATUSES:
            raise ValueError(f"record {index}: invalid status {record['status']!r}")
        if record["id"] in seen:
            raise ValueError(f"record {index}: duplicate id {record['id']!r}")
        seen.add(record["id"])
        if not str(record["official_source"]).startswith("https://"):
            raise ValueError(f"record {index}: official_source must use HTTPS")
    return value

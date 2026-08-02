from __future__ import annotations

import json

import pytest

from foodmini.utils.jsonl import AppendOnlyJsonl
from foodmini.utils.provenance import collect_provenance


def test_append_only_jsonl_resumes_without_duplicate(tmp_path) -> None:
    path = tmp_path / "raw.jsonl"
    writer = AppendOnlyJsonl(path)
    assert writer.append({"example_id": "a", "raw": "one"})
    resumed = AppendOnlyJsonl(path)
    assert resumed.contains("a")
    assert not resumed.append({"example_id": "a", "raw": "one"})
    with pytest.raises(ValueError, match="immutable"):
        resumed.append({"example_id": "a", "raw": "changed"})


def test_provenance_records_required_fields(tmp_path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    config = tmp_path / "config.yaml"
    manifest.write_text("{}\n", encoding="utf-8")
    config.write_text("seed: 7\n", encoding="utf-8")
    provenance = collect_provenance(
        model_identifier="model",
        model_revision="revision",
        manifest_path=manifest,
        config_path=config,
        random_seed=7,
    )
    provenance.finish(estimated_compute_cost_usd=0.0)
    output = tmp_path / "provenance.json"
    provenance.write(output)
    value = json.loads(output.read_text(encoding="utf-8"))
    assert value["dataset_manifest_checksum"]
    assert value["configuration_checksum"]
    assert value["end_timestamp"]
    assert value["estimated_compute_cost_usd"] == 0.0

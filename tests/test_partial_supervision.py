from __future__ import annotations

import copy
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from foodmini.data.manifest import read_manifest
from foodmini.evaluation.metrics import evaluate_predictions
from foodmini.training.dataset_builder import build_smoke_supervision
from foodmini.training.formatting import (
    PRODUCTION_SYSTEM_PROMPT,
    TRAINING_PROMPTS,
    Qwen35ConversationAdapter,
)
from foodmini.training.supervision import (
    SupervisionTaskType,
    TrainingSupervisionRecord,
    exact_non_food_target,
    flatten_target_leaves,
    read_supervision_jsonl,
    semantic_field_path,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/smoke_20.jsonl"
TRAINING = ROOT / "data/training/smoke_20.jsonl"


def _records() -> list[TrainingSupervisionRecord]:
    return read_supervision_jsonl(TRAINING)


def test_all_smoke_supervision_records_validate_and_match_builder() -> None:
    records = _records()
    assert len(records) == 20
    rebuilt = build_smoke_supervision(read_manifest(MANIFEST))
    assert [item.to_dict() for item in records] == [item.to_dict() for item in rebuilt]
    counts = {
        task: sum(item.task_type == task for item in records) for task in SupervisionTaskType
    }
    assert counts == {
        SupervisionTaskType.PORTION_NUTRITION: 3,
        SupervisionTaskType.FOOD_RECOGNITION: 9,
        SupervisionTaskType.NON_FOOD: 8,
        SupervisionTaskType.FULL_FOOD_SCHEMA: 0,
        SupervisionTaskType.FULL_FOOD_V2: 0,
    }


def test_recognition_targets_contain_only_food_state_and_names() -> None:
    recognition = [
        item for item in _records() if item.task_type == SupervisionTaskType.FOOD_RECOGNITION
    ]
    assert len(recognition) == 9
    for item in recognition:
        assert set(item.grounded_target) == {"is_food", "foods"}
        assert item.supervised_fields == ("foods[].name", "is_food")
        assert all(set(food) == {"name"} for food in item.grounded_target["foods"])
        assert "foods[].estimated_mass_g" in item.unsupervised_fields
        assert "direct_nutrition_estimate.fibre_g" in item.unsupervised_fields


def test_recognition_rejects_supervised_or_serialized_mass_and_nutrition() -> None:
    item = next(
        record for record in _records() if record.task_type == SupervisionTaskType.FOOD_RECOGNITION
    )
    value = item.to_dict()
    value["grounded_target"]["foods"][0]["estimated_mass_g"] = 100
    value["supervised_fields"] = [*value["supervised_fields"], "foods[].estimated_mass_g"]
    value["field_sources"] = [
        *value["field_sources"],
        {
            "target_path": "foods[0].estimated_mass_g",
            "field_path": "foods[].estimated_mass_g",
            "source_kind": "invented",
            "source_reference": "https://example.invalid",
            "notes": "must be rejected",
        },
    ]
    with pytest.raises(ValueError, match="food_recognition|grounded_target"):
        TrainingSupervisionRecord.from_dict(value)


def test_nutrition5k_omits_fibre_ranges_and_visibility_claims() -> None:
    measured = [
        item for item in _records() if item.task_type == SupervisionTaskType.PORTION_NUTRITION
    ]
    assert len(measured) == 3
    for item in measured:
        target_text = str(item.grounded_target)
        assert "fibre_g" not in item.grounded_target["measured_nutrition"]
        assert "mass_range_g" not in target_text
        assert "visible_ingredients" not in target_text
        assert "cooking_method" not in target_text
        assert "foods[].mass_range_g" in item.unsupervised_fields
        assert "direct_nutrition_estimate.fibre_g" in item.unsupervised_fields
        assert "estimated_mass_g" in item.grounded_target["foods"][0]


def test_nonfood_targets_are_exact_and_fully_sourced() -> None:
    nonfood = [item for item in _records() if item.task_type == SupervisionTaskType.NON_FOOD]
    assert len(nonfood) == 8
    assert all(item.grounded_target == exact_non_food_target() for item in nonfood)
    assert all(not item.unsupervised_fields for item in nonfood)


def test_every_serialized_target_leaf_is_supervised_and_sourced() -> None:
    for item in _records():
        leaves = flatten_target_leaves(item.grounded_target)
        sources = {source.target_path: source for source in item.field_sources}
        for target_path in leaves:
            semantic = semantic_field_path(item.task_type, target_path)
            assert semantic in item.supervised_fields
            assert target_path in sources
            assert sources[target_path].source_reference
            assert sources[target_path].field_path == semantic


def test_missing_supervised_value_source_fails_closed() -> None:
    item = _records()[0]
    value = item.to_dict()
    value["field_sources"] = value["field_sources"][1:]
    with pytest.raises(ValueError, match="lacks a source|has no source"):
        TrainingSupervisionRecord.from_dict(value)


def test_target_value_without_supervised_declaration_fails_closed() -> None:
    item = next(
        record
        for record in _records()
        if record.task_type == SupervisionTaskType.PORTION_NUTRITION
    )
    value = item.to_dict()
    value["supervised_fields"] = [
        field
        for field in value["supervised_fields"]
        if field != "foods[].estimated_mass_g"
    ]
    with pytest.raises(ValueError, match="not declared supervised"):
        TrainingSupervisionRecord.from_dict(value)


def test_unapproved_source_kind_cannot_claim_grounded_provenance() -> None:
    item = next(
        record
        for record in _records()
        if record.task_type == SupervisionTaskType.PORTION_NUTRITION
    )
    value = item.to_dict()
    value["field_sources"][0]["source_kind"] = "fabricated"
    with pytest.raises(ValueError, match="unapproved source_kind"):
        TrainingSupervisionRecord.from_dict(value)


def test_task_prompts_and_production_prompt_are_separate() -> None:
    adapter = Qwen35ConversationAdapter()
    recognition = adapter.training_messages(
        image="image.jpg",
        task_type=SupervisionTaskType.FOOD_RECOGNITION,
        assistant_output={"is_food": True, "foods": [{"name": "chapati"}]},
    )
    production = adapter.production_messages(image="image.jpg")
    assert recognition[0]["content"][0]["text"] == TRAINING_PROMPTS[
        SupervisionTaskType.FOOD_RECOGNITION
    ]
    assert production[0]["content"][0]["text"] == PRODUCTION_SYSTEM_PROMPT
    assert "mass" not in recognition[-1]["content"][0]["text"]
    assert "complete" in production[0]["content"][0]["text"]


def test_evaluation_does_not_score_absent_labels(valid_food) -> None:
    prediction = copy.deepcopy(valid_food)
    prediction["foods"] = prediction["foods"][:1]
    prediction["foods"][0]["name"] = "chapati"
    result = evaluate_predictions(
        [
            {
                "example_id": "recognition-only",
                "expected": {"is_food": True, "foods": [{"name": "chapati"}]},
                "prediction": prediction,
            }
        ]
    )
    assert result.aggregate["food_component_f1"] == 1.0
    assert result.aggregate["portion_mass_mae_g"] is None
    assert result.aggregate["mass_range_coverage"] is None
    assert result.aggregate["ingredient_f1"] is None
    assert result.aggregate["calorie_mae"] is None
    assert result.aggregate["fibre_mae_g"] is None


def test_production_schema_is_byte_for_byte_unchanged_and_strict() -> None:
    schema = ROOT / "schemas/food_analysis.schema.json"
    digest = hashlib.sha256(schema.read_bytes()).hexdigest()
    assert digest == "c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97"
    text = schema.read_text(encoding="utf-8")
    assert '"additionalProperties": false' in text
    assert '"fibre_g"' in text


def test_controlled_checks_do_not_score_mass() -> None:
    checks = (ROOT / "data/manifests/smoke_controlled_checks.jsonl").read_text(
        encoding="utf-8"
    )
    assert '"mass_accuracy_required":true' not in checks


def test_paid_preflight_accepts_reviewed_supervision_and_paid_environment() -> None:
    import runpy

    namespace = runpy.run_path(str(ROOT / "scripts/phase2_preflight.py"))
    validate = namespace["validate_preflight"]
    environment = {
        "GPU_HOURLY_USD": "0.69",
        "MAX_COMPUTE_USD": "6.50",
        "PROTECTED_RESERVE_USD": "1.50",
        "POD_START_TIMESTAMP": datetime.now(timezone.utc).isoformat(),
        "I_UNDERSTAND_THIS_IS_PAID": "1",
    }
    old_cwd = Path.cwd()
    try:
        import os

        os.chdir(ROOT)
        report = validate(
            Path("configs/smoke_qlora.yaml"),
            require_training_dataset=True,
            require_paid_environment=True,
            environment=environment,
        )
    finally:
        os.chdir(old_cwd)
    assert report["passed"] is True
    assert report["task_counts"] == {
        "food_recognition": 9,
        "non_food": 8,
        "portion_nutrition": 3,
    }


def test_cpu_supervision_validation_has_no_model_download_path() -> None:
    preflight = (ROOT / "scripts/phase2_preflight.py").read_text(encoding="utf-8")
    builder = (ROOT / "scripts/build_training_dataset.py").read_text(encoding="utf-8")
    assert "snapshot_download" not in preflight
    assert "snapshot_download" not in builder
    assert "download_smoke_models" not in preflight
    assert "from_pretrained" not in preflight
    assert "from_pretrained" not in builder

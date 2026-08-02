from __future__ import annotations

import hashlib
import os
import runpy
from pathlib import Path

import pytest
import yaml

from foodmini.data.audit import audit_records
from foodmini.data.manifest import read_jsonl_objects, read_manifest
from foodmini.utils.budget import BudgetConfigurationError, BudgetPolicy
from foodmini.utils.hashing import dhash_image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/smoke_20.jsonl"
CHECKS = ROOT / "data/manifests/smoke_controlled_checks.jsonl"
CONFIG = ROOT / "configs/smoke_qlora.yaml"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_smoke_manifest_composition_files_hashes_and_clearance() -> None:
    records = read_manifest(MANIFEST)
    assert len(records) == 20
    assert sum(not item.is_non_food for item in records) == 12
    assert sum(item.is_non_food for item in records) == 8
    for record in records:
        assert record.local_image_path is not None
        image = ROOT / record.local_image_path
        assert image.is_file()
        assert _sha256(image) == record.sha256
        assert dhash_image(image) == record.perceptual_hash
        assert record.licence in {"CC0 1.0", "CC BY 2.0", "CC BY 4.0"}
        assert record.provenance_url.startswith("https://")
        assert record.creator.strip()
        assert record.source_revision
    report = audit_records(records)
    assert report.critical_count == 0
    assert report.warning_count == 0


def test_smoke_grounding_and_indian_coverage() -> None:
    records = read_manifest(MANIFEST)
    measured = [item for item in records if item.component_masses_g]
    assert len(measured) >= 3
    indian_terms = {"thali", "dosa", "chapati", "biryani", "idli", "gulab", "chai"}
    indian = [
        item
        for item in records
        if any(term in item.example_id.lower() for term in indian_terms)
    ]
    assert len(indian) >= 3
    recognition_only = [
        item for item in records if not item.is_non_food and not item.component_masses_g
    ]
    assert recognition_only
    assert all(item.nutrition_labels is None for item in recognition_only)
    assert all(
        label.estimated_mass_g is None
        for item in recognition_only
        for label in item.food_labels
    )


def test_controlled_checks_cover_every_nonfood_and_are_strict() -> None:
    checks = read_jsonl_objects(CHECKS)
    assert len(checks) > 8
    manifest_nonfood = {
        item.example_id for item in read_manifest(MANIFEST) if item.is_non_food
    }
    controlled_nonfood = {
        item["example_id"] for item in checks if item["is_food"] is False
    }
    assert controlled_nonfood == manifest_nonfood
    assert all(item["schema_valid_required"] for item in checks)
    assert all(item["physical_bounds_required"] for item in checks)
    assert all(item["max_catastrophic_flags"] == 0 for item in checks)


def test_paid_start_refuses_without_confirmation() -> None:
    script = (ROOT / "scripts/start_paid_smoke.sh").read_text(encoding="utf-8")
    confirmation = script.index("I_UNDERSTAND_THIS_IS_PAID")
    invocation = script.index("bash scripts/run_smoke.sh")
    download = script.find("download_smoke_models")
    assert confirmation < invocation
    assert download == -1
    assert "exit 2" in script[confirmation:invocation]


def test_paid_environment_validation_rejects_missing_or_malformed() -> None:
    with pytest.raises(BudgetConfigurationError):
        BudgetPolicy.from_environment({})
    malformed = {
        "GPU_HOURLY_USD": "secretly-not-a-number",
        "MAX_COMPUTE_USD": "6.50",
        "PROTECTED_RESERVE_USD": "1.50",
        "POD_START_TIMESTAMP": "2026-08-02T00:00:00Z",
    }
    with pytest.raises(BudgetConfigurationError):
        BudgetPolicy.from_environment(malformed)


def test_setup_is_idempotent_and_hides_secrets() -> None:
    script = (ROOT / "scripts/setup_runpod.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in script
    assert "requirements-${lock_hash}.done" in script
    assert 'if [[ "$MODE" == "install" && ! -f "$stamp" ]]' in script
    assert "HF_TOKEN: set (value intentionally hidden)" in script
    assert "echo \"$HF_TOKEN\"" not in script


def test_runpod_lock_uses_driver_550_compatible_cuda_runtime() -> None:
    requirements = (ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
    assert "--extra-index-url https://download.pytorch.org/whl/cu124" in requirements
    assert "torch==2.6.0+cu124" in requirements
    assert "torchvision==0.21.0+cu124" in requirements
    assert "triton==3.2.0" in requirements
    assert "sympy==1.13.1" in requirements
    assert "torch==2.13.0" not in requirements


def test_pinned_student_and_teacher_disabled_by_default() -> None:
    namespace = runpy.run_path(str(ROOT / "scripts/download_smoke_models.py"))
    assert namespace["STUDENT_ID"] == "Qwen/Qwen3.5-2B"
    assert namespace["STUDENT_REVISION"] == (
        "15852e8c16360a2fea060d615a32b45270f8a8fc"
    )
    source = (ROOT / "scripts/download_smoke_models.py").read_text(encoding="utf-8")
    assert 'parser.add_argument(\n        "--include-teacher"' in source
    assert "action=\"store_true\"" in source
    assert "I_UNDERSTAND_TEACHER_IS_NOT_PART_OF_INITIAL_SMOKE" in source
    required = namespace["REQUIRED_STUDENT_FILES"]
    assert "model.safetensors.index.json" in required
    assert "generation_config.json" not in required
    assert 'snapshot.glob("model.safetensors-*-of-*.safetensors")' in source


def test_smoke_bounds_and_no_production_continuation() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert config["training"]["max_steps_cap"] <= 60
    assert config["data"]["max_train_examples"] == 20
    assert config["production_training_enabled"] is False
    assert config["training"]["auto_continue_to_full_training"] is False
    assert config["training"]["push_to_hub"] is False
    assert config["training"]["overfit_debug"]["enabled"] is True
    assert 2 <= config["training"]["overfit_debug"]["examples"] <= 4
    orchestrator = (ROOT / "scripts/run_smoke.sh").read_text(encoding="utf-8")
    assert "train_gold" not in orchestrator
    assert "train_distilled" not in orchestrator
    assert "production training was started" in orchestrator


def test_backup_excludes_base_cache_and_never_uploads() -> None:
    script = (ROOT / "scripts/backup_checkpoints.sh").read_text(encoding="utf-8")
    assert "--include='/artifacts/'" in script
    assert "--include='/artifacts/**/'" in script
    assert 'latest_checkpoint="$(find "$SOURCE_DIR/artifacts"' in script
    assert "Complete latest checkpoint included" in script
    assert "--exclude='/**/models--*/***'" in script
    assert "--exclude='/**/model.safetensors'" in script
    assert "--include-base-cache" in script
    assert not any(command in script for command in ("aws s3", "huggingface-cli upload", "scp "))


def test_runpod_plan_commands_match_scripts() -> None:
    plan = (ROOT / "reports/RUNPOD_EXECUTION_PLAN.md").read_text(encoding="utf-8")
    assert "bash scripts/setup_runpod.sh" in plan
    assert "bash scripts/start_paid_smoke.sh" in plan
    assert "bash scripts/backup_checkpoints.sh" in plan
    assert 'export HF_TOKEN="..."' in plan
    assert 'export GPU_HOURLY_USD="..."' in plan
    assert "Food-R1 must not be downloaded" in plan


def test_phase2_cpu_and_training_data_preflight_passes() -> None:
    namespace = runpy.run_path(str(ROOT / "scripts/phase2_preflight.py"))
    validate = namespace["validate_preflight"]
    old_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        local = validate(CONFIG.relative_to(ROOT), require_training_dataset=False)
        paid = validate(CONFIG.relative_to(ROOT), require_training_dataset=True)
    finally:
        os.chdir(old_cwd)
    assert local["passed"] is True
    assert paid["passed"] is True
    assert paid["task_counts"] == {
        "food_recognition": 9,
        "non_food": 8,
        "portion_nutrition": 3,
    }

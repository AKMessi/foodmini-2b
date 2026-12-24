"""End-to-end CPU tests for FoodMini v2 visibility, dataset builder, GRPO rewards, metrics, and notebooks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from foodmini.data.manifest import read_manifest
from foodmini.data.visibility import (
    VisibilityClass,
    classify_visibility,
    validate_commercial_training_sources,
)
from foodmini.evaluation.conformal import fit_log_residual_conformal, fit_mondrian_conformal
from foodmini.evaluation.metrics_v2 import evaluate_v2_predictions
from foodmini.nutrition.linker import UsdaEntityLinker
from foodmini.training.formatting import serialize_canonical_json
from foodmini.training.rewards import compute_v2_reward
from scripts.build_v2_dataset import build_v2_sft_records, build_v2_target_from_record
from scripts.prepare_nutrition5k_v2 import estimate_volume_cm3_from_depth

ROOT = Path(__file__).resolve().parents[1]


def test_visibility_taxonomy_and_commercial_license_firewall() -> None:
    assert classify_visibility("plate only") == VisibilityClass.QUARANTINE
    assert classify_visibility("deprecated") == VisibilityClass.QUARANTINE
    assert classify_visibility("olive oil") == VisibilityClass.NOT_VISIBLE
    assert classify_visibility("salt") == VisibilityClass.NOT_VISIBLE
    assert classify_visibility("parsley", mass_g=1.0) == VisibilityClass.NOT_VISIBLE
    assert classify_visibility("parsley", mass_g=5.0) == VisibilityClass.PARTIALLY_VISIBLE
    assert classify_visibility("broccoli", mass_g=45.0) == VisibilityClass.VISIBLE

    assert validate_commercial_training_sources(["Nutrition5k", "Wikimedia Commons"]) == []
    blocked = validate_commercial_training_sources(
        ["Nutrition5k", "MM-Food-100K", "Khana", "FoodSeg103", "MetaFood3D"]
    )
    assert len(blocked) == 4


def test_depth_volume_estimator_recovers_positive_metric_volume(tmp_path: Path) -> None:
    # Synthetic 64x48 16-bit RealSense depth image: table at 0.38 m (3800), food mound at 0.34 m (3400)
    img = Image.new("I;16", (64, 48), color=3800)
    for y in range(16, 32):
        for x in range(20, 44):
            img.putpixel((x, y), 3400)  # 4.0 cm tall above table
    depth_path = tmp_path / "depth_raw.png"
    img.save(depth_path)
    vol = estimate_volume_cm3_from_depth(depth_path)
    assert vol is not None
    # 24x16 patch on 64x48 at 0.38m table distance is ~15x15cm x 4cm tall ~= 900 cm^3
    assert 600.0 <= vol <= 1200.0


def test_v2_dataset_builder_round_trip_on_frozen_v01_manifests() -> None:
    train_all = read_manifest(ROOT / "data/manifests/frozen_v0_1/principal_train.jsonl")
    foods = [r for r in train_all if not r.is_non_food][:60]
    non_foods = [r for r in train_all if r.is_non_food][:20]
    fake_vols = {r.example_id: 210.5 for r in foods[:20]}

    rows, summary = build_v2_sft_records(
        foods, non_foods, geometry_volumes_cm3=fake_vols, seed=42, context_dropout=0.5
    )
    assert summary["round_trip_valid_rate"] == 1.0
    # Dirty/invisible-only plates are quarantined cleanly; rest + dense boosts are present
    assert summary["total_rows"] >= 60
    assert summary["task_counts"]["hard_non_food_v2"] > 0
    # Verify invisible seasonings never leak into visible-only v2 food targets
    for row in rows:
        if row["target"]["is_food"]:
            names = {f["name"].lower() for f in row["target"]["foods"]}
            assert "salt" not in names
            assert "olive oil" not in names
            assert "deprecated" not in names
            assert "plate only" not in names
            raw = row["canonical_json"]
            assert raw.index('"is_food"') < raw.index('"ambiguity"') < raw.index('"foods"')
            assert raw.index('"name"') < raw.index('"mass_bucket"') < raw.index('"estimated_mass_g"')


def test_v2_dataset_builder_rejects_blocked_non_commercial_source() -> None:
    rec = read_manifest(ROOT / "data/manifests/frozen_v0_1/principal_train.jsonl")[0]
    bad = rec.to_dict()
    bad["source_dataset"] = "MM-Food-100K"
    from foodmini.data.models import ExampleRecord

    with pytest.raises(ValueError, match="commercial license firewall"):
        build_v2_sft_records([ExampleRecord.from_dict(bad)], [])


def test_grpo_rewards_enforce_format_safety_and_anti_hacking() -> None:
    linker = UsdaEntityLinker.from_json(ROOT / "data/usda_foundation_2026_04_reference.json")
    expected_food = {
        "is_food": True,
        "foods": [
            {"name": "broccoli", "estimated_mass_g": 50},
            {"name": "olive oil", "estimated_mass_g": 2},
        ],
        "measured_total_mass_g": 52,
        "direct_nutrition_estimate": {"calories_kcal": 35.0},
    }
    good = serialize_canonical_json(
        {
            "is_food": True,
            "ambiguity": "clear",
            "foods": [{"name": "broccoli", "mass_bucket": "31-60g", "estimated_mass_g": 48}],
        }
    )
    spam_hidden = serialize_canonical_json(
        {
            "is_food": True,
            "ambiguity": "clear",
            "foods": [
                {"name": "broccoli", "mass_bucket": "31-60g", "estimated_mass_g": 48},
                {"name": "olive oil", "mass_bucket": "1-5g", "estimated_mass_g": 2},
                {"name": "salt", "mass_bucket": "1-5g", "estimated_mass_g": 1},
                {"name": "pepper", "mass_bucket": "1-5g", "estimated_mass_g": 1},
                {"name": "vinegar", "mass_bucket": "1-5g", "estimated_mass_g": 2},
            ],
        }
    )
    bad_json = '{"is_food": true, "foods": []}'

    r_good = compute_v2_reward(good, expected_food, linker=linker)
    r_spam = compute_v2_reward(spam_hidden, expected_food, linker=linker)
    r_invalid = compute_v2_reward(bad_json, expected_food, linker=linker)

    assert r_good.valid_v2 and r_good.total > r_spam.total
    assert r_spam.penalties > 0.0
    assert not r_invalid.valid_v2 and r_invalid.total == -1.0

    # Non-food safety is weighted heavily (2x)
    expected_nf = {"is_food": False, "foods": []}
    nf_ok = serialize_canonical_json({"is_food": False, "ambiguity": "clear", "foods": []})
    r_nf_ok = compute_v2_reward(nf_ok, expected_nf)
    r_nf_halluc = compute_v2_reward(good, expected_nf)
    assert r_nf_ok.total >= 2.0
    assert r_nf_halluc.total <= -2.0


def test_metrics_v2_scores_visible_f1_conformal_and_usda_db() -> None:
    linker = UsdaEntityLinker.from_json(ROOT / "data/usda_foundation_2026_04_reference.json")
    cal_p = [40.0, 50.0, 60.0, 80.0, 100.0, 120.0, 150.0, 200.0, 30.0, 90.0]
    cal_t = [44.0, 48.0, 65.0, 74.0, 108.0, 112.0, 160.0, 190.0, 33.0, 85.0]
    log_cal = fit_log_residual_conformal(cal_p, cal_t, alpha=0.1)
    mondrian_cal = fit_mondrian_conformal(cal_p, cal_t, ["31-60g"] * 10, alpha=0.1)

    records = [
        {
            "example_id": "food-1",
            "expected": {
                "is_food": True,
                "foods": [
                    {"name": "broccoli", "estimated_mass_g": 50},
                    {"name": "salt", "estimated_mass_g": 1},
                ],
                "measured_total_mass_g": 51,
                "direct_nutrition_estimate": {"calories_kcal": 20.0, "protein_g": 1.4, "carbohydrates_g": 3.3, "fat_g": 0.2},
            },
            "raw_text": serialize_canonical_json(
                {
                    "is_food": True,
                    "ambiguity": "clear",
                    "foods": [{"name": "broccoli", "mass_bucket": "31-60g", "estimated_mass_g": 48}],
                }
            ),
            "latency_seconds": 0.65,
        },
        {
            "example_id": "nonfood-1",
            "expected": {"is_food": False, "foods": []},
            "raw_text": serialize_canonical_json({"is_food": False, "ambiguity": "clear", "foods": []}),
            "latency_seconds": 0.35,
        },
    ]
    res = evaluate_v2_predictions(
        records,
        linker=linker,
        log_calibration=log_cal,
        mondrian_calibration=mondrian_cal,
        train_component_masses=[20.0, 50.0, 100.0],
    )
    assert res.aggregate["schema_v2_valid_rate"] == 1.0
    assert res.aggregate["balanced_accuracy"] == 1.0
    assert res.aggregate["false_food_rate"] == 0.0
    assert res.aggregate["visible_f1"] == 1.0
    assert res.aggregate["hidden_seasoning_hallucination_rate"] == 0.0
    assert res.aggregate["visible_mass_mae_g"] == 2.0
    assert res.aggregate["db_component_link_coverage"] == 1.0
    assert res.aggregate["log_conformal_90_coverage"] == 1.0


def test_all_six_colab_notebooks_are_valid_nbformat() -> None:
    nb_dir = ROOT / "notebooks" / "colab"
    expected = [
        "00_hydrate_data.ipynb",
        "01_parity_and_baselines.ipynb",
        "02_smoke_20_v2.ipynb",
        "03_sft_vision_ablation.ipynb",
        "04_grpo_rlvr.ipynb",
        "05_quant_imatrix_soak_eval.ipynb",
    ]
    for name in expected:
        nb = json.loads((nb_dir / name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 4
        # Ensure zero hardcoded HF access tokens anywhere in notebooks
        import re

        text = (nb_dir / name).read_text(encoding="utf-8")
        assert re.search(r"hf_[A-Za-z0-9]{20,}", text) is None

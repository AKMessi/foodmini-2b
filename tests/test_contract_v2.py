"""Tests for Contract v2, canonical key order, conformal fixes, stats, and vision LoRA."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from foodmini.evaluation.calibration import (
    MASS_BUCKETS,
    V2_MASS_BUCKETS,
    bucket_labels,
    v2_estimate_within_bucket,
    v2_mass_to_bucket,
)
from foodmini.evaluation.conformal import (
    CalibrationError,
    fit_absolute_residual_interval,
    fit_log_residual_conformal,
    fit_mondrian_conformal,
    interval_for_prediction,
    log_empirical_coverage,
    log_interval_for_prediction,
    mondrian_empirical_coverage,
)
from foodmini.evaluation.stats import (
    constant_predictor_baselines,
    mcnemar_exact_pvalue,
    mode_collapse_diagnostics,
    paired_bootstrap_ci,
    wilcoxon_signed_rank_pvalue,
)
from foodmini.training.formatting import (
    FormatTaxMode,
    OptionalContext,
    Qwen35ConversationAdapter,
    serialize_canonical_json,
)
from foodmini.training.module_discovery import discover_lora_targets
from foodmini.validation import (
    load_app_schema_v2,
    load_schema_v2,
    validate_prediction_v2,
)
from scripts.validate_mobile_output import validate_mobile_output

ROOT = Path(__file__).resolve().parents[1]


def test_v1_schema_remains_byte_identical() -> None:
    raw = (ROOT / "schemas/food_analysis.schema.json").read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == "c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97"


def test_v2_and_training_schemas_are_valid_and_identical_structure() -> None:
    prod = load_schema_v2()
    train = json.loads((ROOT / "schemas/training/full_food_v2.schema.json").read_text(encoding="utf-8"))
    app = load_app_schema_v2()
    Draft202012Validator.check_schema(prod)
    Draft202012Validator.check_schema(train)
    Draft202012Validator.check_schema(app)
    assert prod["oneOf"] == train["oneOf"]
    assert prod["$defs"] == train["$defs"]
    assert prod["$defs"]["mass_bucket"]["enum"] == list(bucket_labels(buckets=V2_MASS_BUCKETS))


def test_canonical_serialization_preserves_cognitive_key_order() -> None:
    payload = {
        "foods": [
            {"estimated_mass_g": 115, "name": "steak", "mass_bucket": "61-120g"},
            {"estimated_mass_g": 45, "mass_bucket": "31-60g", "name": "broccoli", "cooking_method": "steamed"},
        ],
        "ambiguity": "clear",
        "is_food": True,
    }
    raw = serialize_canonical_json(payload)
    assert raw.index('"is_food"') < raw.index('"ambiguity"') < raw.index('"foods"')
    assert raw.index('"name":"steak"') < raw.index('"mass_bucket":"61-120g"') < raw.index('"estimated_mass_g":115')
    assert validate_prediction_v2(raw) == []


def test_v2_validator_rejects_duplicates_and_bucket_mismatch() -> None:
    dup_key = '{"is_food":true,"ambiguity":"clear","foods":[{"name":"rice","mass_bucket":"61-120g","estimated_mass_g":100}],"is_food":true}'
    assert any("duplicate JSON key" in err for err in validate_prediction_v2(dup_key))

    dup_food = {
        "is_food": True,
        "ambiguity": "clear",
        "foods": [
            {"name": "Carrot", "mass_bucket": "31-60g", "estimated_mass_g": 40},
            {"name": "carrot!", "mass_bucket": "31-60g", "estimated_mass_g": 50},
        ],
    }
    assert any("duplicate food component" in err for err in validate_prediction_v2(dup_food))

    bad_bucket = {
        "is_food": True,
        "ambiguity": "clear",
        "foods": [{"name": "rice", "mass_bucket": "1-5g", "estimated_mass_g": 100}],
    }
    assert any("lies outside mass_bucket" in err for err in validate_prediction_v2(bad_bucket))

    non_food = {"is_food": False, "ambiguity": "clear", "foods": []}
    assert validate_prediction_v2(non_food) == []


def test_mobile_v1_validator_rejects_duplicate_foods_and_duplicate_keys() -> None:
    dup_foods = {
        "is_food": True,
        "foods": [{"name": "carrot", "mass_g": 10}, {"name": "carrot", "mass_g": 10}],
    }
    res = validate_mobile_output(dup_foods)
    assert not res.semantic_valid
    assert any("duplicates" in err for err in res.errors)

    dup_key = '{"is_food":true,"foods":[{"name":"carrot","mass_g":10}],"is_food":true}'
    res2 = validate_mobile_output(dup_key)
    assert not res2.json_valid


def test_v2_prompt_is_unified_for_train_and_inference_with_optional_context() -> None:
    adapter = Qwen35ConversationAdapter()
    ctx = OptionalContext(meal_slot="lunch", plate_volume_cm3=245.5)
    target = {
        "is_food": True,
        "ambiguity": "clear",
        "foods": [{"name": "broccoli", "mass_bucket": "31-60g", "estimated_mass_g": 45}],
    }
    train_msgs = adapter.v2_messages(image="a.png", assistant_output=target, context=ctx)
    infer_msgs = adapter.v2_messages(image="a.png", assistant_output=None, context=ctx)
    assert train_msgs[:2] == infer_msgs
    assert "lidar_estimated_volume_cm3: 245.5" in infer_msgs[1]["content"][1]["text"]

    analysis_msgs = adapter.v2_messages(
        image="a.png",
        assistant_output=target,
        mode=FormatTaxMode.ANALYSIS_THEN_JSON,
        analysis_text="Small portion of steamed broccoli.",
    )
    assert "<analysis>Small portion of steamed broccoli.</analysis>" in analysis_msgs[2]["content"][0]["text"]


def test_calibration_open_ended_bucket_representative_is_inside_bucket() -> None:
    assert MASS_BUCKETS[-1].representative_g >= MASS_BUCKETS[-1].minimum_g
    assert MASS_BUCKETS[-1].label == "gt_600g"
    assert V2_MASS_BUCKETS[-1].representative_g >= V2_MASS_BUCKETS[-1].minimum_g
    assert V2_MASS_BUCKETS[-1].label == "gt_500g"
    assert v2_mass_to_bucket(0.3).label == "1-5g"
    assert v2_estimate_within_bucket(45, "31-60g")
    assert not v2_estimate_within_bucket(100, "31-60g")


def test_conformal_minimum_width_bug_is_fixed_and_log_mondrian_cover() -> None:
    cal = fit_absolute_residual_interval([1.0] * 20, alpha=0.1, minimum_width_g=10)
    assert cal.effective_half_width_g == 10.0
    interval = interval_for_prediction(50.0, cal)
    assert (interval.minimum_g, interval.maximum_g) == (40, 60)

    with pytest.raises(CalibrationError, match="minimum 9"):
        fit_absolute_residual_interval([1.0] * 5, alpha=0.1)

    rng = random.Random(20260802)
    cal_preds = [rng.uniform(5, 300) for _ in range(400)]
    cal_truths = [max(1.0, p * math.exp(rng.gauss(0, 0.25))) for p in cal_preds]
    eval_preds = [rng.uniform(5, 300) for _ in range(400)]
    eval_truths = [max(1.0, p * math.exp(rng.gauss(0, 0.25))) for p in eval_preds]

    log_cal = fit_log_residual_conformal(cal_preds, cal_truths, alpha=0.1)
    cov = log_empirical_coverage(eval_preds, eval_truths, log_cal)
    assert 0.85 <= cov <= 0.95
    # Multiplicative scaling: small item interval is much narrower than large item interval
    small = log_interval_for_prediction(10.0, log_cal)
    large = log_interval_for_prediction(250.0, log_cal)
    assert (small.maximum_g - small.minimum_g) < (large.maximum_g - large.minimum_g)

    cal_strata = [v2_mass_to_bucket(p).label for p in cal_preds]
    eval_strata = [v2_mass_to_bucket(p).label for p in eval_preds]
    mondrian = fit_mondrian_conformal(cal_preds, cal_truths, cal_strata, alpha=0.1)
    m_cov = mondrian_empirical_coverage(eval_preds, eval_truths, eval_strata, mondrian)
    assert 0.84 <= m_cov["overall"] <= 0.96


def test_stats_helpers_detect_collapse_and_significance() -> None:
    diag = mode_collapse_diagnostics([109] * 80 + [100] * 20)
    assert diag["max_single_value_share"] == 0.8
    ci = paired_bootstrap_ci([10.0] * 30, [20.0] * 30, n_resamples=200)
    assert ci.point_estimate == -10.0
    assert ci.upper < 0.0
    assert wilcoxon_signed_rank_pvalue([1.0] * 25, [5.0] * 25) < 0.01
    assert mcnemar_exact_pvalue([True] * 20, [False] * 20) < 0.001
    baselines = constant_predictor_baselines(
        [10.0, 20.0, 100.0], [("a", 15.0), ("b", 95.0)], train_by_name={"a": [12.0], "b": [100.0]}
    )
    assert baselines["per_name_median_mae_g"] is not None
    assert baselines["per_name_median_mae_g"] < baselines["global_median_mae_g"]  # type: ignore[operator]


def test_module_discovery_supports_projector_and_top_k_vision() -> None:
    class Linear:
        in_features = 4
        out_features = 4
        weight = object()

    class MockMultimodal:
        def named_modules(self):
            return [
                ("model.visual.blocks.0.attn.qkv", Linear()),
                ("model.visual.blocks.1.attn.qkv", Linear()),
                ("model.visual.blocks.2.attn.qkv", Linear()),
                ("model.visual.merger.linear_fc1", Linear()),
                ("model.language_model.layers.0.q_proj", Linear()),
                ("lm_head", Linear()),
            ]

    report = discover_lora_targets(
        MockMultimodal(), include_projector=True, vision_top_k_blocks=1
    )
    assert "model.visual.merger.linear_fc1" in report.selected_projector_targets
    assert report.selected_vision_targets == ("model.visual.blocks.2.attn.qkv",)
    assert "model.visual.blocks.0.attn.qkv" in report.excluded_vision
    assert "model.language_model.layers.0.q_proj" in report.selected_targets

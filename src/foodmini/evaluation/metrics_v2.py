"""Visibility-aware, calibrated, system-level evaluation engine for FoodMini v2."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from foodmini.data.visibility import VisibilityClass, classify_visibility
from foodmini.evaluation.calibration import V2_MASS_BUCKETS, label_to_bucket_index, v2_mass_to_bucket
from foodmini.evaluation.conformal import (
    LogConformalCalibration,
    MondrianConformalCalibration,
    log_interval_for_prediction,
    mondrian_interval_for_prediction,
)
from foodmini.evaluation.stats import (
    constant_predictor_baselines,
    mode_collapse_diagnostics,
    paired_bootstrap_ci,
)
from foodmini.nutrition.grounding import normalize_name
from foodmini.nutrition.linker import UsdaEntityLinker, enrich_v2_prediction
from foodmini.validation import validate_prediction_v2


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


@dataclass(frozen=True)
class EvaluationV2Result:
    aggregate: dict[str, Any]
    per_example: tuple[dict[str, Any], ...]
    gates: dict[str, dict[str, Any]]


def evaluate_v2_predictions(
    records: Iterable[dict[str, Any]],
    *,
    linker: UsdaEntityLinker | None = None,
    log_calibration: LogConformalCalibration | None = None,
    mondrian_calibration: MondrianConformalCalibration | None = None,
    train_component_masses: Sequence[float] | None = None,
    train_masses_by_name: dict[str, list[float]] | None = None,
    lidar_mode: bool = False,
) -> EvaluationV2Result:
    items = list(records)
    if not items:
        raise ValueError("evaluate_v2_predictions requires at least one record")

    total = len(items)
    json_valid = schema_valid = catastrophic = 0
    food_total = food_correct = nonfood_total = nonfood_correct = false_food = 0

    vis_tp = vis_fp = vis_fn = 0
    hidden_pred_count = 0
    total_pred_components = 0
    total_gt_visible = 0

    matched_mass_abs: list[float] = []
    matched_mass_pct: list[float] = []
    matched_mass_log: list[float] = []
    matched_eval_pairs: list[tuple[str, float]] = []
    predicted_all_masses: list[float] = []
    bucket_exact = bucket_within1 = bucket_scored = 0

    plate_mass_abs: list[float] = []
    plate_mass_pct: list[float] = []

    log_hits: list[float] = []
    log_widths: list[float] = []
    mondrian_hits: list[float] = []
    mondrian_widths: list[float] = []

    db_comp_linked = db_comp_total = 0
    db_mass_linked = db_mass_total = 0.0
    db_cal_abs: list[float] = []
    db_cal_within20: list[float] = []
    db_prot_abs: list[float] = []
    db_carb_abs: list[float] = []
    db_fat_abs: list[float] = []
    latencies: list[float] = []
    per_example: list[dict[str, Any]] = []

    for item in items:
        expected = item["expected"]
        raw_text = item.get("raw_text")
        pred_obj = item.get("prediction")
        if raw_text is not None:
            errors = validate_prediction_v2(raw_text)
            if not errors:
                pred_obj = json.loads(raw_text)
        elif isinstance(pred_obj, dict):
            errors = validate_prediction_v2(pred_obj)
        else:
            errors = ["json: missing prediction"]

        is_json = not any(err.startswith("json:") for err in errors)
        is_valid = len(errors) == 0 and isinstance(pred_obj, dict)
        json_valid += int(is_json)
        schema_valid += int(is_valid)

        expected_is_food = bool(expected.get("is_food"))
        pred_is_food = pred_obj.get("is_food") if is_valid and isinstance(pred_obj, dict) else None
        is_catastrophic = (not is_valid) or (expected_is_food != pred_is_food)
        catastrophic += int(is_catastrophic)

        if expected_is_food:
            food_total += 1
            food_correct += int(pred_is_food is True)
        else:
            nonfood_total += 1
            nonfood_correct += int(pred_is_food is False)
            false_food += int(pred_is_food is True)

        pred_foods = pred_obj.get("foods", []) if is_valid and isinstance(pred_obj, dict) else []
        pred_by_norm: dict[str, dict[str, Any]] = {}
        for food in pred_foods:
            norm = normalize_name(str(food["name"]))
            pred_by_norm[norm] = food
            total_pred_components += 1
            predicted_all_masses.append(float(food["estimated_mass_g"]))
            if classify_visibility(str(food["name"])) == VisibilityClass.NOT_VISIBLE:
                hidden_pred_count += 1

        # Layer 1: Visible-only ground truth vs predictions
        gt_visible: dict[str, float] = {}
        gt_all_mass = 0.0
        for food in expected.get("foods", []):
            name = str(food["name"])
            mass = float(food.get("estimated_mass_g", 0.0))
            vis = classify_visibility(name, mass_g=mass)
            if vis == VisibilityClass.QUARANTINE:
                continue
            gt_all_mass += mass
            if vis == VisibilityClass.VISIBLE:
                norm = normalize_name(name)
                gt_visible[norm] = gt_visible.get(norm, 0.0) + mass

        if expected_is_food:
            total_gt_visible += len(gt_visible)
            gt_names = set(gt_visible)
            pred_names = set(pred_by_norm)
            vis_tp += len(gt_names & pred_names)
            vis_fp += len(pred_names - gt_names)
            vis_fn += len(gt_names - pred_names)

            for norm_name in sorted(gt_names & pred_names):
                truth = gt_visible[norm_name]
                pred_food = pred_by_norm[norm_name]
                est = float(pred_food["estimated_mass_g"])
                matched_mass_abs.append(abs(est - truth))
                matched_eval_pairs.append((norm_name, truth))
                if truth > 0:
                    matched_mass_pct.append(abs(est - truth) / truth * 100.0)
                matched_mass_log.append(abs(math.log(est + 5.0) - math.log(truth + 5.0)))

                gt_bucket_idx = v2_mass_to_bucket(truth).index
                pred_bucket_idx = label_to_bucket_index(
                    str(pred_food["mass_bucket"]), buckets=V2_MASS_BUCKETS
                )
                bucket_scored += 1
                bucket_exact += int(pred_bucket_idx == gt_bucket_idx)
                bucket_within1 += int(abs(pred_bucket_idx - gt_bucket_idx) <= 1)

                if log_calibration is not None:
                    ci = log_interval_for_prediction(est, log_calibration)
                    log_hits.append(float(ci.minimum_g <= truth <= ci.maximum_g))
                    log_widths.append(float(ci.maximum_g - ci.minimum_g))
                if mondrian_calibration is not None:
                    mci = mondrian_interval_for_prediction(
                        est, str(pred_food["mass_bucket"]), mondrian_calibration
                    )
                    mondrian_hits.append(float(mci.minimum_g <= truth <= mci.maximum_g))
                    mondrian_widths.append(float(mci.maximum_g - mci.minimum_g))

            # Whole-plate total mass (comparable to Nutrition5k & Food-R1)
            gt_total = float(expected.get("measured_total_mass_g") or gt_all_mass)
            if gt_total > 0 and is_valid:
                pred_total = sum(float(f["estimated_mass_g"]) for f in pred_foods)
                plate_mass_abs.append(abs(pred_total - gt_total))
                plate_mass_pct.append(abs(pred_total - gt_total) / gt_total * 100.0)

            # Layer 5: End-to-end deterministic USDA DB system evaluation
            if linker is not None and is_valid and isinstance(pred_obj, dict) and pred_is_food:
                enriched = enrich_v2_prediction(
                    pred_obj,
                    linker,
                    conformal_calibration=mondrian_calibration or log_calibration,
                )
                for ef in enriched["foods"]:
                    db_comp_total += 1
                    db_mass_total += float(ef["estimated_mass_g"])
                    if ef["nutrition_link"] is not None:
                        db_comp_linked += 1
                        db_mass_linked += float(ef["estimated_mass_g"])
                gt_nut = expected.get("direct_nutrition_estimate")
                sys_nut = (enriched.get("nutrition_summary") or {}).get("totals")
                if isinstance(gt_nut, dict) and isinstance(sys_nut, dict):
                    if gt_nut.get("calories_kcal") is not None:
                        gt_cal = float(gt_nut["calories_kcal"])
                        est_cal = float(sys_nut["calories_kcal"])
                        db_cal_abs.append(abs(est_cal - gt_cal))
                        if gt_cal > 0:
                            db_cal_within20.append(float(abs(est_cal - gt_cal) / gt_cal <= 0.20))
                    for key, bucket_list in (
                        ("protein_g", db_prot_abs),
                        ("carbohydrates_g", db_carb_abs),
                        ("fat_g", db_fat_abs),
                    ):
                        if gt_nut.get(key) is not None and sys_nut.get(key) is not None:
                            bucket_list.append(abs(float(sys_nut[key]) - float(gt_nut[key])))

        if item.get("latency_seconds") is not None:
            latencies.append(float(item["latency_seconds"]))

        per_example.append(
            {
                "example_id": item["example_id"],
                "schema_v2_valid": is_valid,
                "errors": errors,
                "expected_is_food": expected_is_food,
                "predicted_is_food": pred_is_food,
                "catastrophic": is_catastrophic,
            }
        )

    vis_p, vis_r, vis_f1 = _prf(vis_tp, vis_fp, vis_fn)
    food_acc = food_correct / food_total if food_total else None
    nonfood_acc = nonfood_correct / nonfood_total if nonfood_total else None
    balanced_acc = (
        round((food_acc + nonfood_acc) / 2.0, 4)
        if (food_acc is not None and nonfood_acc is not None)
        else None
    )
    false_food_rate = round(false_food / nonfood_total, 4) if nonfood_total else None
    hidden_halluc_rate = (
        round(hidden_pred_count / total_pred_components, 4) if total_pred_components else 0.0
    )

    baselines = (
        constant_predictor_baselines(
            train_component_masses, matched_eval_pairs, train_by_name=train_masses_by_name
        )
        if train_component_masses
        else None
    )
    mass_ci = (
        paired_bootstrap_ci(matched_mass_abs, n_resamples=500).__dict__
        if len(matched_mass_abs) >= 5
        else None
    )
    plate_ci = (
        paired_bootstrap_ci(plate_mass_abs, n_resamples=500).__dict__
        if len(plate_mass_abs) >= 5
        else None
    )

    aggregate: dict[str, Any] = {
        "example_count": total,
        "json_valid_rate": round(json_valid / total, 4),
        "schema_v2_valid_rate": round(schema_valid / total, 4),
        "catastrophic_rate": round(catastrophic / total, 4),
        "food_acceptance_rate": round(food_acc, 4) if food_acc is not None else None,
        "non_food_rejection_rate": round(nonfood_acc, 4) if nonfood_acc is not None else None,
        "balanced_accuracy": balanced_acc,
        "false_food_rate": false_food_rate,
        "visible_precision": vis_p,
        "visible_recall": vis_r,
        "visible_f1": vis_f1,
        "hidden_seasoning_hallucination_rate": hidden_halluc_rate,
        "visible_matched_component_count": len(matched_mass_abs),
        "visible_gt_component_count": total_gt_visible,
        "visible_mass_mae_g": _mean(matched_mass_abs),
        "visible_mass_mae_ci95": mass_ci,
        "visible_mass_mape_percent": _mean(matched_mass_pct),
        "visible_mass_log_mae": _mean(matched_mass_log),
        "mass_bucket_exact_accuracy": (
            round(bucket_exact / bucket_scored, 4) if bucket_scored else None
        ),
        "mass_bucket_within1_accuracy": (
            round(bucket_within1 / bucket_scored, 4) if bucket_scored else None
        ),
        "whole_plate_mass_mae_g": _mean(plate_mass_abs),
        "whole_plate_mass_mae_ci95": plate_ci,
        "whole_plate_mass_mape_percent": _mean(plate_mass_pct),
        "mode_collapse": mode_collapse_diagnostics(predicted_all_masses),
        "constant_baselines": baselines,
        "log_conformal_90_coverage": _mean(log_hits),
        "log_conformal_mean_width_g": _mean(log_widths),
        "mondrian_conformal_90_coverage": _mean(mondrian_hits),
        "mondrian_conformal_mean_width_g": _mean(mondrian_widths),
        "db_component_link_coverage": (
            round(db_comp_linked / db_comp_total, 4) if db_comp_total else None
        ),
        "db_mass_link_coverage": (
            round(db_mass_linked / db_mass_total, 4) if db_mass_total else None
        ),
        "db_calorie_mae_kcal": _mean(db_cal_abs),
        "db_calorie_within_20pct_rate": _mean(db_cal_within20),
        "db_protein_mae_g": _mean(db_prot_abs),
        "db_carb_mae_g": _mean(db_carb_abs),
        "db_fat_mae_g": _mean(db_fat_abs),
        "mean_latency_seconds": _mean(latencies),
        "p95_latency_seconds": (
            round(sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1], 4) if latencies else None
        ),
    }

    # Objective pre-frozen production release gates
    mass_gate = 19.0 if lidar_mode else 25.0
    plate_gate = 28.0 if lidar_mode else 38.0
    cal_gate = 40.0 if lidar_mode else 55.0

    def _gate(actual: float | None, op: str, target: float | tuple[float, float]) -> dict[str, Any]:
        if actual is None:
            return {"actual": None, "target": target, "passed": False}
        if op == ">=":
            ok = actual >= float(target)  # type: ignore[arg-type]
        elif op == "<=":
            ok = actual <= float(target)  # type: ignore[arg-type]
        elif op == "between":
            lo, hi = target  # type: ignore[misc]
            ok = lo <= actual <= hi
        else:
            ok = False
        return {"actual": actual, "target": target, "passed": ok}

    gates = {
        "schema_v2_valid_rate": _gate(aggregate["schema_v2_valid_rate"], ">=", 1.0),
        "balanced_accuracy": _gate(aggregate["balanced_accuracy"], ">=", 0.95),
        "false_food_rate": _gate(aggregate["false_food_rate"], "<=", 0.03),
        "visible_f1": _gate(aggregate["visible_f1"], ">=", 0.65),
        "visible_recall": _gate(aggregate["visible_recall"], ">=", 0.65),
        "hidden_seasoning_hallucination_rate": _gate(
            aggregate["hidden_seasoning_hallucination_rate"], "<=", 0.10
        ),
        "visible_mass_mae_g": _gate(aggregate["visible_mass_mae_g"], "<=", mass_gate),
        "whole_plate_mass_mae_g": _gate(aggregate["whole_plate_mass_mae_g"], "<=", plate_gate),
        "log_conformal_90_coverage": _gate(
            aggregate["log_conformal_90_coverage"], "between", (0.88, 0.92)
        ),
        "db_component_link_coverage": _gate(aggregate["db_component_link_coverage"], ">=", 0.80),
        "db_calorie_mae_kcal": _gate(aggregate["db_calorie_mae_kcal"], "<=", cal_gate),
    }

    return EvaluationV2Result(aggregate=aggregate, per_example=tuple(per_example), gates=gates)

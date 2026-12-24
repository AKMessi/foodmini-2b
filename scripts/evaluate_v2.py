#!/usr/bin/env python3
"""Score Contract v2 predictions with frozen-manifest SHA-256 lock, conformal fit, and USDA DB."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from foodmini.data.visibility import VisibilityClass, classify_visibility
from foodmini.evaluation.conformal import fit_log_residual_conformal, fit_mondrian_conformal
from foodmini.evaluation.metrics_v2 import evaluate_v2_predictions
from foodmini.nutrition.grounding import normalize_name
from foodmini.nutrition.linker import UsdaEntityLinker
from foodmini.validation import validate_prediction_v2


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _extract_calibration_pairs(
    cal_predictions: list[dict[str, Any]],
) -> tuple[list[float], list[float], list[str]]:
    preds: list[float] = []
    truths: list[float] = []
    strata: list[str] = []
    for item in cal_predictions:
        raw = item.get("raw_text")
        pred_obj = item.get("prediction")
        if raw is not None and not validate_prediction_v2(raw):
            pred_obj = json.loads(raw)
        if not isinstance(pred_obj, dict) or pred_obj.get("is_food") is not True:
            continue
        expected = item["expected"]
        gt_vis: dict[str, float] = {}
        for food in expected.get("foods", []):
            name = str(food["name"])
            mass = float(food.get("estimated_mass_g", 0.0))
            if classify_visibility(name, mass_g=mass) == VisibilityClass.VISIBLE:
                norm = normalize_name(name)
                gt_vis[norm] = gt_vis.get(norm, 0.0) + mass
        for pf in pred_obj.get("foods", []):
            norm = normalize_name(str(pf["name"]))
            if norm in gt_vis:
                preds.append(float(pf["estimated_mass_g"]))
                truths.append(gt_vis[norm])
                strata.append(str(pf["mass_bucket"]))
    return preds, truths, strata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--calibration-predictions", type=Path)
    parser.add_argument("--usda-reference", type=Path)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--lidar-mode", action="store_true")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    if args.manifest is not None and args.expected_manifest_sha256:
        actual_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        if actual_sha != args.expected_manifest_sha256:
            raise RuntimeError(
                f"frozen manifest SHA-256 mismatch: expected {args.expected_manifest_sha256}, "
                f"got {actual_sha}"
            )

    predictions = _read_jsonl(args.predictions)
    linker = UsdaEntityLinker.from_json(args.usda_reference) if args.usda_reference else None

    log_cal = None
    mondrian_cal = None
    if args.calibration_predictions and args.calibration_predictions.is_file():
        cal_preds, cal_truths, cal_strata = _extract_calibration_pairs(
            _read_jsonl(args.calibration_predictions)
        )
        if len(cal_preds) >= 9:
            log_cal = fit_log_residual_conformal(cal_preds, cal_truths, alpha=0.1)
            mondrian_cal = fit_mondrian_conformal(cal_preds, cal_truths, cal_strata, alpha=0.1)

    train_masses: list[float] | None = None
    train_by_name: dict[str, list[float]] | None = None
    if args.train_manifest and args.train_manifest.is_file():
        train_masses = []
        train_by_name = {}
        for row in _read_jsonl(args.train_manifest):
            for name, mass in (row.get("component_masses_g") or {}).items():
                if classify_visibility(name, mass_g=float(mass)) == VisibilityClass.VISIBLE:
                    train_masses.append(float(mass))
                    train_by_name.setdefault(normalize_name(name), []).append(float(mass))

    result = evaluate_v2_predictions(
        predictions,
        linker=linker,
        log_calibration=log_cal,
        mondrian_calibration=mondrian_cal,
        train_component_masses=train_masses,
        train_masses_by_name=train_by_name,
        lidar_mode=args.lidar_mode,
    )
    payload = {"aggregate": result.aggregate, "gates": result.gates}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

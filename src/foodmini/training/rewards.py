"""Verifiable RLVR (GRPO/DAPO) rewards for FoodMini v2 with anti-reward-hacking guards."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any

from foodmini.data.visibility import VisibilityClass, classify_visibility
from foodmini.evaluation.calibration import v2_mass_to_bucket
from foodmini.nutrition.grounding import normalize_name
from foodmini.nutrition.linker import UsdaEntityLinker, enrich_v2_prediction
from foodmini.validation import validate_prediction_v2

ANALYSIS_TAG_RE = re.compile(r"^\s*<analysis>.*?</analysis>\s*", re.DOTALL)


def extract_json_payload(raw_text: str) -> str:
    """Strip an optional leading <analysis>...</analysis> block and return the JSON string."""
    stripped = ANALYSIS_TAG_RE.sub("", raw_text).strip()
    return stripped


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    r_format: float
    r_reject: float
    r_set: float
    r_qty: float
    r_bucket: float
    r_energy: float
    penalties: float
    valid_v2: bool
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _log_kernel(pred_g: float, truth_g: float, shift_g: float = 5.0) -> float:
    """Food-R1 kernel in shifted log-gram space: 2*exp(-d)/(1+exp(-d)) in (0, 1]."""
    d = abs(math.log(max(0.0, pred_g) + shift_g) - math.log(max(0.0, truth_g) + shift_g))
    exp_neg = math.exp(-d)
    return 2.0 * exp_neg / (1.0 + exp_neg)


def compute_v2_reward(
    raw_completion: str,
    expected: dict[str, Any],
    *,
    linker: UsdaEntityLinker | None = None,
    reject_weight: float = 2.0,
) -> RewardBreakdown:
    """Compute verifiable scalar reward for one RLVR rollout.

    Anti-reward-hacking guarantees:
    1. Hard schema + unique-name + bucket-consistency gate: any invalid rollout gets -1.0.
    2. 2x weighted non-food rejection reward/penalty prevents trading safety for F1.
    3. Component F1 (not recall) minus count-spam penalty and hidden-seasoning penalty.
    4. Log-space quantity kernel + whole-plate total mass constraint.
    5. Live USDA linker energy reward incentivizes canonical, DB-linkable food names.
    """
    json_str = extract_json_payload(raw_completion)
    errors = validate_prediction_v2(json_str)
    if errors:
        return RewardBreakdown(
            total=-1.0,
            r_format=0.0,
            r_reject=0.0,
            r_set=0.0,
            r_qty=0.0,
            r_bucket=0.0,
            r_energy=0.0,
            penalties=1.0,
            valid_v2=False,
            errors=tuple(errors),
        )

    pred = json.loads(json_str)
    expected_is_food = bool(expected.get("is_food"))
    pred_is_food = bool(pred["is_food"])

    if not expected_is_food:
        if not pred_is_food:
            return RewardBreakdown(
                total=round(0.5 + reject_weight, 4),
                r_format=0.5,
                r_reject=reject_weight,
                r_set=0.0,
                r_qty=0.0,
                r_bucket=0.0,
                r_energy=0.0,
                penalties=0.0,
                valid_v2=True,
                errors=(),
            )
        return RewardBreakdown(
            total=round(-reject_weight, 4),
            r_format=0.5,
            r_reject=-reject_weight,
            r_set=0.0,
            r_qty=0.0,
            r_bucket=0.0,
            r_energy=0.0,
            penalties=reject_weight,
            valid_v2=True,
            errors=(),
        )

    # Expected is food, but model rejected it as non-food
    if not pred_is_food:
        return RewardBreakdown(
            total=-1.5,
            r_format=0.5,
            r_reject=-1.5,
            r_set=0.0,
            r_qty=0.0,
            r_bucket=0.0,
            r_energy=0.0,
            penalties=1.5,
            valid_v2=True,
            errors=(),
        )

    gt_visible: dict[str, float] = {}
    gt_total_mass = 0.0
    for item in expected.get("foods", []):
        name = str(item["name"])
        mass = float(item.get("estimated_mass_g", 0.0))
        vis = classify_visibility(name, mass_g=mass)
        if vis == VisibilityClass.QUARANTINE:
            continue
        gt_total_mass += mass
        if vis == VisibilityClass.VISIBLE:
            norm = normalize_name(name)
            gt_visible[norm] = gt_visible.get(norm, 0.0) + mass

    pred_foods = pred.get("foods", [])
    pred_by_norm = {normalize_name(str(f["name"])): f for f in pred_foods}
    gt_names = set(gt_visible)
    pred_names = set(pred_by_norm)

    tp = len(gt_names & pred_names)
    fp = len(pred_names - gt_names)
    fn = len(gt_names - pred_names)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Anti-hacking penalties: component spam & hidden-seasoning hallucination
    count_excess = max(0, len(pred_foods) - len(gt_names) - 2)
    hidden_count = sum(
        1 for f in pred_foods if classify_visibility(str(f["name"])) == VisibilityClass.NOT_VISIBLE
    )
    penalties = 0.12 * count_excess + 0.15 * hidden_count
    # Gently recall-weighted F1 keeps precision high while preventing under-listing on busy trays
    r_set = max(0.0, (0.65 * f1 + 0.35 * recall) - penalties)

    # Matched log-space quantity + whole-plate mass constraint
    matched_kernels = [
        _log_kernel(float(pred_by_norm[n]["estimated_mass_g"]), gt_visible[n])
        for n in (gt_names & pred_names)
    ]
    comp_qty = sum(matched_kernels) / len(matched_kernels) if matched_kernels else 0.0
    pred_total_mass = sum(float(f["estimated_mass_g"]) for f in pred_foods)
    gt_total = float(expected.get("measured_total_mass_g") or gt_total_mass)
    plate_qty = _log_kernel(pred_total_mass, gt_total, shift_g=15.0) if gt_total > 0 else 0.0
    r_qty = 0.7 * comp_qty + 0.3 * plate_qty

    bucket_hits = [
        float(pred_by_norm[n]["mass_bucket"] == v2_mass_to_bucket(gt_visible[n]).label)
        for n in (gt_names & pred_names)
    ]
    r_bucket = 0.25 * (sum(bucket_hits) / len(bucket_hits)) if bucket_hits else 0.0

    r_energy = 0.0
    gt_nut = expected.get("direct_nutrition_estimate")
    if linker is not None and isinstance(gt_nut, dict) and gt_nut.get("calories_kcal") is not None:
        enriched = enrich_v2_prediction(pred, linker)
        sys_nut = (enriched.get("nutrition_summary") or {}).get("totals")
        if isinstance(sys_nut, dict) and sys_nut.get("calories_kcal") is not None:
            gt_cal = max(1.0, float(gt_nut["calories_kcal"]))
            abs_err = abs(float(sys_nut["calories_kcal"]) - gt_cal)
            rel_err = abs_err / gt_cal
            # Smooth continuous USDA calorie kernel so every kcal reduction creates GRPO contrast
            r_energy = 0.85 * math.exp(-2.0 * rel_err) + (0.15 if abs_err <= 45.0 else 0.0)

    total = 0.25 + r_set + r_qty + r_bucket + r_energy
    return RewardBreakdown(
        total=round(total, 4),
        r_format=0.25,
        r_reject=0.0,
        r_set=round(r_set, 4),
        r_qty=round(r_qty, 4),
        r_bucket=round(r_bucket, 4),
        r_energy=round(r_energy, 4),
        penalties=round(penalties, 4),
        valid_v2=True,
        errors=(),
    )

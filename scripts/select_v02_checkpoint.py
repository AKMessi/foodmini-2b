#!/usr/bin/env python3
"""Rank generation-evaluated v0.2 checkpoints and record hard rejections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from foodmini.v02_model_selection import CandidateMetrics, rank_candidates, rejection_reasons


def load_candidate(path: Path) -> CandidateMetrics:
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    canonical = value["components"]["canonical"]
    classification = value["classification"]
    portion = value["portion"]
    failures = value.get("failures", {})
    return CandidateMetrics(
        checkpoint=str(value.get("checkpoint", value.get("runtime", path.stem))),
        canonical_recall=float(canonical["recall"]),
        canonical_f1=float(canonical["f1"]),
        canonical_precision=float(canonical["precision"]),
        food_acceptance=float(classification["food_recall"]),
        non_food_rejection=float(classification["non_food_rejection"]),
        mass_mae_g=float(portion["matched_component_mass_mae_g"]),
        total_mass_mae_g=float(portion["total_meal_mass_mae_g"]),
        semantic_validity=float(value["structure"]["semantic_validity"]),
        validation_loss=float(value.get("validation_loss", float("inf"))),
        repetition_rate=float(failures.get("repetition", 0.0)),
        truncation_rate=float(failures.get("truncation", 0.0)),
        component_hallucination_rate=float(failures.get("component_hallucinated", 0.0)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = load_candidate(args.baseline)
    candidates = [(path, load_candidate(path)) for path in args.candidate]
    ranked = rank_candidates([item for _, item in candidates], baseline)
    output = {
        "policy": "canonical_recall_first",
        "baseline": baseline.checkpoint,
        "winner": ranked[0].checkpoint if ranked else None,
        "ranked": [item.checkpoint for item in ranked],
        "rejected": {
            item.checkpoint: rejection_reasons(item, baseline)
            for _, item in candidates
            if rejection_reasons(item, baseline)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))
    return int(output["winner"] is None)


if __name__ == "__main__":
    raise SystemExit(main())

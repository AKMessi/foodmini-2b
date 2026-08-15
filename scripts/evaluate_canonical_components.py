#!/usr/bin/env python3
"""Score strict and conservative canonical component identity from JSONL pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.canonical_foods import (
    FoodCanonicalizer,
    canonical_component_metrics,
    strict_component_metrics,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "predictions", type=Path, help="JSONL objects with expected_names/predicted_names"
    )
    args = parser.parse_args()
    canonicalizer = FoodCanonicalizer.from_files(
        ROOT / "data/taxonomy/canonical_foods.json", ROOT / "data/taxonomy/food_aliases.json"
    )
    strict_tp = strict_predicted = strict_expected = 0
    canonical_tp = canonical_predicted = canonical_expected = 0
    unresolved_weighted = 0.0
    ambiguous_weighted = 0.0
    name_count = 0
    for line in args.predictions.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            expected = record["expected_names"]
            predicted = record["predicted_names"]
            strict = strict_component_metrics(expected, predicted)
            canonical = canonical_component_metrics(expected, predicted, canonicalizer)
            strict_tp += strict.true_positive
            strict_predicted += strict.predicted_count
            strict_expected += strict.expected_count
            canonical_tp += int(canonical["true_positive"])
            canonical_predicted += int(canonical["predicted_count"])
            canonical_expected += int(canonical["expected_count"])
            count = len(expected) + len(predicted)
            name_count += count
            unresolved_weighted += float(canonical["unresolved_name_rate"]) * count
            ambiguous_weighted += float(canonical["ambiguous_resolution_rate"]) * count

    def metric(tp: int, predicted_count: int, expected_count: int) -> dict[str, float | int]:
        precision = tp / predicted_count if predicted_count else float(expected_count == 0)
        recall = tp / expected_count if expected_count else float(predicted_count == 0)
        return {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "true_positive": tp,
            "predicted_count": predicted_count,
            "expected_count": expected_count,
        }

    output = {
        "strict": metric(strict_tp, strict_predicted, strict_expected),
        "canonical": {
            **metric(canonical_tp, canonical_predicted, canonical_expected),
            "unresolved_name_rate": unresolved_weighted / name_count if name_count else 0.0,
            "ambiguous_resolution_rate": ambiguous_weighted / name_count if name_count else 0.0,
        },
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

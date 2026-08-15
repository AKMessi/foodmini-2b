#!/usr/bin/env python3
"""Evaluate components -> canonical IDs -> grams -> deterministic nutrition lookup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.evaluation.nutrition import (
    MappingNutritionProvider,
    NutritionBenchmarkExample,
    NutritionPer100g,
    NutritionTotals,
    evaluate_nutrition,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--provider", type=Path, required=True)
    args = parser.parse_args()
    provider_data = json.loads(args.provider.read_text(encoding="utf-8"))
    provider = MappingNutritionProvider(
        {key: NutritionPer100g(**value) for key, value in provider_data.items()}
    )
    examples = [
        NutritionBenchmarkExample(item["components_g"], NutritionTotals(**item["expected"]))
        for item in (
            json.loads(line)
            for line in args.examples.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    ]
    print(json.dumps(evaluate_nutrition(examples, provider), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

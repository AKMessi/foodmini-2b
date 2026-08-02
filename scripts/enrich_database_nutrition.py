#!/usr/bin/env python3
"""Add deterministic, conservative USDA mass-scaled nutrition to saved predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_jsonl_objects, write_jsonl_objects
from foodmini.nutrition.grounding import normalize_name


def match_food(name: str, entries: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, float]:
    query = set(normalize_name(name).split())
    if not query:
        return None, 0.0
    scored = []
    for entry in entries:
        candidate = set(normalize_name(entry["name"]).split())
        overlap = len(query & candidate)
        coverage = overlap / len(query)
        jaccard = overlap / len(query | candidate) if query | candidate else 0.0
        scored.append((0.75 * coverage + 0.25 * jaccard, entry))
    scored.sort(key=lambda item: (item[0], -len(item[1]["name"])), reverse=True)
    best_score, best = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    if best_score < 0.80 or best_score - second_score < 0.05:
        return None, best_score
    return best, best_score


def calculate(
    prediction: Any, entries: list[dict[str, Any]]
) -> tuple[dict[str, float] | None, dict]:
    if not isinstance(prediction, dict) or prediction.get("is_food") is not True:
        return None, {"resolved": [], "unresolved": []}
    totals: dict[str, float] = {}
    resolved = []
    unresolved = []
    for food in prediction.get("foods", []):
        if not isinstance(food, dict) or food.get("estimated_mass_g") is None:
            continue
        match, score = match_food(str(food.get("name", "")), entries)
        if match is None:
            unresolved.append({"name": food.get("name"), "best_score": round(score, 4)})
            continue
        mass = float(food["estimated_mass_g"])
        scaled = {
            nutrient: float(value) * mass / 100.0
            for nutrient, value in match["per_100g"].items()
        }
        for nutrient, value in scaled.items():
            totals[nutrient] = totals.get(nutrient, 0.0) + value
        resolved.append(
            {
                "input_name": food.get("name"),
                "input_mass_g": mass,
                "fdc_id": match["fdc_id"],
                "matched_name": match["name"],
                "match_score": round(score, 4),
            }
        )
    nutrition = {name: round(value, 3) for name, value in totals.items()} if resolved else None
    return nutrition, {"resolved": resolved, "unresolved": unresolved}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    records = read_jsonl_objects(args.predictions)
    output = []
    for record in records:
        nutrition, lookup = calculate(record.get("prediction"), reference["entries"])
        output.append(
            {
                **record,
                "database_grounded_nutrition": nutrition,
                "database_lookup": lookup,
                "database_reference": reference["source"],
                "database_reference_sha256": reference["source_archive_sha256"],
            }
        )
    write_jsonl_objects(args.output, output)
    print(f"enriched {len(output)} prediction records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

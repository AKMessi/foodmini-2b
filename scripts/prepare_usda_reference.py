#!/usr/bin/env python3
"""Convert the pinned USDA Foundation Foods JSON release into a compact lookup."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

NUTRIENTS = {
    1008: "calories_kcal",
    2047: "calories_kcal",
    2048: "calories_kcal",
    1003: "protein_g",
    1005: "carbohydrates_g",
    1004: "fat_g",
    1079: "fibre_g",
}


def preparation_state(description: str) -> str:
    lowered = description.lower()
    for state in ("raw", "cooked", "roasted", "fried", "boiled", "baked", "canned"):
        if state in lowered:
            return state
    return "as_published"


def nutrients(food: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in food.get("foodNutrients", []):
        nutrient = row.get("nutrient", {})
        field = NUTRIENTS.get(nutrient.get("id"))
        if field is None or row.get("amount") is None:
            continue
        if field == "calories_kcal" and nutrient.get("unitName") != "kcal":
            continue
        values.setdefault(field, float(row["amount"]))
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        if len(names) != 1 or not names[0].endswith(".json"):
            raise RuntimeError("unexpected USDA Foundation Foods archive layout")
        with archive.open(names[0]) as handle:
            payload = json.load(handle)
    entries = []
    for food in payload["FoundationFoods"]:
        if not isinstance(food, dict):
            continue
        per_100g = nutrients(food)
        required = {"calories_kcal", "protein_g", "carbohydrates_g", "fat_g"}
        if not required <= set(per_100g):
            continue
        entries.append(
            {
                "fdc_id": food["fdcId"],
                "name": food["description"],
                "state": preparation_state(food["description"]),
                "per_100g": per_100g,
                "publication_date": food.get("publicationDate"),
                "source": "USDA FoodData Central Foundation Foods",
            }
        )
    result = {
        "source": "USDA FoodData Central Foundation Foods, April 30 2026 JSON release",
        "source_url": (
            "https://fdc.nal.usda.gov/fdc-datasets/"
            "FoodData_Central_foundation_food_json_2026-04-30.zip"
        ),
        "source_archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "licence": "United States public domain; FoodData Central attribution retained",
        "entry_count": len(entries),
        "entries": sorted(entries, key=lambda item: (item["name"], item["fdc_id"])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"entry_count": len(entries), "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build a unified public-domain USDA FoodData Central lookup (Foundation + SR Legacy + FNDDS)."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

NUTRIENT_IDS = {
    1008: "calories_kcal",
    2047: "calories_kcal",
    2048: "calories_kcal",
    1003: "protein_g",
    1005: "carbohydrates_g",
    1004: "fat_g",
    1079: "fibre_g",
}

DATASET_SPECS = {
    "foundation": {
        "root_key": "FoundationFoods",
        "source": "USDA FoodData Central Foundation Foods",
        "url": "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_foundation_food_json_2026-04-30.zip",
    },
    "sr_legacy": {
        "root_key": "SRLegacyFoods",
        "source": "USDA FoodData Central SR Legacy",
        "url": "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_json_2018-04.zip",
    },
    "fndds": {
        "root_key": "SurveyFoods",
        "source": "USDA FoodData Central FNDDS",
        "url": "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_json_2024-10-31.zip",
    },
}


import re


def preparation_state(description: str) -> str:
    lowered = description.lower()
    if re.search(r"\b(uncooked|unprepared)\b", lowered):
        return "raw"
    # Match whole words only (prevents "raw" matching inside "strawberries") and
    # check explicit preservation/cooking states before "raw".
    for state in (
        "canned",
        "frozen",
        "dried",
        "fried",
        "baked",
        "roasted",
        "grilled",
        "boiled",
        "steamed",
        "cooked",
        "raw",
    ):
        if re.search(rf"\b{state}\b", lowered):
            return state
    return "as_published"


def extract_nutrients(food: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in food.get("foodNutrients", []):
        nutrient = row.get("nutrient", {})
        field = NUTRIENT_IDS.get(nutrient.get("id"))
        amount = row.get("amount")
        if field is None or amount is None:
            continue
        if field == "calories_kcal" and nutrient.get("unitName") not in {"kcal", "KCAL"}:
            continue
        values.setdefault(field, round(float(amount), 4))
    return values


def parse_archive(archive_path: Path, dataset_kind: str) -> tuple[list[dict[str, Any]], str]:
    spec = DATASET_SPECS[dataset_kind]
    sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive_path) as archive:
        json_names = [name for name in archive.namelist() if name.endswith(".json")]
        if not json_names:
            raise RuntimeError(f"no JSON payload inside {archive_path}")
        with archive.open(json_names[0]) as handle:
            payload = json.load(handle)
    foods = payload.get(spec["root_key"], [])
    entries: list[dict[str, Any]] = []
    required = {"calories_kcal", "protein_g", "carbohydrates_g", "fat_g"}
    for food in foods:
        if not isinstance(food, dict):
            continue
        per_100g = extract_nutrients(food)
        if not required <= set(per_100g):
            continue
        entries.append(
            {
                "fdc_id": int(food["fdcId"]),
                "name": str(food["description"]),
                "state": preparation_state(str(food["description"])),
                "per_100g": per_100g,
                "source": spec["source"],
            }
        )
    return entries, sha256


def download_archive(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        return destination
    request = urllib.request.Request(url, headers={"User-Agent": "FoodMini-2B/2.0"})
    tmp = destination.with_suffix(".zip.part")
    with urllib.request.urlopen(request, timeout=120) as response:
        tmp.write_bytes(response.read())
    tmp.replace(destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", type=Path)
    parser.add_argument("--sr-legacy", type=Path)
    parser.add_argument("--fndds", type=Path)
    parser.add_argument("--download-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    archives: dict[str, Path] = {}
    if args.download_dir is not None:
        for kind, spec in DATASET_SPECS.items():
            filename = spec["url"].rsplit("/", 1)[-1]
            archives[kind] = download_archive(spec["url"], args.download_dir / filename)
    if args.foundation is not None:
        archives["foundation"] = args.foundation
    if args.sr_legacy is not None:
        archives["sr_legacy"] = args.sr_legacy
    if args.fndds is not None:
        archives["fndds"] = args.fndds
    if not archives:
        raise ValueError("provide at least one archive path or --download-dir")

    all_entries: list[dict[str, Any]] = []
    archive_hashes: dict[str, str] = {}
    seen_fdc_ids: set[int] = set()
    for kind in ("foundation", "sr_legacy", "fndds"):
        path = archives.get(kind)
        if path is None:
            continue
        entries, sha = parse_archive(path, kind)
        archive_hashes[kind] = sha
        for entry in entries:
            if entry["fdc_id"] not in seen_fdc_ids:
                seen_fdc_ids.add(entry["fdc_id"])
                all_entries.append(entry)

    all_entries.sort(key=lambda item: (item["name"], item["fdc_id"]))
    result = {
        "source": "USDA FoodData Central Unified Public-Domain Reference (Foundation + SR Legacy + FNDDS)",
        "licence": "United States public domain; USDA FoodData Central attribution retained",
        "archive_sha256": archive_hashes,
        "entry_count": len(all_entries),
        "entries": all_entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"entry_count": len(all_entries), "sources": archive_hashes}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

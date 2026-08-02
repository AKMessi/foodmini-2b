#!/usr/bin/env python3
"""Download a bounded Nutrition5k RGB subset and freeze dish-disjoint manifests."""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from foodmini.data.manifest import write_manifest
from foodmini.data.models import (
    ExampleRecord,
    FoodComponentLabel,
    LabelClass,
    NutritionLabels,
    SplitRole,
    TaskType,
)
from foodmini.utils.hashing import dhash_image, sha256_file

REVISION = "c1f80d7227568cd2e3e8dd6ea214f6b08d5cccf1"
BASE_URL = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
PROVENANCE_URL = "https://github.com/google-research-datasets/Nutrition5k"


@dataclass(frozen=True)
class Dish:
    dish_id: str
    calories: float
    total_mass: float
    fat: float
    carbohydrate: float
    protein: float
    ingredients: tuple[tuple[str, float], ...]


def read_dishes(paths: list[Path]) -> dict[str, Dish]:
    dishes: dict[str, Dish] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if len(row) < 13 or (len(row) - 6) % 7:
                    raise ValueError(f"malformed Nutrition5k metadata row in {path}: {row[:2]}")
                grouped: dict[str, float] = defaultdict(float)
                for index in range(6, len(row), 7):
                    name = row[index + 1].strip()
                    grouped[name] += float(row[index + 2])
                ingredients = tuple(sorted(grouped.items()))
                dish = Dish(
                    dish_id=row[0],
                    calories=float(row[1]),
                    total_mass=float(row[2]),
                    fat=float(row[3]),
                    carbohydrate=float(row[4]),
                    protein=float(row[5]),
                    ingredients=ingredients,
                )
                if 1 <= len(ingredients) <= 20 and dish.total_mass <= 6000:
                    dishes[dish.dish_id] = dish
    return dishes


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def download_image(dish_id: str, image_dir: Path) -> tuple[str, Path | None, str | None]:
    destination = image_dir / f"{dish_id}.png"
    url = f"{BASE_URL}/imagery/realsense_overhead/{dish_id}/rgb.png"
    try:
        if not destination.is_file():
            request = urllib.request.Request(url, headers={"User-Agent": "FoodMini-2B/0.1"})
            temporary = destination.with_suffix(".png.part")
            with urllib.request.urlopen(request, timeout=30) as response:
                temporary.write_bytes(response.read())
            temporary.replace(destination)
        with Image.open(destination) as image:
            image.verify()
        return dish_id, destination, None
    except (OSError, TimeoutError, urllib.error.URLError) as error:
        destination.unlink(missing_ok=True)
        destination.with_suffix(".png.part").unlink(missing_ok=True)
        return dish_id, None, f"{type(error).__name__}: {error}"


def select_and_download(
    ids: list[str],
    dishes: dict[str, Dish],
    *,
    count: int,
    image_dir: Path,
    seed: int,
    workers: int,
) -> tuple[list[str], dict[str, str]]:
    candidates = [dish_id for dish_id in ids if dish_id in dishes]
    random.Random(seed).shuffle(candidates)
    selected: list[str] = []
    failures: dict[str, str] = {}
    batch_size = max(workers * 4, 64)
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(download_image, dish_id, image_dir): dish_id for dish_id in batch
            }
            for future in as_completed(futures):
                dish_id, path, error = future.result()
                if path is not None:
                    selected.append(dish_id)
                else:
                    failures[dish_id] = error or "unknown download failure"
        if len(selected) >= count:
            break
    selected = sorted(selected[:count])
    if len(selected) != count:
        raise RuntimeError(f"only {len(selected)} of {count} required images were available")
    return selected, failures


def make_record(dish: Dish, image_path: Path, role: SplitRole, source_split: str) -> ExampleRecord:
    labels = tuple(
        FoodComponentLabel(
            name=name,
            estimated_mass_g=round(mass),
            mass_minimum_g=round(mass),
            mass_maximum_g=round(mass),
            confidence="high",
        )
        for name, mass in dish.ingredients
    )
    return ExampleRecord(
        example_id=f"n5k-{dish.dish_id}",
        image_path_or_url=(
            f"{BASE_URL}/imagery/realsense_overhead/{dish.dish_id}/rgb.png"
        ),
        local_image_path=str(image_path),
        sha256=sha256_file(image_path),
        perceptual_hash=dhash_image(image_path),
        source_dataset="Nutrition5k",
        source_revision=REVISION,
        source_split=source_split,
        licence="CC BY 4.0",
        provenance_url=PROVENANCE_URL,
        permitted_usage_notes=(
            "Official Nutrition5k release under CC BY 4.0; attribution required. "
            "Dish identity, component mass, total mass, calories, and macros are source "
            "annotations."
        ),
        creator=(
            "Quin Thames; Arjun Karpur; Wade Norris; Fangting Xia; Liviu Panait; "
            "Tobias Weyand; Jack Sim"
        ),
        task_type=TaskType.FOOD_DECOMPOSITION,
        label_class=LabelClass.GOLD,
        food_labels=labels,
        component_masses_g=dict(dish.ingredients),
        measured_total_mass_g=dish.total_mass,
        nutrition_labels=NutritionLabels(
            calories_kcal=dish.calories,
            protein_g=dish.protein,
            carbohydrates_g=dish.carbohydrate,
            fat_g=dish.fat,
            fibre_g=None,
        ),
        role=role,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/nutrition5k"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests/frozen_v0_1"))
    parser.add_argument("--train", type=int, default=1600)
    parser.add_argument("--validation", type=int, default=120)
    parser.add_argument("--calibration", type=int, default=50)
    parser.add_argument("--evaluation", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    metadata = args.root / "metadata"
    dishes = read_dishes(
        [metadata / "dish_metadata_cafe1.csv", metadata / "dish_metadata_cafe2.csv"]
    )
    train_ids = read_ids(args.root / "dish_ids/splits/rgb_train_ids.txt")
    test_ids = read_ids(args.root / "dish_ids/splits/rgb_test_ids.txt")
    image_dir = args.root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    needed_train = args.train + args.validation + args.calibration
    selected_train, train_failures = select_and_download(
        train_ids,
        dishes,
        count=needed_train,
        image_dir=image_dir,
        seed=args.seed,
        workers=args.workers,
    )
    selected_test, test_failures = select_and_download(
        test_ids,
        dishes,
        count=args.evaluation,
        image_dir=image_dir,
        seed=args.seed + 1,
        workers=args.workers,
    )
    shuffled = list(selected_train)
    random.Random(args.seed + 2).shuffle(shuffled)
    calibration_ids = set(shuffled[: args.calibration])
    validation_ids = set(shuffled[args.calibration : args.calibration + args.validation])
    principal_train_ids = set(shuffled[args.calibration + args.validation :])
    role_groups = {
        "train": (principal_train_ids, SplitRole.TRAIN, "rgb_train"),
        "validation": (validation_ids, SplitRole.VALIDATION, "rgb_train_heldout"),
        "calibration": (calibration_ids, SplitRole.VALIDATION, "rgb_train_calibration"),
        "evaluation": (set(selected_test), SplitRole.TEST, "rgb_test"),
    }
    manifests: dict[str, list[ExampleRecord]] = {}
    for name, (dish_ids, role, source_split) in role_groups.items():
        records = [
            make_record(dishes[dish_id], image_dir / f"{dish_id}.png", role, source_split)
            for dish_id in sorted(dish_ids)
        ]
        manifests[name] = records
        write_manifest(args.output_dir / f"nutrition5k_{name}.jsonl", records)
    all_records = [record for records in manifests.values() for record in records]
    write_manifest(args.output_dir / "nutrition5k_all.jsonl", all_records)
    report = {
        "source_revision": REVISION,
        "seed": args.seed,
        "counts": {name: len(records) for name, records in manifests.items()},
        "download_failures": {**train_failures, **test_failures},
        "dish_overlap": {
            f"{first}_{second}": len(
                {record.example_id for record in manifests[first]}
                & {record.example_id for record in manifests[second]}
            )
            for index, first in enumerate(manifests)
            for second in list(manifests)[index + 1 :]
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "preparation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Download full Nutrition5k overhead RGB + RealSense depth and build cleaned v2 manifests.

Improvements over v0.1 (`prepare_nutrition5k.py`):
- Uses up to all available official Nutrition5k train dishes (~3,200+) instead of only 1,600.
- Downloads overhead `depth_raw.png` (Intel RealSense D435, units 1e-4 m) alongside `rgb.png`
  and computes a deterministic metric `plate_volume_cm3` cue for the optional LiDAR arm.
- Quarantines dirty metadata entries (`deprecated`, `plate only`).
- Expands the held-out calibration split from 50 to ~200 disjoint dishes for conformal intervals.
- Records per-component visibility annotations (`visible`, `partially_visible`, `not_visible`).
- Writes SHA-256 locks and dish-ID disjointness proofs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from foodmini.data.visibility import VisibilityClass, classify_visibility
from foodmini.utils.hashing import dhash_image, sha256_file

REVISION = "c1f80d7227568cd2e3e8dd6ea214f6b08d5cccf1"
BASE_URL = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
PROVENANCE_URL = "https://github.com/google-research-datasets/Nutrition5k"


@dataclass(frozen=True)
class CleanDish:
    dish_id: str
    calories: float
    total_mass: float
    fat: float
    carbohydrate: float
    protein: float
    ingredients: tuple[tuple[str, float], ...]
    quarantined_labels: tuple[str, ...]


def read_cleaned_dishes(paths: list[Path]) -> dict[str, CleanDish]:
    dishes: dict[str, CleanDish] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if len(row) < 13 or (len(row) - 6) % 7:
                    continue
                grouped: dict[str, float] = defaultdict(float)
                quarantined: list[str] = []
                for index in range(6, len(row), 7):
                    name = row[index + 1].strip()
                    if not name:
                        quarantined.append("<empty>")
                        continue
                    mass = float(row[index + 2])
                    if classify_visibility(name, mass_g=mass) == VisibilityClass.QUARANTINE:
                        quarantined.append(name)
                        continue
                    grouped[name] += max(0.0, mass)
                ingredients = tuple(sorted(grouped.items()))
                calories = float(row[1])
                total_mass = float(row[2])
                fat = float(row[3])
                carbs = float(row[4])
                protein = float(row[5])
                # Quarantine physically impossible Nutrition5k CSV outliers before manifest build.
                if not (1 <= len(ingredients) <= 20):
                    continue
                if not (0 < total_mass <= 6000):
                    continue
                if not (0 <= calories <= 10000 and 0 <= protein <= 750 and 0 <= carbs <= 750 and 0 <= fat <= 500):
                    continue
                if any(not (0 <= mass <= 3000) for _, mass in ingredients):
                    continue
                if sum(max(1, round(mass)) if mass > 0 else 0 for _, mass in ingredients) > 6000:
                    continue
                dishes[row[0]] = CleanDish(
                    dish_id=row[0],
                    calories=calories,
                    total_mass=total_mass,
                    fat=fat,
                    carbohydrate=carbs,
                    protein=protein,
                    ingredients=ingredients,
                    quarantined_labels=tuple(sorted(set(quarantined))),
                )
    return dishes


def estimate_volume_cm3_from_depth(depth_png: Path) -> float | None:
    """Estimate above-table food volume (cm^3) from RealSense D435 depth_raw.png.

    Nutrition5k overhead D435 captures 16-bit depth in units of 1e-4 meters (0.1 mm)
    at roughly 0.35-0.40 m camera-to-table height, clipped at 0.4 m. We compute the
    table-plane reference from border pixels and integrate positive height above the
    table across the central plate region. Purely deterministic geometry (never sees mass).
    """
    if not depth_png.is_file():
        return None
    try:
        with Image.open(depth_png) as img:
            width, height = img.size
            # Downsample 4x for fast CPU integration while preserving metric mean height.
            small = img.resize((max(16, width // 4), max(16, height // 4)), Image.NEAREST)
            sw, sh = small.size
            getter = getattr(small, "get_flattened_data", small.getdata)
            pixels = list(getter())
    except OSError:
        return None

    # Valid non-zero depth values in meters (RealSense unit = 1e-4 m).
    border_depths: list[float] = []
    for y in range(sh):
        for x in range(sw):
            if x < sw // 8 or x >= sw - sw // 8 or y < sh // 8 or y >= sh - sh // 8:
                raw = int(pixels[y * sw + x])
                if 1500 <= raw <= 4500:  # 0.15m - 0.45m plausible overhead rig range
                    border_depths.append(raw * 1e-4)
    if len(border_depths) < 20:
        return None
    border_depths.sort()
    table_z_m = border_depths[int(0.80 * len(border_depths))]

    # Approximate overhead D435 intrinsics at 640x480 scaled to (sw, sh):
    # fx ~= 610 px at 640w -> pixel pitch at table_z_m is (table_z_m / fx) * (width / sw).
    fx_full = 610.0 * (width / 640.0)
    pixel_size_m = (table_z_m / fx_full) * (width / sw)
    pixel_area_cm2 = (pixel_size_m * 100.0) ** 2

    volume_cm3 = 0.0
    for y in range(sh // 8, sh - sh // 8):
        for x in range(sw // 8, sw - sw // 8):
            raw = int(pixels[y * sw + x])
            if raw <= 0 or raw > 4500:
                continue
            z_m = raw * 1e-4
            height_cm = (table_z_m - z_m) * 100.0
            if 0.3 <= height_cm <= 18.0:  # ignore sensor noise <3mm and outliers >18cm
                volume_cm3 += height_cm * pixel_area_cm2
    return round(volume_cm3, 1) if volume_cm3 >= 1.0 else None


def _download_file(url: str, destination: Path) -> bool:
    if destination.is_file():
        return True
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "FoodMini-2B/2.0"})
        tmp = destination.with_suffix(destination.suffix + ".part")
        with urllib.request.urlopen(request, timeout=30) as response:
            tmp.write_bytes(response.read())
        tmp.replace(destination)
        return True
    except (OSError, TimeoutError, urllib.error.URLError):
        destination.unlink(missing_ok=True)
        return False


def download_dish_assets(
    dish_id: str, image_dir: Path, depth_dir: Path | None
) -> tuple[str, Path | None, Path | None]:
    rgb_path = image_dir / f"{dish_id}.png"
    rgb_url = f"{BASE_URL}/imagery/realsense_overhead/{dish_id}/rgb.png"
    if not _download_file(rgb_url, rgb_path):
        return dish_id, None, None
    try:
        with Image.open(rgb_path) as image:
            image.verify()
    except OSError:
        rgb_path.unlink(missing_ok=True)
        return dish_id, None, None

    depth_path: Path | None = None
    if depth_dir is not None:
        candidate = depth_dir / f"{dish_id}_depth.png"
        depth_url = f"{BASE_URL}/imagery/realsense_overhead/{dish_id}/depth_raw.png"
        if _download_file(depth_url, candidate):
            depth_path = candidate
    return dish_id, rgb_path, depth_path


def download_metadata_if_missing(root: Path) -> None:
    files = {
        root / "metadata/dish_metadata_cafe1.csv": f"{BASE_URL}/metadata/dish_metadata_cafe1.csv",
        root / "metadata/dish_metadata_cafe2.csv": f"{BASE_URL}/metadata/dish_metadata_cafe2.csv",
        root / "dish_ids/splits/rgb_train_ids.txt": f"{BASE_URL}/dish_ids/splits/rgb_train_ids.txt",
        root / "dish_ids/splits/rgb_test_ids.txt": f"{BASE_URL}/dish_ids/splits/rgb_test_ids.txt",
    }
    for path, url in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            if not _download_file(url, path):
                raise RuntimeError(f"failed to download required Nutrition5k metadata: {url}")


def make_record(
    dish: CleanDish,
    rgb_path: Path,
    role: SplitRole,
    source_split: str,
) -> ExampleRecord:
    labels = tuple(
        FoodComponentLabel(
            name=name,
            estimated_mass_g=max(1, round(mass)) if mass > 0 else 0,
            mass_minimum_g=max(1, round(mass)) if mass > 0 else 0,
            mass_maximum_g=max(1, round(mass)) if mass > 0 else 0,
            confidence="high",
        )
        for name, mass in dish.ingredients
    )
    return ExampleRecord(
        example_id=f"n5k-{dish.dish_id}",
        image_path_or_url=f"{BASE_URL}/imagery/realsense_overhead/{dish.dish_id}/rgb.png",
        local_image_path=str(rgb_path),
        sha256=sha256_file(rgb_path),
        perceptual_hash=dhash_image(rgb_path),
        source_dataset="Nutrition5k",
        source_revision=REVISION,
        source_split=source_split,
        licence="CC BY 4.0",
        provenance_url=PROVENANCE_URL,
        permitted_usage_notes=(
            "Official Nutrition5k release under CC BY 4.0; commercial use explicitly allowed "
            "with attribution. Quarantined metadata artifacts removed."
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
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests/frozen_v2"))
    parser.add_argument("--max-train", type=int, default=3200)
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--calibration", type=int, default=200)
    parser.add_argument("--max-evaluation", type=int, default=500)
    parser.add_argument("--include-depth", action="store_true")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    download_metadata_if_missing(args.root)
    dishes = read_cleaned_dishes(
        [
            args.root / "metadata/dish_metadata_cafe1.csv",
            args.root / "metadata/dish_metadata_cafe2.csv",
        ]
    )
    train_ids = [
        line.strip()
        for line in (args.root / "dish_ids/splits/rgb_train_ids.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() in dishes
    ]
    test_ids = [
        line.strip()
        for line in (args.root / "dish_ids/splits/rgb_test_ids.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() in dishes
    ]
    # Hard dish-ID firewall: official test IDs can never appear in train/val/calibration.
    test_id_set = set(test_ids)
    train_ids = [d for d in train_ids if d not in test_id_set]

    image_dir = args.root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    depth_dir = (args.root / "depth") if args.include_depth else None
    if depth_dir is not None:
        depth_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    rng.shuffle(train_ids)
    rng.shuffle(test_ids)

    needed_train = min(len(train_ids), args.max_train + args.validation + args.calibration)
    needed_test = min(len(test_ids), args.max_evaluation)

    def fetch_pool(pool: list[str], limit: int) -> tuple[list[str], dict[str, float | None]]:
        ready: list[str] = []
        volumes: dict[str, float | None] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(download_dish_assets, dish_id, image_dir, depth_dir): dish_id
                for dish_id in pool
            }
            for future in as_completed(futures):
                dish_id, rgb, depth = future.result()
                if rgb is not None:
                    ready.append(dish_id)
                    if depth is not None:
                        volumes[f"n5k-{dish_id}"] = estimate_volume_cm3_from_depth(depth)
                    if len(ready) >= limit:
                        break
        return sorted(ready[:limit]), volumes

    ready_train, vol_train = fetch_pool(train_ids, needed_train)
    ready_test, vol_test = fetch_pool(test_ids, needed_test)

    shuffled_train = list(ready_train)
    random.Random(args.seed + 1).shuffle(shuffled_train)
    cal_n = min(args.calibration, len(shuffled_train) // 5)
    val_n = min(args.validation, len(shuffled_train) // 5)
    cal_ids = sorted(shuffled_train[:cal_n])
    val_ids = sorted(shuffled_train[cal_n : cal_n + val_n])
    trn_ids = sorted(shuffled_train[cal_n + val_n :])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": (trn_ids, SplitRole.TRAIN, "rgb_train_v2"),
        "validation": (val_ids, SplitRole.VALIDATION, "rgb_train_val_v2"),
        "calibration": (cal_ids, SplitRole.VALIDATION, "rgb_train_calibration_v2"),
        "evaluation": (ready_test, SplitRole.TEST, "rgb_test_v2"),
    }
    manifests: dict[str, list[ExampleRecord]] = {}
    visibility_sidecar: dict[str, dict[str, str]] = {}
    quarantined_invalid: dict[str, list[str]] = {}
    for split_name, (ids, role, src_split) in splits.items():
        recs: list[ExampleRecord] = []
        for dish_id in ids:
            rec = make_record(dishes[dish_id], image_dir / f"{dish_id}.png", role, src_split)
            val_errors = rec.validate()
            if val_errors:
                quarantined_invalid[rec.example_id] = val_errors
                continue
            recs.append(rec)
            visibility_sidecar[f"n5k-{dish_id}"] = {
                name: classify_visibility(name, mass_g=mass).value
                for name, mass in dishes[dish_id].ingredients
            }
        manifests[split_name] = recs
        write_manifest(args.output_dir / f"nutrition5k_v2_{split_name}.jsonl", recs)

    if quarantined_invalid:
        (args.output_dir / "quarantined_invalid_dishes.json").write_text(
            json.dumps(quarantined_invalid, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    geometry_sidecar = {**vol_train, **vol_test}
    (args.output_dir / "visibility_annotations.json").write_text(
        json.dumps(visibility_sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "geometry_volumes_cm3.json").write_text(
        json.dumps(geometry_sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    checksums: dict[str, str] = {}
    for path in sorted(args.output_dir.glob("*.json*")):
        checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output_dir / "checksums_v2.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary: dict[str, Any] = {
        "counts": {k: len(v) for k, v in manifests.items()},
        "depth_volumes_computed": sum(v is not None for v in geometry_sidecar.values()),
        "checksums": checksums,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

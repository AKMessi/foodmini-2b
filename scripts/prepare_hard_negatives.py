#!/usr/bin/env python3
"""Fetch >=300 rights-verified hard phone-camera non-food negatives from Wikimedia Commons.

Targets real-world false-positive failure categories:
empty plates, restaurant menus, receipts, nutrition facts labels, kitchen utensils,
hands, grocery store aisles, cardboard/food packaging, coffee mugs/bottles, and
food-shaped non-food objects (candles, soaps, toys) — strictly filtered to PD/CC0/CC-BY/CC-BY-SA.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

from PIL import Image

from foodmini.data.manifest import write_manifest
from foodmini.data.models import ExampleRecord, LabelClass, SplitRole, TaskType
from foodmini.utils.hashing import dhash_image, sha256_file

API = "https://commons.wikimedia.org/w/api.php"

HARD_NEGATIVE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("Restaurant_menus", "menu"),
    ("Receipts", "receipt"),
    ("Nutrition_facts_labels", "nutrition_label"),
    ("Empty_plates", "empty_plate"),
    ("Plates_(tableware)", "empty_plate"),
    ("Cutlery", "utensils"),
    ("Kitchen_utensils", "utensils"),
    ("Supermarket_aisles", "grocery_aisle"),
    ("Hands", "hands"),
    ("Candles", "food_shaped_or_tabletop"),
    ("Soap", "food_shaped_or_tabletop"),
    ("Pet_food", "pet_food"),
    ("Coffee_mugs", "empty_drinkware"),
    ("Cardboard_boxes", "packaging"),
    ("Dining_tables", "table_without_food"),
    ("Cats", "general_object"),
    ("Laptops", "general_object"),
    ("Buildings", "general_object"),
)

ALLOWED_LICENCES = {
    "CC0": "CC0 1.0",
    "Public domain": "Public domain",
    "CC BY 1.0": "CC BY 1.0",
    "CC BY 2.0": "CC BY 2.0",
    "CC BY 2.5": "CC BY 2.5",
    "CC BY 3.0": "CC BY 3.0",
    "CC BY 4.0": "CC BY 4.0",
    "CC BY-SA 1.0": "CC BY-SA 1.0",
    "CC BY-SA 2.0": "CC BY-SA 2.0",
    "CC BY-SA 2.5": "CC BY-SA 2.5",
    "CC BY-SA 3.0": "CC BY-SA 3.0",
    "CC BY-SA 4.0": "CC BY-SA 4.0",
}


def plain_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(value))).strip()


def dhash256(path: Path) -> int:
    with Image.open(path) as image:
        resized = image.convert("L").resize((17, 16))
        getter = getattr(resized, "get_flattened_data", resized.getdata)
        pixels = cast(list[int], list(getter()))
    value = 0
    for row in range(16):
        offset = row * 17
        for column in range(16):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return value


def query_category(category: str, cache_dir: Path) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{category.lower()}.json"
    if cache_path.is_file():
        return list(json.loads(cache_path.read_text(encoding="utf-8")))
    params = {
        "action": "query",
        "format": "json",
        "generator": "categorymembers",
        "gcmtitle": f"Category:{category}",
        "gcmtype": "file",
        "gcmlimit": "100",
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|timestamp|mime",
        "iiurlwidth": "640",
    }
    req = urllib.request.Request(
        f"{API}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": "FoodMini-2B/2.0 (hard-negative research dataset builder)"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.load(resp)
            pages = list(payload.get("query", {}).get("pages", {}).values())
            cache_path.write_text(json.dumps(pages, sort_keys=True) + "\n", encoding="utf-8")
            return pages
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 3:
                return []
            time.sleep(4 * (attempt + 1))
        except OSError:
            return []
    return []


def download_thumb(row: dict[str, str], image_dir: Path) -> Path | None:
    suffix = ".png" if row["thumb_url"].lower().split("?")[0].endswith(".png") else ".jpg"
    dest = image_dir / f"hardneg_{row['page_id']}{suffix}"
    try:
        if not dest.is_file():
            req = urllib.request.Request(
                row["thumb_url"],
                headers={"User-Agent": "FoodMini-2B/2.0 (https://github.com/AKMessi/foodmini-2b)"},
            )
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        dest.write_bytes(resp.read())
                    time.sleep(0.35)
                    break
                except urllib.error.HTTPError as error:
                    if error.code != 429 or attempt == 3:
                        return None
                    time.sleep(4 * (attempt + 1))
        with Image.open(dest) as img:
            img.verify()
        return dest
    except OSError:
        dest.unlink(missing_ok=True)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=Path("data/raw/hard_negatives/images"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests/frozen_v2"))
    parser.add_argument("--train", type=int, default=450)
    parser.add_argument("--validation", type=int, default=60)
    parser.add_argument("--evaluation", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()

    args.image_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.image_dir.parent / "api"
    by_slice: dict[str, list[dict[str, str]]] = defaultdict(list)
    for category, slice_name in HARD_NEGATIVE_CATEGORIES:
        for page in query_category(category, cache_dir):
            info = page.get("imageinfo", [{}])[0]
            meta = info.get("extmetadata", {})
            lic = ALLOWED_LICENCES.get(str(meta.get("LicenseShortName", {}).get("value", "")))
            thumb = str(info.get("thumburl", ""))
            mime = str(info.get("mime", ""))
            if lic is None or not thumb or mime not in {"image/jpeg", "image/png"}:
                continue
            by_slice[slice_name].append(
                {
                    "category": category,
                    "slice": slice_name,
                    "page_id": str(page["pageid"]),
                    "url": str(info.get("url", "")),
                    "thumb_url": thumb,
                    "description_url": str(info.get("descriptionurl", "")),
                    "timestamp": str(info.get("timestamp", "")),
                    "licence": lic,
                    "creator": plain_text(str(meta.get("Artist", {}).get("value", ""))) or "Unknown",
                }
            )

    rng = random.Random(args.seed)
    for rows in by_slice.values():
        rng.shuffle(rows)

    ordered: list[dict[str, str]] = []
    slice_names = sorted(by_slice)
    while any(by_slice.values()):
        for name in slice_names:
            if by_slice[name]:
                ordered.append(by_slice[name].pop())

    target_total = args.train + args.validation + args.evaluation
    selected: list[tuple[dict[str, str], Path]] = []
    seen_sha: set[str] = set()
    seen_dhash: list[int] = []
    for row in ordered:
        if len(selected) >= target_total:
            break
        path = download_thumb(row, args.image_dir)
        if path is None:
            continue
        digest = sha256_file(path)
        if digest in seen_sha:
            continue
        dh = dhash256(path)
        if any((dh ^ prev).bit_count() <= 12 for prev in seen_dhash):
            continue
        seen_sha.add(digest)
        seen_dhash.append(dh)
        selected.append((row, path))

    eval_n = min(args.evaluation, len(selected) // 2)
    val_n = min(args.validation, max(0, (len(selected) - eval_n) // 6))
    eval_pairs = selected[:eval_n]
    val_pairs = selected[eval_n : eval_n + val_n]
    train_pairs = selected[eval_n + val_n :]

    def build_rec(row: dict[str, str], path: Path, role: SplitRole, split_name: str) -> ExampleRecord:
        return ExampleRecord(
            example_id=f"hardneg-{row['slice']}-{row['page_id']}",
            image_path_or_url=row["url"],
            local_image_path=str(path),
            sha256=sha256_file(path),
            perceptual_hash=dhash_image(path),
            source_dataset="Wikimedia Commons hard non-food categories",
            source_revision=f"pageid:{row['page_id']};slice:{row['slice']}",
            source_split=split_name,
            licence=row["licence"],
            provenance_url=row["description_url"],
            permitted_usage_notes=(
                f"Hard non-food negative slice={row['slice']}. Filtered to PD/CC0/CC-BY/CC-BY-SA."
            ),
            creator=row["creator"],
            task_type=TaskType.NON_FOOD,
            label_class=LabelClass.GOLD,
            is_non_food=True,
            role=role,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    def _valid_recs(pairs: list[tuple[dict[str, str], Path]], role: SplitRole, split_name: str) -> list[ExampleRecord]:
        valid: list[ExampleRecord] = []
        for r, p in pairs:
            rec = build_rec(r, p, role, split_name)
            if not rec.validate():
                valid.append(rec)
        return valid

    train_recs = _valid_recs(train_pairs, SplitRole.TRAIN, "hard_neg_train")
    val_recs = _valid_recs(val_pairs, SplitRole.VALIDATION, "hard_neg_val")
    eval_recs = _valid_recs(eval_pairs, SplitRole.TEST, "hard_neg_eval")
    write_manifest(args.output_dir / "hard_negatives_train.jsonl", train_recs)
    write_manifest(args.output_dir / "hard_negatives_validation.jsonl", val_recs)
    write_manifest(args.output_dir / "hard_negatives_evaluation.jsonl", eval_recs)
    report = {
        "total_downloaded": len(selected),
        "train": len(train_recs),
        "validation": len(val_recs),
        "evaluation": len(eval_recs),
        "slices": {
            s: sum(r["slice"] == s for r, _ in selected) for s in sorted({r["slice"] for r, _ in selected})
        },
    }
    (args.output_dir / "hard_negatives_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

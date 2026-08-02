#!/usr/bin/env python3
"""Build a rights-filtered non-food set from curated Wikimedia Commons categories."""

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
CATEGORIES = (
    "Cats",
    "Buildings",
    "Landscapes",
    "Flowers",
    "Bicycles",
    "Mountains",
    "Clocks",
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


def query_category(category: str, cache_dir: Path) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{category.lower().replace(' ', '_')}.json"
    if cache_path.is_file():
        return list(json.loads(cache_path.read_text(encoding="utf-8")))
    parameters = {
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
    request = urllib.request.Request(
        f"{API}?{urllib.parse.urlencode(parameters)}",
        headers={"User-Agent": "FoodMini-2B/0.1 (local research dataset builder)"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.load(response)
            pages = list(payload.get("query", {}).get("pages", {}).values())
            cache_path.write_text(json.dumps(pages, sort_keys=True) + "\n", encoding="utf-8")
            return pages
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable Commons API retry state")


def metadata_value(metadata: dict[str, Any], name: str) -> str:
    return str(metadata.get(name, {}).get("value", ""))


def candidate_rows(cache_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for category in CATEGORIES:
        for page in query_category(category, cache_dir):
            info = page.get("imageinfo", [{}])[0]
            metadata = info.get("extmetadata", {})
            licence_raw = metadata_value(metadata, "LicenseShortName")
            licence = ALLOWED_LICENCES.get(licence_raw)
            media_type = str(info.get("mime", ""))
            thumb_url = str(info.get("thumburl", ""))
            if licence is None or not thumb_url or media_type not in {"image/jpeg", "image/png"}:
                continue
            rows.append(
                {
                    "category": category,
                    "page_id": str(page["pageid"]),
                    "title": str(page["title"]),
                    "url": str(info.get("url", "")),
                    "thumb_url": thumb_url,
                    "description_url": str(info.get("descriptionurl", "")),
                    "timestamp": str(info.get("timestamp", "")),
                    "licence": licence,
                    "creator": plain_text(metadata_value(metadata, "Artist")) or "Unknown creator",
                }
            )
    return rows


def download(row: dict[str, str], image_dir: Path) -> Path | None:
    suffix = ".png" if row["thumb_url"].lower().split("?")[0].endswith(".png") else ".jpg"
    destination = image_dir / f"commons_{row['page_id']}{suffix}"
    try:
        if not destination.is_file():
            request = urllib.request.Request(
                row["thumb_url"],
                headers={
                    "User-Agent": (
                        "FoodMini-2B/0.1 "
                        "(https://github.com/AKMessi/foodmini-2b; local research)"
                    )
                },
            )
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request, timeout=30) as response:
                        destination.write_bytes(response.read())
                    time.sleep(0.75)
                    break
                except urllib.error.HTTPError as error:
                    if error.code != 429 or attempt == 3:
                        raise
                    time.sleep(5 * (attempt + 1))
        with Image.open(destination) as image:
            image.verify()
        return destination
    except OSError:
        destination.unlink(missing_ok=True)
        return None


def dhash256(path: Path) -> int:
    """Return a higher-resolution dHash used to reject transformed duplicates."""
    with Image.open(path) as image:
        pixels = cast(list[int], list(image.convert("L").resize((17, 16)).get_flattened_data()))
    value = 0
    for row in range(16):
        offset = row * 17
        for column in range(16):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return value


def make_record(row: dict[str, str], path: Path, role: SplitRole) -> ExampleRecord:
    return ExampleRecord(
        example_id=f"commons-nonfood-{row['page_id']}",
        image_path_or_url=row["url"],
        local_image_path=str(path),
        sha256=sha256_file(path),
        perceptual_hash=dhash_image(path),
        source_dataset="Wikimedia Commons curated subject categories",
        source_revision=f"pageid:{row['page_id']};timestamp:{row['timestamp']}",
        source_split=(
            "commons_nonfood_train" if role == SplitRole.TRAIN else "commons_nonfood_test"
        ),
        licence=row["licence"],
        provenance_url=row["description_url"],
        permitted_usage_notes=(
            "Image is in a human-curated non-food subject category; only food-state rejection is "
            "supervised. Image licence was filtered to public domain, CC0, CC BY, or CC BY-SA; "
            "attribution and share-alike source obligations are retained in this manifest."
        ),
        creator=row["creator"],
        task_type=TaskType.NON_FOOD,
        label_class=LabelClass.GOLD,
        is_non_food=True,
        role=role,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=Path("data/raw/commons_nonfood/images"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests/frozen_v0_1"))
    parser.add_argument("--train", type=int, default=120)
    parser.add_argument("--evaluation", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260802)
    args = parser.parse_args()
    args.image_dir.mkdir(parents=True, exist_ok=True)
    rows = candidate_rows(args.image_dir.parent / "api")
    by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    rng = random.Random(args.seed)
    for category_rows in by_category.values():
        rng.shuffle(category_rows)
    ordered: list[dict[str, str]] = []
    while any(by_category.values()):
        for category in CATEGORIES:
            if by_category[category]:
                ordered.append(by_category[category].pop())
    selected: list[tuple[dict[str, str], Path]] = []
    seen_sha256: set[str] = set()
    seen_dhash256: list[int] = []
    for row in ordered:
        path = download(row, args.image_dir)
        if path is None:
            continue
        checksum = sha256_file(path)
        if checksum in seen_sha256:
            continue
        perceptual = dhash256(path)
        if any((perceptual ^ previous).bit_count() <= 12 for previous in seen_dhash256):
            continue
        seen_sha256.add(checksum)
        seen_dhash256.append(perceptual)
        selected.append((row, path))
        if len(selected) >= args.train + args.evaluation:
            break
    if len(selected) < args.train + args.evaluation:
        raise RuntimeError(
            f"only {len(selected)} legally filtered images were available; "
            f"need {args.train + args.evaluation}"
        )
    evaluation = selected[: args.evaluation]
    training = selected[args.evaluation : args.evaluation + args.train]
    train_records = [make_record(row, path, SplitRole.TRAIN) for row, path in training]
    eval_records = [make_record(row, path, SplitRole.TEST) for row, path in evaluation]
    write_manifest(args.output_dir / "commons_nonfood_train.jsonl", train_records)
    write_manifest(args.output_dir / "commons_nonfood_evaluation.jsonl", eval_records)
    write_manifest(args.output_dir / "commons_nonfood_all.jsonl", train_records + eval_records)
    report = {
        "candidate_count": len(rows),
        "train_count": len(train_records),
        "evaluation_count": len(eval_records),
        "licence_counts": {
            licence: sum(record.licence == licence for record in train_records + eval_records)
            for licence in sorted({record.licence for record in train_records + eval_records})
        },
        "category_counts": {
            category: sum(row["category"] == category for row, _path in selected)
            for category in CATEGORIES
        },
    }
    (args.output_dir / "commons_nonfood_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

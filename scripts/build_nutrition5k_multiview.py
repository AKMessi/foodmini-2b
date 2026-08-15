#!/usr/bin/env python3
"""Plan or extract 2–4 diverse Nutrition5k video frames per dish."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from foodmini.data.manifest import read_jsonl_objects, write_jsonl_objects
from foodmini.training.v02_records import (
    V02TrainingRecord,
    read_v02_training_records,
    write_v02_training_records,
)
from foodmini.utils.hashing import dhash_image, hamming_distance


@dataclass(frozen=True)
class VideoSource:
    example_id: str
    dish_id: str
    video_id: str
    path: str
    duration_seconds: float
    split: str
    source_url: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> VideoSource:
        record = cls(**value)
        if record.duration_seconds <= 0:
            raise ValueError(f"{record.video_id}: duration_seconds must be positive")
        return record


def plan_frames(videos: list[VideoSource], max_frames_per_dish: int = 4) -> list[dict[str, Any]]:
    if not 2 <= max_frames_per_dish <= 4:
        raise ValueError("max_frames_per_dish must be from 2 to 4")
    splits: dict[str, set[str]] = {}
    for video in videos:
        splits.setdefault(video.dish_id, set()).add(video.split)
    leaking = sorted(dish for dish, values in splits.items() if len(values) > 1)
    if leaking:
        raise ValueError(f"dish IDs span splits: {', '.join(leaking)}")
    by_dish: dict[str, list[VideoSource]] = {}
    for video in videos:
        by_dish.setdefault(video.dish_id, []).append(video)
    output: list[dict[str, Any]] = []
    fractions = (0.18, 0.38, 0.62, 0.82)
    for dish_id, sources in sorted(by_dish.items()):
        ordered = sorted(sources, key=lambda item: item.video_id)
        selected = ordered[:max_frames_per_dish]
        if len(selected) == 1:
            selected = selected * min(2, max_frames_per_dish)
        for index, source in enumerate(selected):
            timestamp = round(source.duration_seconds * fractions[index % len(fractions)], 3)
            output.append(
                {
                    "example_id": source.example_id,
                    "dish_id": dish_id,
                    "video_id": source.video_id,
                    "video_path": source.path,
                    "timestamp_seconds": timestamp,
                    "split": source.split,
                    "source_url": source.source_url,
                }
            )
    return output


def image_quality(path: Path) -> tuple[bool, str]:
    with Image.open(path) as image:
        if image.width < 224 or image.height < 224:
            return False, "too_small"
        deviation = ImageStat.Stat(image.convert("L")).stddev[0]
        if deviation < 5:
            return False, "low_contrast"
    return True, "passed"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(plan: dict[str, Any], destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            str(plan["timestamp_seconds"]),
            "-i",
            str(plan["video_path"]),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-y",
            str(destination),
        ],
        check=True,
    )
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-records", type=Path, required=True)
    parser.add_argument("--video-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--image-dir", type=Path, default=Path("data/derived/nutrition5k_multiview")
    )
    parser.add_argument("--max-frames-per-dish", type=int, default=4)
    parser.add_argument("--duplicate-threshold", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if sum((args.dry_run, args.manifest_only, args.execute)) != 1:
        raise ValueError("choose exactly one of --dry-run, --manifest-only, or --execute")
    bases = {item.example_id: item for item in read_v02_training_records(args.training_records)}
    videos = [VideoSource.from_dict(item) for item in read_jsonl_objects(args.video_index)]
    plans = plan_frames(videos, args.max_frames_per_dish)
    unknown = sorted({str(item["example_id"]) for item in plans} - set(bases))
    if unknown:
        raise ValueError(f"video index references unknown examples: {', '.join(unknown)}")
    if args.dry_run:
        print(json.dumps({"videos": len(videos), "planned_frames": len(plans)}, indent=2))
        return 0
    if args.manifest_only:
        write_jsonl_objects(args.output, plans)
        print(json.dumps({"manifest_only": True, "planned_frames": len(plans)}, indent=2))
        return 0

    records: list[V02TrainingRecord] = []
    frame_provenance: list[dict[str, Any]] = []
    hashes_by_dish: dict[str, list[str]] = {}
    for plan in plans:
        timestamp_ms = round(float(plan["timestamp_seconds"]) * 1000)
        stem = f"{plan['dish_id']}--{plan['video_id']}--{timestamp_ms}"
        image_path = args.image_dir / f"{stem}.jpg"
        extract(plan, image_path)
        passed, quality_reason = image_quality(image_path)
        perceptual = dhash_image(image_path)
        prior = hashes_by_dish.setdefault(str(plan["dish_id"]), [])
        duplicate = any(
            hamming_distance(perceptual, item) <= args.duplicate_threshold for item in prior
        )
        if not passed or duplicate:
            image_path.unlink(missing_ok=True)
            frame_provenance.append(
                {
                    **plan,
                    "accepted": False,
                    "reason": "near_duplicate" if duplicate else quality_reason,
                    "dhash": perceptual,
                }
            )
            continue
        prior.append(perceptual)
        base = bases[str(plan["example_id"])]
        record = V02TrainingRecord(
            example_id=stem,
            task_type=base.task_type,
            image=str(image_path),
            image_sha256=file_sha256(image_path),
            source_dataset=base.source_dataset,
            licence=base.licence,
            provenance_url=str(plan["source_url"]),
            group_id=base.group_id,
            target=base.target,
            field_provenance=base.field_provenance,
        )
        records.append(record)
        frame_provenance.append(
            {
                **plan,
                "accepted": True,
                "reason": quality_reason,
                "dhash": perceptual,
                "sha256": record.image_sha256,
                "output": str(image_path),
            }
        )
    write_v02_training_records(args.output, records)
    write_jsonl_objects(args.output.with_suffix(".frames.jsonl"), frame_provenance)
    print(json.dumps({"accepted_frames": len(records), "planned_frames": len(plans)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate Layer 4 phone-camera robustness degradation grid from a frozen manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from PIL import Image, ImageEnhance, ImageFilter

from foodmini.data.manifest import read_manifest, write_manifest
from foodmini.data.models import ExampleRecord
from foodmini.utils.hashing import dhash_image, sha256_file


def _degrade_jpeg35(img: Image.Image, dest: Path) -> Path:
    out = dest.with_suffix(".jpg")
    img.convert("RGB").save(out, format="JPEG", quality=35)
    return out


def _degrade_blur(img: Image.Image, dest: Path) -> Path:
    out = dest.with_suffix(".jpg")
    img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=2.2)).save(out, format="JPEG", quality=85)
    return out


def _degrade_rotate15(img: Image.Image, dest: Path) -> Path:
    out = dest.with_suffix(".jpg")
    img.convert("RGB").rotate(15, expand=False, fillcolor=(128, 128, 128)).save(out, format="JPEG", quality=85)
    return out


def _degrade_dim(img: Image.Image, dest: Path) -> Path:
    out = dest.with_suffix(".jpg")
    ImageEnhance.Brightness(img.convert("RGB")).enhance(0.55).save(out, format="JPEG", quality=85)
    return out


def _degrade_crop80(img: Image.Image, dest: Path) -> Path:
    out = dest.with_suffix(".jpg")
    rgb = img.convert("RGB")
    w, h = rgb.size
    dx, dy = int(w * 0.15), int(h * 0.15)
    rgb.crop((dx, dy, w - int(w * 0.05), h - int(h * 0.05))).save(out, format="JPEG", quality=85)
    return out


TRANSFORMS: dict[str, Callable[[Image.Image, Path], Path]] = {
    "jpeg35": _degrade_jpeg35,
    "blur": _degrade_blur,
    "rotate15": _degrade_rotate15,
    "dim_exposure": _degrade_dim,
    "offcenter_crop": _degrade_crop80,
}


def build_grid(manifest_path: Path, output_dir: Path, *, max_examples: int | None = None) -> dict[str, int]:
    records = read_manifest(manifest_path)
    if max_examples is not None:
        records = records[:max_examples]
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name, transform in TRANSFORMS.items():
        img_dir = output_dir / "images" / name
        img_dir.mkdir(parents=True, exist_ok=True)
        degraded_records: list[ExampleRecord] = []
        for rec in records:
            src_path = Path(rec.local_image_path or rec.image_path_or_url)
            if not src_path.is_file():
                continue
            with Image.open(src_path) as img:
                out_path = transform(img, img_dir / f"{rec.example_id}_{name}")
            data = rec.to_dict()
            data["example_id"] = f"{rec.example_id}__{name}"
            data["local_image_path"] = str(out_path)
            data["sha256"] = sha256_file(out_path)
            data["perceptual_hash"] = dhash_image(out_path)
            data["source_split"] = f"{rec.source_split}__{name}"
            degraded_records.append(ExampleRecord.from_dict(data))
        write_manifest(output_dir / f"robustness_{name}.jsonl", degraded_records)
        counts[name] = len(degraded_records)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-examples", type=int)
    args = parser.parse_args()
    counts = build_grid(args.manifest, args.output_dir, max_examples=args.max_examples)
    print(json.dumps(counts, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

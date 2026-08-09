#!/usr/bin/env python3
"""Freeze and optionally download the leakage-isolated FoodMini salvage sets."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/manifests/frozen_v0_1"
DIAGNOSTIC = ROOT / "data/manifests/salvage_diagnostic_40.jsonl"
FINAL = ROOT / "data/manifests/salvage_final_100.jsonl"
USER_AGENT = "FoodMini-2B-salvage/0.1 (https://github.com/AKMessi/foodmini-2b)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n" for record in records
        ),
        encoding="utf-8",
    )


def component_count(record: dict[str, Any]) -> int:
    return len(record["component_masses_g"])


def select(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda record: record["example_id"])
    if len(ordered) < count:
        raise ValueError(f"requested {count} records from only {len(ordered)} candidates")
    return ordered[:count]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_url(record: dict[str, Any]) -> str:
    if record["source_dataset"] != "Wikimedia Commons curated subject categories":
        return str(record["image_path_or_url"])
    revision_parts = dict(part.split(":", 1) for part in str(record["source_revision"]).split(";"))
    parameters = {
        "action": "query",
        "format": "json",
        "pageids": revision_parts["pageid"],
        "prop": "imageinfo",
        "iiprop": "url|timestamp",
        "iiurlwidth": "640",
    }
    request = urllib.request.Request(
        f"{COMMONS_API}?{urllib.parse.urlencode(parameters)}",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    image_info = payload["query"]["pages"][revision_parts["pageid"]]["imageinfo"][0]
    if image_info["timestamp"] != revision_parts["timestamp"]:
        raise ValueError(
            f"Commons source revision changed for {record['example_id']}: "
            f"{image_info['timestamp']} != {revision_parts['timestamp']}"
        )
    return str(image_info["thumburl"])


def download(record: dict[str, Any], attempts: int = 3) -> None:
    path = ROOT / record["local_image_path"]
    expected = record["sha256"]
    if path.is_file() and sha256(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                download_url(record), headers={"User-Agent": USER_AGENT}
            )
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                partial.open("wb") as output,
            ):
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            observed = sha256(partial)
            if observed != expected:
                raise ValueError(
                    f"checksum mismatch for {record['example_id']}: {observed} != {expected}"
                )
            partial.replace(path)
            return
        except Exception as caught:  # Preserve the last concrete network/integrity error.
            error = caught
            if partial.exists():
                partial.unlink()
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"failed to download {record['example_id']}: {error}")


def validate_sets(
    diagnostic: list[dict[str, Any]],
    final: list[dict[str, Any]],
    train: list[dict[str, Any]],
) -> None:
    if len(diagnostic) != 40 or len(final) != 100:
        raise ValueError("salvage set sizes must be exactly 40 and 100")
    for records, food_count, nonfood_count in ((diagnostic, 30, 10), (final, 80, 20)):
        observed_nonfood = sum(bool(record["is_non_food"]) for record in records)
        if observed_nonfood != nonfood_count or len(records) - observed_nonfood != food_count:
            raise ValueError("salvage class balance is wrong")

    diagnostic_ids = {record["example_id"] for record in diagnostic}
    final_ids = {record["example_id"] for record in final}
    diagnostic_hashes = {record["sha256"] for record in diagnostic}
    final_hashes = {record["sha256"] for record in final}
    train_ids = {record["example_id"] for record in train}
    train_hashes = {record["sha256"] for record in train}
    if diagnostic_ids & final_ids or diagnostic_hashes & final_hashes:
        raise ValueError("diagnostic/final overlap detected")
    if (diagnostic_ids | final_ids) & train_ids:
        raise ValueError("training example ID leaked into salvage sets")
    if (diagnostic_hashes | final_hashes) & train_hashes:
        raise ValueError("training image SHA-256 leaked into salvage sets")
    if len(diagnostic_hashes) != len(diagnostic) or len(final_hashes) != len(final):
        raise ValueError("duplicate content detected inside a salvage set")
    required = (
        "example_id",
        "sha256",
        "source_dataset",
        "source_revision",
        "licence",
        "is_non_food",
        "food_labels",
        "component_masses_g",
        "measured_total_mass_g",
    )
    for record in diagnostic + final:
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"{record.get('example_id')} lacks required provenance: {missing}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    validation = read_jsonl(FROZEN / "principal_validation.jsonl")
    evaluation = read_jsonl(FROZEN / "principal_evaluation.jsonl")
    train = read_jsonl(FROZEN / "principal_train.jsonl")

    validation_food = [record for record in validation if not record["is_non_food"]]
    validation_nonfood = [record for record in validation if record["is_non_food"]]
    diagnostic = (
        select([record for record in validation_food if component_count(record) <= 2], 20)
        + select([record for record in validation_food if component_count(record) >= 3], 10)
        + select(validation_nonfood, 10)
    )

    evaluation_food = [record for record in evaluation if not record["is_non_food"]]
    evaluation_nonfood = [record for record in evaluation if record["is_non_food"]]
    final = (
        select([record for record in evaluation_food if component_count(record) <= 2], 30)
        + select([record for record in evaluation_food if component_count(record) >= 3], 50)
        + select(evaluation_nonfood, 20)
    )
    validate_sets(diagnostic, final, train)
    write_jsonl(DIAGNOSTIC, diagnostic)
    write_jsonl(FINAL, final)

    if args.download:
        for index, record in enumerate(diagnostic + final, start=1):
            download(record)
            if index % 10 == 0:
                print(f"verified images: {index}/140", flush=True)

    summary = {
        "diagnostic_manifest": str(DIAGNOSTIC.relative_to(ROOT)),
        "diagnostic_sha256": sha256(DIAGNOSTIC),
        "diagnostic_records": len(diagnostic),
        "final_manifest": str(FINAL.relative_to(ROOT)),
        "final_sha256": sha256(FINAL),
        "final_records": len(final),
        "downloaded_and_verified": args.download,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

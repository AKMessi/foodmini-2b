from __future__ import annotations

import base64
import hashlib
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from foodmini.training.v02_records import V02TaskType, V02TrainingRecord
from foodmini.utils.hashing import hamming_distance, phash_image
from scripts.build_nutrition5k_multiview import (
    DiskSafetyError,
    QualityThresholds,
    RemoteObject,
    acquire_process_lock,
    download_resumable,
    evenly_spaced_dishes,
    frame_fractions,
    image_quality,
    labels_match_source,
    persist_frame_atomic,
    require_download_capacity,
    select_evenly,
    verify_download,
)


def measured_record(metadata: dict | None = None) -> V02TrainingRecord:
    return V02TrainingRecord(
        example_id="n5k-dish_1",
        task_type=V02TaskType.RECOGNITION_AND_MASS,
        image="image.jpg",
        image_sha256="a" * 64,
        source_dataset="Nutrition5k",
        licence="CC BY 4.0",
        provenance_url="https://example.test",
        group_id="n5k-dish_1",
        target={"is_food": True, "foods": [{"name": "rice", "mass_g": 180.0}]},
        field_provenance={
            "is_food": "https://example.test",
            "foods[0].name": "https://example.test",
            "foods[0].mass_g": "https://example.test",
        },
        source_metadata=metadata,
    )


def test_even_selection_and_pilot_selection_are_deterministic() -> None:
    values = list(range(10))
    assert select_evenly(values, 3) == [0, 4, 9]
    assert evenly_spaced_dishes([f"dish_{index:02d}" for index in range(10)], 3) == [
        "dish_00",
        "dish_04",
        "dish_09",
    ]
    assert frame_fractions(3) == [0.25, 0.5, 0.75]


def test_phash_is_deterministic_and_similar_for_small_change(tmp_path: Path) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    image = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 210, 210), fill="red")
    image.save(first)
    draw.rectangle((205, 205, 210, 210), fill="darkred")
    image.save(second)
    assert phash_image(first) == phash_image(first)
    assert hamming_distance(phash_image(first), phash_image(second)) < 20


def test_quality_filter_preserves_normal_frame_and_rejects_black(tmp_path: Path) -> None:
    normal = tmp_path / "normal.jpg"
    black = tmp_path / "black.jpg"
    image = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(image)
    for position in range(0, 256, 16):
        draw.rectangle((position, 0, position + 7, 255), fill=(position, 80, 255 - position))
    image.save(normal)
    Image.new("RGB", (256, 256), "black").save(black)
    assert image_quality(normal)[0]
    assert image_quality(black)[1] == "near_black"


def test_quality_filter_has_explicit_blur_threshold(tmp_path: Path) -> None:
    flat = tmp_path / "flat.jpg"
    Image.new("RGB", (256, 256), (120, 125, 130)).save(flat)
    passed, reason, _ = image_quality(
        flat,
        QualityThresholds(minimum_stddev=0, minimum_laplacian_variance=1),
    )
    assert not passed
    assert reason == "severe_blur"


def test_measured_labels_must_match_frozen_source_exactly() -> None:
    source = {"component_masses_g": {"rice": 180.0}, "source_split": "rgb_train"}
    assert labels_match_source(measured_record(), source)
    assert not labels_match_source(
        measured_record(),
        {"component_masses_g": {"rice": 100.0}, "source_split": "rgb_train"},
    )


def test_source_metadata_round_trips_without_changing_target() -> None:
    metadata = {
        "dish_id": "dish_1",
        "source_revision": "revision",
        "frame_timestamp_seconds": 1.25,
        "measured_total_mass_g": 180.0,
        "dhash": "0" * 16,
        "phash": "f" * 16,
    }
    original = measured_record(metadata)
    restored = V02TrainingRecord.from_dict(original.to_dict())
    assert restored.source_metadata == metadata
    assert restored.target == original.target


def test_disk_guard_fails_before_download_when_reserve_cannot_fit(tmp_path: Path) -> None:
    free = shutil.disk_usage(tmp_path).free
    with pytest.raises(DiskSafetyError):
        require_download_capacity(tmp_path, free, minimum_free_bytes=1)


def test_download_verification_checks_size_and_official_md5(tmp_path: Path) -> None:
    payload = b"verified source bytes"
    path = tmp_path / "source.h264"
    path.write_bytes(payload)
    source = RemoteObject(
        name="source.h264",
        size=len(payload),
        generation="1",
        md5_base64=base64.b64encode(hashlib.md5(payload, usedforsecurity=False).digest()).decode(),
    )
    verify_download(path, source)
    bad = RemoteObject(source.name, source.size + 1, source.generation, source.md5_base64)
    with pytest.raises(OSError, match="expected"):
        verify_download(path, bad)


def test_verified_completed_download_is_reused_without_network(tmp_path: Path) -> None:
    payload = b"already complete"
    destination = tmp_path / "source.h264"
    destination.write_bytes(payload)
    source = RemoteObject(
        name="not-requested.h264",
        size=len(payload),
        generation="1",
        md5_base64=base64.b64encode(hashlib.md5(payload, usedforsecurity=False).digest()).decode(),
    )
    assert download_resumable(source, destination, bucket="invalid") == len(payload)


def test_process_lock_refuses_active_owner(tmp_path: Path) -> None:
    state = tmp_path / "state.jsonl"
    lock = state.with_suffix(".jsonl.lock")
    lock.write_text(str(os.getpid()), encoding="utf-8")
    with pytest.raises(RuntimeError, match="active PID"):
        acquire_process_lock(state)


def test_persist_frame_is_atomic_and_removes_source(tmp_path: Path) -> None:
    source = tmp_path / "work" / "frame.jpg"
    destination = tmp_path / "selected" / "frame.jpg"
    source.parent.mkdir()
    source.write_bytes(b"verified-frame")
    assert persist_frame_atomic(source, destination) == len(b"verified-frame")
    assert destination.read_bytes() == b"verified-frame"
    assert not source.exists()

#!/usr/bin/env python3
"""Sequentially materialize deterministic Nutrition5k views with bounded disk use."""

from __future__ import annotations

import argparse
import atexit
import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, TypeVar

import psutil
from PIL import Image, ImageStat

from foodmini.data.manifest import read_jsonl_objects, write_jsonl_objects
from foodmini.training.v02_records import (
    V02TaskType,
    V02TrainingRecord,
    read_v02_training_records,
    write_v02_training_records,
)
from foodmini.utils.hashing import dhash_image, hamming_distance, phash_image, sha256_file

SOURCE_REVISION = "c1f80d7227568cd2e3e8dd6ea214f6b08d5cccf1"
DEFAULT_BUCKET = "nutrition5k_dataset"
DEFAULT_PREFIX = "nutrition5k_dataset/imagery/side_angles"
TERMINAL_STATES = {"complete", "source_missing", "label_inconsistent"}
T = TypeVar("T")


class DiskSafetyError(RuntimeError):
    """Raised before a source download would violate the configured free-space reserve."""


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


@dataclass(frozen=True)
class RemoteObject:
    name: str
    size: int
    generation: str
    md5_base64: str

    @property
    def video_id(self) -> str:
        return Path(self.name).stem

    def media_url(self, bucket: str) -> str:
        encoded = urllib.parse.quote(self.name, safe="/")
        return f"https://storage.googleapis.com/{bucket}/{encoded}"


@dataclass(frozen=True)
class QualityThresholds:
    minimum_dimension: int = 224
    minimum_stddev: float = 8.0
    black_mean: float = 5.0
    white_mean: float = 250.0
    minimum_laplacian_variance: float = 18.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def plan_frames(videos: list[VideoSource], max_frames_per_dish: int = 4) -> list[dict[str, Any]]:
    """Retain compatibility with manifest-index planning while enforcing dish grouping."""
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
    for dish_id, sources in sorted(by_dish.items()):
        selected = select_evenly(
            sorted(sources, key=lambda item: item.video_id), max_frames_per_dish
        )
        fractions = frame_fractions(len(selected))
        for source, fraction in zip(selected, fractions, strict=True):
            output.append(
                {
                    "example_id": source.example_id,
                    "dish_id": dish_id,
                    "video_id": source.video_id,
                    "video_path": source.path,
                    "timestamp_seconds": round(source.duration_seconds * fraction, 3),
                    "split": source.split,
                    "source_url": source.source_url,
                }
            )
    return output


def select_evenly(values: list[T], limit: int) -> list[T]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    if len(values) <= limit:
        return list(values)
    if limit == 1:
        return [values[len(values) // 2]]
    indexes = [round(index * (len(values) - 1) / (limit - 1)) for index in range(limit)]
    return [values[index] for index in indexes]


def frame_fractions(count: int) -> list[float]:
    if count <= 0:
        return []
    return [(index + 1) / (count + 1) for index in range(count)]


def evenly_spaced_dishes(dish_ids: list[str], limit: int | None) -> list[str]:
    ordered = sorted(dish_ids)
    if limit is None or limit >= len(ordered):
        return ordered
    return select_evenly(ordered, limit)


def _request_json(url: str, timeout: float, retries: int) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "FoodMini-v0.2-data-prep"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                value = json.load(response)
            if not isinstance(value, dict):
                raise ValueError("remote JSON response must be an object")
            return value
        except (OSError, urllib.error.URLError) as error:
            if attempt == retries:
                raise RuntimeError(f"request failed after {retries + 1} attempts: {url}") from error
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def list_remote_videos(
    dish_id: str,
    *,
    bucket: str = DEFAULT_BUCKET,
    prefix: str = DEFAULT_PREFIX,
    timeout: float = 60,
    retries: int = 3,
) -> list[RemoteObject]:
    object_prefix = f"{prefix}/{dish_id}/"
    query = urllib.parse.urlencode({"prefix": object_prefix})
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{query}"
    payload = _request_json(url, timeout, retries)
    objects: list[RemoteObject] = []
    for item in payload.get("items", []):
        name = str(item.get("name", ""))
        if not name.endswith(".h264"):
            continue
        objects.append(
            RemoteObject(
                name=name,
                size=int(item["size"]),
                generation=str(item["generation"]),
                md5_base64=str(item.get("md5Hash", "")),
            )
        )
    return sorted(objects, key=lambda item: item.video_id)


def download_resumable(
    source: RemoteObject,
    destination: Path,
    *,
    bucket: str = DEFAULT_BUCKET,
    timeout: float = 120,
    retries: int = 4,
) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if destination.exists():
        try:
            verify_download(destination, source)
            return source.size
        except OSError:
            destination.unlink()
    if partial.exists() and partial.stat().st_size > source.size:
        partial.unlink()
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        if not partial.exists() or partial.stat().st_size < source.size:
            command = [
                curl,
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                str(retries),
                "--retry-all-errors",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "60",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                source.media_url(bucket),
            ]
            try:
                subprocess.run(command, check=True)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"curl download failed: {source.name}") from error
        verify_download(partial, source)
        os.replace(partial, destination)
        return source.size
    for attempt in range(retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > source.size:
            partial.unlink()
            offset = 0
        headers = {"User-Agent": "FoodMini-v0.2-data-prep"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(source.media_url(bucket), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                append = offset > 0 and response.status == 206
                mode = "ab" if append else "wb"
                with partial.open(mode) as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
                    handle.flush()
                    os.fsync(handle.fileno())
            verify_download(partial, source)
            os.replace(partial, destination)
            return source.size
        except (OSError, urllib.error.URLError) as error:
            if attempt == retries:
                raise RuntimeError(f"download failed: {source.name}") from error
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def verify_download(path: Path, source: RemoteObject) -> None:
    if path.stat().st_size != source.size:
        raise OSError(f"downloaded {path.stat().st_size} bytes; expected {source.size}")
    if source.md5_base64:
        expected_md5 = base64.b64decode(source.md5_base64).hex()
        digest = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_md5:
            raise OSError("downloaded object MD5 does not match GCS metadata")


def probe_video(path: Path, timeout: float = 120) -> tuple[float, int | None, float | None]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=duration,nb_frames,nb_read_frames,avg_frame_rate,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    payload = json.loads(
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=timeout).stdout
    )
    stream = payload["streams"][0]
    frame_count_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    frame_count = int(frame_count_text) if str(frame_count_text).isdigit() else None
    rate_text = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    frame_rate: float | None = None
    if rate_text and rate_text != "0/0":
        numerator, denominator = rate_text.split("/")
        if float(denominator):
            frame_rate = float(numerator) / float(denominator)
    duration_text = stream.get("duration")
    duration = float(duration_text) if duration_text not in (None, "N/A") else 0.0
    if duration <= 0 and frame_count and frame_rate:
        duration = frame_count / frame_rate
    if duration <= 0:
        raise ValueError(f"unable to determine duration for {path}")
    return duration, frame_count, frame_rate


def extract_frame_atomic(video_path: Path, destination: Path, frame_index: int) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp{destination.suffix}")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select=eq(n\\,{frame_index})",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        "-pix_fmt",
        "yuvj420p",
        "-threads",
        "1",
        "-update",
        "1",
        "-y",
        str(temporary),
    ]
    subprocess.run(command, check=True)
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise ValueError("ffmpeg produced no frame")
    os.replace(temporary, destination)
    return destination.stat().st_size


def persist_frame_atomic(source: Path, destination: Path) -> int:
    """Copy one verified frame atomically, including across filesystem volumes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=destination.suffix, dir=destination.parent
    )
    try:
        with source.open("rb") as input_handle, os.fdopen(descriptor, "wb") as output_handle:
            shutil.copyfileobj(input_handle, output_handle)
            output_handle.flush()
            os.fsync(output_handle.fileno())
        os.replace(temporary_name, destination)
        persisted_bytes = destination.stat().st_size
        if persisted_bytes != source.stat().st_size:
            source_bytes = source.stat().st_size
            raise OSError(
                f"persisted frame size {persisted_bytes} does not match source {source_bytes}"
            )
        source.unlink()
        return persisted_bytes
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def laplacian_variance(image: Image.Image) -> float:
    pixels = list(image.convert("L").resize((96, 96)).tobytes())
    width = 96
    values: list[float] = []
    for row in range(1, width - 1):
        offset = row * width
        for column in range(1, width - 1):
            center = pixels[offset + column]
            values.append(
                float(
                    pixels[offset - width + column]
                    + pixels[offset + width + column]
                    + pixels[offset + column - 1]
                    + pixels[offset + column + 1]
                    - 4 * center
                )
            )
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def image_quality(
    path: Path, thresholds: QualityThresholds = QualityThresholds()
) -> tuple[bool, str, dict[str, float | int]]:
    try:
        with Image.open(path) as candidate:
            candidate.verify()
        with Image.open(path) as image:
            image.load()
            grayscale = image.convert("L")
            stats = ImageStat.Stat(grayscale)
            mean = float(stats.mean[0])
            deviation = float(stats.stddev[0])
            sharpness = laplacian_variance(grayscale)
            metrics: dict[str, float | int] = {
                "width": image.width,
                "height": image.height,
                "mean_luma": round(mean, 4),
                "luma_stddev": round(deviation, 4),
                "laplacian_variance": round(sharpness, 4),
            }
            if (
                image.width < thresholds.minimum_dimension
                or image.height < thresholds.minimum_dimension
            ):
                return False, "too_small", metrics
            if mean <= thresholds.black_mean:
                return False, "near_black", metrics
            if mean >= thresholds.white_mean:
                return False, "near_white", metrics
            if deviation < thresholds.minimum_stddev:
                return False, "low_contrast", metrics
            if sharpness < thresholds.minimum_laplacian_variance:
                return False, "severe_blur", metrics
            return True, "accepted", metrics
    except (OSError, ValueError) as error:
        return False, "corrupt", {"error_length": len(str(error))}


def label_fingerprint(record: V02TrainingRecord) -> str:
    encoded = json.dumps(
        {"target": record.target, "field_provenance": record.field_provenance},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    import hashlib

    return hashlib.sha256(encoded).hexdigest()


def labels_match_source(record: V02TrainingRecord, source: dict[str, Any]) -> bool:
    if record.task_type != V02TaskType.RECOGNITION_AND_MASS:
        return False
    expected = {str(name): float(mass) for name, mass in source["component_masses_g"].items()}
    actual = {str(item["name"]): float(item["mass_g"]) for item in record.target["foods"]}
    return actual == expected and source["source_split"] == "rgb_train"


def tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def require_download_capacity(
    path: Path, source_bytes: int, minimum_free_bytes: int, overhead_bytes: int = 64 * 1024 * 1024
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    available = shutil.disk_usage(path).free
    required = source_bytes + overhead_bytes + minimum_free_bytes
    if available < required:
        raise DiskSafetyError(
            f"source requires {required} free bytes including reserve; only {available} available"
        )


def process_exists(process_id: int) -> bool:
    return process_id > 0 and psutil.pid_exists(process_id)


def acquire_process_lock(state_path: Path) -> Path:
    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            owner = int(lock_path.read_text(encoding="utf-8").strip())
        except ValueError:
            owner = -1
        if process_exists(owner):
            raise RuntimeError(f"materializer state is locked by active PID {owner}")
        lock_path.unlink()
    descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
        handle.flush()
        os.fsync(handle.fileno())

    def release() -> None:
        try:
            if lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                lock_path.unlink()
        except FileNotFoundError:
            pass

    atexit.register(release)
    return lock_path


def build_training_manifest(
    baseline: list[V02TrainingRecord], state_records: list[dict[str, Any]], output: Path
) -> list[V02TrainingRecord]:
    non_food = [record for record in baseline if record.task_type == V02TaskType.NON_FOOD]
    measured = [
        V02TrainingRecord.from_dict(record)
        for state in state_records
        for record in state.get("accepted_records", [])
    ]
    combined = measured + non_food
    write_v02_training_records(output, combined)
    return combined


def summarize_state(state_records: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [item for item in state_records if item["status"] in TERMINAL_STATES]
    accepted = [
        frame
        for item in completed
        for frame in item.get("candidates", [])
        if frame["status"] == "accepted"
    ]
    candidates = [frame for item in completed for frame in item.get("candidates", [])]
    views = [len(item.get("accepted_records", [])) for item in completed]
    reasons: dict[str, int] = {}
    for frame in candidates:
        reasons[frame["status"]] = reasons.get(frame["status"], 0) + 1
    source_bytes = sum(int(item.get("source_bytes_downloaded", 0)) for item in completed)
    wall = [float(item["wall_seconds"]) for item in completed]
    selected_bytes = sum(int(frame.get("output_bytes", 0)) for frame in accepted)
    return {
        "processed_dishes": len(completed),
        "complete_dishes": sum(item["status"] == "complete" for item in completed),
        "source_missing_dishes": sum(item["status"] == "source_missing" for item in completed),
        "label_inconsistent_dishes": sum(
            item["status"] == "label_inconsistent" for item in completed
        ),
        "candidate_frames": len(candidates),
        "accepted_frames": len(accepted),
        "rejected_frames": len(candidates) - len(accepted),
        "rejection_breakdown": {
            key: value for key, value in sorted(reasons.items()) if key != "accepted"
        },
        "source_bytes_downloaded": source_bytes,
        "largest_source_object_bytes": max(
            (int(item.get("largest_source_object_bytes", 0)) for item in completed), default=0
        ),
        "peak_temporary_bytes": max(
            (int(item.get("peak_temporary_bytes", 0)) for item in completed), default=0
        ),
        "selected_image_bytes": selected_bytes,
        "average_selected_image_bytes": selected_bytes / len(accepted) if accepted else 0.0,
        "average_final_bytes_per_dish": selected_bytes / len(completed) if completed else 0.0,
        "average_accepted_views_per_dish": sum(views) / len(views) if views else 0.0,
        "median_accepted_views_per_dish": median(views) if views else 0.0,
        "average_wall_seconds_per_dish": sum(wall) / len(wall) if wall else 0.0,
        "wall_seconds": sum(wall),
    }


def process_dish(
    dish_id: str,
    base: V02TrainingRecord,
    source_label: dict[str, Any],
    *,
    image_dir: Path,
    work_dir: Path,
    bucket: str,
    prefix: str,
    max_views: int,
    dhash_threshold: int,
    phash_threshold: int,
    timeout: float,
    retries: int,
    minimum_free_bytes: int,
    probe_timeout: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    common: dict[str, Any] = {
        "dish_id": dish_id,
        "example_id": base.example_id,
        "source_revision": source_label["source_revision"],
        "source_split": source_label["source_split"],
        "measured_total_mass_g": source_label.get("measured_total_mass_g"),
        "label_fingerprint": label_fingerprint(base),
        "started_at": utc_now(),
        "candidates": [],
        "accepted_records": [],
        "source_bytes_downloaded": 0,
        "largest_source_object_bytes": 0,
        "peak_temporary_bytes": 0,
    }
    if source_label["source_revision"] != SOURCE_REVISION or not labels_match_source(
        base, source_label
    ):
        return {
            **common,
            "status": "label_inconsistent",
            "completed_at": utc_now(),
            "wall_seconds": time.perf_counter() - started,
        }
    objects = list_remote_videos(
        dish_id, bucket=bucket, prefix=prefix, timeout=timeout, retries=retries
    )
    selected = select_evenly(objects, max_views)
    if not selected:
        return {
            **common,
            "status": "source_missing",
            "completed_at": utc_now(),
            "wall_seconds": time.perf_counter() - started,
        }
    fractions = frame_fractions(len(selected))
    accepted_hashes: list[tuple[str, str, str]] = []
    dish_work = work_dir / dish_id
    dish_output = image_dir / dish_id
    dish_work.mkdir(parents=True, exist_ok=True)
    for source, fraction in zip(selected, fractions, strict=True):
        source_path = dish_work / f"{source.video_id}.h264"
        frame_path = dish_work / f"{source.video_id}.jpg"
        source_url = source.media_url(bucket)
        audit: dict[str, Any] = {
            "dish_id": dish_id,
            "video_id": source.video_id,
            "source_object": source.name,
            "source_url": source_url,
            "source_generation": source.generation,
            "source_bytes": source.size,
            "source_md5_base64": source.md5_base64,
            "timestamp_fraction": fraction,
        }
        try:
            require_download_capacity(dish_work, source.size, minimum_free_bytes)
            downloaded = download_resumable(
                source, source_path, bucket=bucket, timeout=timeout, retries=retries
            )
            common["source_bytes_downloaded"] += downloaded
            common["largest_source_object_bytes"] = max(
                common["largest_source_object_bytes"], source.size
            )
            common["peak_temporary_bytes"] = max(
                common["peak_temporary_bytes"], tree_bytes(dish_work)
            )
            duration, frame_count, frame_rate = probe_video(source_path, probe_timeout)
            if frame_count is None or frame_count <= 0:
                raise ValueError("ffprobe did not return a positive frame count")
            frame_index = min(frame_count - 1, max(0, round((frame_count - 1) * fraction)))
            timestamp = frame_index / frame_rate if frame_rate else duration * fraction
            output_bytes = extract_frame_atomic(source_path, frame_path, frame_index)
            common["peak_temporary_bytes"] = max(
                common["peak_temporary_bytes"], tree_bytes(dish_work)
            )
            passed, reason, quality = image_quality(frame_path)
            audit.update(
                {
                    "duration_seconds": round(duration, 6),
                    "frame_count": frame_count,
                    "frame_rate": frame_rate,
                    "timestamp_seconds": round(timestamp, 6),
                    "frame_index": frame_index,
                    "quality": quality,
                }
            )
            if not passed:
                audit["status"] = reason
                common["candidates"].append(audit)
                continue
            sha256 = sha256_file(frame_path)
            dhash = dhash_image(frame_path)
            phash = phash_image(frame_path)
            duplicate_status: str | None = None
            for prior_sha, prior_dhash, prior_phash in accepted_hashes:
                if sha256 == prior_sha:
                    duplicate_status = "duplicate"
                    break
                if (
                    hamming_distance(dhash, prior_dhash) <= dhash_threshold
                    or hamming_distance(phash, prior_phash) <= phash_threshold
                ):
                    duplicate_status = "near_duplicate"
                    break
            if duplicate_status:
                audit.update(
                    {"status": duplicate_status, "sha256": sha256, "dhash": dhash, "phash": phash}
                )
                common["candidates"].append(audit)
                continue
            accepted_hashes.append((sha256, dhash, phash))
            timestamp_ms = round(timestamp * 1000)
            stem = f"{dish_id}--{source.video_id}--{timestamp_ms}"
            final_path = dish_output / f"{stem}.jpg"
            final_path.parent.mkdir(parents=True, exist_ok=True)
            output_bytes = persist_frame_atomic(frame_path, final_path)
            record = V02TrainingRecord(
                example_id=f"n5k-mv-{stem}",
                task_type=base.task_type,
                image=final_path.as_posix(),
                image_sha256=sha256,
                source_dataset=base.source_dataset,
                licence=base.licence,
                provenance_url=source_url,
                group_id=base.group_id,
                target=base.target,
                field_provenance=base.field_provenance,
                source_metadata={
                    "dish_id": dish_id,
                    "source_split": source_label["source_split"],
                    "source_revision": source_label["source_revision"],
                    "source_video_id": source.video_id,
                    "source_video_object": source.name,
                    "source_video_generation": source.generation,
                    "source_video_md5_base64": source.md5_base64,
                    "frame_timestamp_seconds": round(timestamp, 6),
                    "frame_index": audit["frame_index"],
                    "measured_total_mass_g": source_label.get("measured_total_mass_g"),
                    "dhash": dhash,
                    "phash": phash,
                },
            )
            if record.validate():
                raise ValueError("generated training record failed validation")
            common["accepted_records"].append(record.to_dict())
            audit.update(
                {
                    "status": "accepted",
                    "sha256": sha256,
                    "dhash": dhash,
                    "phash": phash,
                    "output": final_path.as_posix(),
                    "output_bytes": output_bytes,
                }
            )
            common["candidates"].append(audit)
        except (
            OSError,
            ValueError,
            RuntimeError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as error:
            if isinstance(error, DiskSafetyError):
                raise
            audit.update({"status": "source_error", "error": str(error)[:500]})
            common["candidates"].append(audit)
        finally:
            source_path.unlink(missing_ok=True)
            source_path.with_suffix(source_path.suffix + ".part").unlink(missing_ok=True)
            frame_path.unlink(missing_ok=True)
    for partial in dish_work.glob("*.part"):
        partial.unlink(missing_ok=True)
    try:
        dish_work.rmdir()
    except OSError:
        pass
    return {
        **common,
        "status": "complete",
        "completed_at": utc_now(),
        "wall_seconds": time.perf_counter() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-records", type=Path, default=Path("data/training/v02_train.jsonl")
    )
    parser.add_argument(
        "--source-labels",
        type=Path,
        default=Path("data/manifests/frozen_v0_1/nutrition5k_train.jsonl"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/training/v02_train_multiview.jsonl")
    )
    parser.add_argument(
        "--image-dir", type=Path, default=Path("data/derived/nutrition5k_multiview")
    )
    parser.add_argument(
        "--work-dir", type=Path, default=Path("data/derived/nutrition5k_multiview_work")
    )
    parser.add_argument(
        "--state", type=Path, default=Path("artifacts/v0.2/low_disk_multiview_state.jsonl")
    )
    parser.add_argument(
        "--candidate-audit", type=Path, default=Path("artifacts/v0.2/multiview_candidates.jsonl")
    )
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--max-views", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dhash-threshold", type=int, default=5)
    parser.add_argument("--phash-threshold", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--minimum-free-gib", type=float, default=6.0)
    parser.add_argument("--probe-timeout", type=float, default=120.0)
    parser.add_argument(
        "--retry-source-errors",
        action="store_true",
        help="retry only zero-view dishes whose recorded candidates are all source_error",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise ValueError("network materialization requires explicit --execute")
    if not 1 <= args.max_views <= 4:
        raise ValueError("--max-views must be from 1 to 4")
    acquire_process_lock(args.state)

    baseline = read_v02_training_records(args.training_records)
    measured = {
        record.group_id.removeprefix("n5k-"): record
        for record in baseline
        if record.source_dataset == "Nutrition5k"
    }
    source_labels = {
        str(item["example_id"]).removeprefix("n5k-"): item
        for item in read_jsonl_objects(args.source_labels)
    }
    if set(measured) != set(source_labels):
        raise ValueError("training and frozen source-label dish sets differ")
    selected_dishes = evenly_spaced_dishes(list(measured), args.limit)
    existing = read_jsonl_objects(args.state) if args.state.exists() else []
    state = {str(item["dish_id"]): item for item in existing}
    if args.retry_source_errors:
        retry_dishes = {
            dish_id
            for dish_id, item in state.items()
            if item.get("status") == "complete"
            and not item.get("accepted_records")
            and item.get("candidates")
            and all(
                candidate.get("status") == "source_error"
                for candidate in item["candidates"]
            )
        }
        for dish_id in retry_dishes:
            state.pop(dish_id)
        print(
            json.dumps(
                {
                    "retry_source_error_dishes": len(retry_dishes),
                    "dish_ids": sorted(retry_dishes),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    for position, dish_id in enumerate(selected_dishes, 1):
        if state.get(dish_id, {}).get("status") in TERMINAL_STATES:
            continue
        state[dish_id] = process_dish(
            dish_id,
            measured[dish_id],
            source_labels[dish_id],
            image_dir=args.image_dir,
            work_dir=args.work_dir,
            bucket=args.bucket,
            prefix=args.prefix,
            max_views=args.max_views,
            dhash_threshold=args.dhash_threshold,
            phash_threshold=args.phash_threshold,
            timeout=args.timeout,
            retries=args.retries,
            minimum_free_bytes=round(args.minimum_free_gib * 1024**3),
            probe_timeout=args.probe_timeout,
        )
        ordered_state = [state[key] for key in sorted(state)]
        write_jsonl_objects(args.state, ordered_state)
        write_jsonl_objects(
            args.candidate_audit,
            (candidate for item in ordered_state for candidate in item.get("candidates", [])),
        )
        print(
            json.dumps(
                {
                    "dish": dish_id,
                    "position": position,
                    "selected_dishes": len(selected_dishes),
                    "status": state[dish_id]["status"],
                    "accepted": len(state[dish_id].get("accepted_records", [])),
                    "summary": summarize_state(ordered_state),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    ordered_state = [state[key] for key in sorted(state)]
    combined = build_training_manifest(baseline, ordered_state, args.output)
    summary = summarize_state(ordered_state)
    summary.update(
        {
            "output": args.output.as_posix(),
            "training_records": len(combined),
            "non_food_records": sum(
                record.task_type == V02TaskType.NON_FOOD for record in combined
            ),
        }
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

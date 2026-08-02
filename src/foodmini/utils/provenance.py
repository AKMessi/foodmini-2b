"""Reproducible run provenance without requiring GPU libraries."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from foodmini.utils.hashing import sha256_file


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=5
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_environment() -> tuple[str | None, str | None, str | None]:
    try:
        import torch
    except ImportError:
        return None, None, None
    gpu_name = None
    try:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except (RuntimeError, AssertionError):
        pass
    return str(torch.__version__), getattr(torch.version, "cuda", None), gpu_name


@dataclass
class RunProvenance:
    git_commit: str | None
    git_dirty: bool | None
    model_identifier: str
    model_revision: str
    dataset_manifest_checksum: str | None
    configuration_checksum: str | None
    python_version: str
    operating_system: str
    pytorch_version: str | None
    cuda_version: str | None
    gpu_name: str | None
    transformers_version: str | None
    peft_version: str | None
    trl_version: str | None
    bitsandbytes_version: str | None
    start_timestamp: str
    end_timestamp: str | None
    random_seed: int
    estimated_compute_cost_usd: float | None

    def finish(self, *, estimated_compute_cost_usd: float | None = None) -> None:
        self.end_timestamp = _now()
        self.estimated_compute_cost_usd = estimated_compute_cost_usd

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def collect_provenance(
    *,
    model_identifier: str,
    model_revision: str,
    manifest_path: str | Path | None,
    config_path: str | Path | None,
    random_seed: int,
) -> RunProvenance:
    torch_version, cuda_version, gpu_name = _torch_environment()
    status = _git("status", "--porcelain")
    return RunProvenance(
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=None if status is None else bool(status),
        model_identifier=model_identifier,
        model_revision=model_revision,
        dataset_manifest_checksum=(sha256_file(Path(manifest_path)) if manifest_path else None),
        configuration_checksum=(sha256_file(Path(config_path)) if config_path else None),
        python_version=platform.python_version(),
        operating_system=platform.platform(),
        pytorch_version=torch_version,
        cuda_version=cuda_version,
        gpu_name=gpu_name,
        transformers_version=_version("transformers"),
        peft_version=_version("peft"),
        trl_version=_version("trl"),
        bitsandbytes_version=_version("bitsandbytes"),
        start_timestamp=_now(),
        end_timestamp=None,
        random_seed=random_seed,
        estimated_compute_cost_usd=None,
    )

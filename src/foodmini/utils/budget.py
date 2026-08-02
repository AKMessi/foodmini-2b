"""RunPod budget calculations and graceful stop signalling."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


class BudgetConfigurationError(ValueError):
    pass


def parse_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise BudgetConfigurationError("POD_START_TIMESTAMP must be ISO-8601") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _positive_float(name: str, raw: str | None) -> float:
    if raw is None or not raw.strip():
        raise BudgetConfigurationError(f"{name} is required")
    try:
        value = float(raw)
    except ValueError as error:
        raise BudgetConfigurationError(f"{name} must be numeric") from error
    if value <= 0:
        raise BudgetConfigurationError(f"{name} must be greater than zero")
    return value


def _nonnegative_float(name: str, raw: str | None) -> float:
    if raw is None or not raw.strip():
        raise BudgetConfigurationError(f"{name} is required")
    try:
        value = float(raw)
    except ValueError as error:
        raise BudgetConfigurationError(f"{name} must be numeric") from error
    if value < 0:
        raise BudgetConfigurationError(f"{name} cannot be negative")
    return value


@dataclass(frozen=True)
class BudgetPolicy:
    hourly_usd: float
    max_compute_usd: float
    protected_reserve_usd: float
    pod_start_timestamp: datetime

    @classmethod
    def from_environment(cls, env: dict[str, str] | None = None) -> BudgetPolicy:
        values = os.environ if env is None else env
        maximum = _positive_float("MAX_COMPUTE_USD", values.get("MAX_COMPUTE_USD"))
        reserve = _nonnegative_float("PROTECTED_RESERVE_USD", values.get("PROTECTED_RESERVE_USD"))
        if maximum > 6.50:
            raise BudgetConfigurationError("MAX_COMPUTE_USD cannot exceed the USD 6.50 ceiling")
        if reserve < 1.50:
            raise BudgetConfigurationError("PROTECTED_RESERVE_USD must preserve at least USD 1.50")
        if maximum + reserve > 8.0:
            raise BudgetConfigurationError(
                "compute ceiling plus protected reserve cannot exceed the USD 8 balance"
            )
        return cls(
            hourly_usd=_positive_float("GPU_HOURLY_USD", values.get("GPU_HOURLY_USD")),
            max_compute_usd=maximum,
            protected_reserve_usd=reserve,
            pod_start_timestamp=parse_timestamp(values.get("POD_START_TIMESTAMP", "")),
        )

    def snapshot(self, now: datetime | None = None) -> BudgetSnapshot:
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        if current.timestamp() + 300 < self.pod_start_timestamp.timestamp():
            raise BudgetConfigurationError("POD_START_TIMESTAMP is implausibly in the future")
        elapsed_hours = max(0.0, (current - self.pod_start_timestamp).total_seconds() / 3600)
        cost = elapsed_hours * self.hourly_usd
        remaining_usd = max(0.0, self.max_compute_usd - cost)
        return BudgetSnapshot(
            timestamp=current.astimezone(timezone.utc).isoformat(),
            elapsed_hours=elapsed_hours,
            estimated_cost_usd=cost,
            remaining_compute_usd=remaining_usd,
            permitted_remaining_hours=remaining_usd / self.hourly_usd,
            stop_requested=cost >= self.max_compute_usd,
        )

    def projected_stage_cost(self, hours: float) -> float:
        if hours < 0:
            raise ValueError("projected hours cannot be negative")
        return hours * self.hourly_usd


@dataclass(frozen=True)
class BudgetSnapshot:
    timestamp: str
    elapsed_hours: float
    estimated_cost_usd: float
    remaining_compute_usd: float
    permitted_remaining_hours: float
    stop_requested: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def append_cost_log(path: str | Path, snapshot: BudgetSnapshot) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(snapshot.to_dict(), sort_keys=True) + "\n")


def write_stop_request(path: str | Path, snapshot: BudgetSnapshot) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(snapshot.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

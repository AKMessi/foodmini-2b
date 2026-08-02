from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from foodmini.utils.budget import BudgetConfigurationError, BudgetPolicy


def test_budget_calculation() -> None:
    policy = BudgetPolicy.from_environment(
        {
            "GPU_HOURLY_USD": "0.69",
            "MAX_COMPUTE_USD": "6.50",
            "PROTECTED_RESERVE_USD": "1.50",
            "POD_START_TIMESTAMP": "2026-08-02T00:00:00Z",
        }
    )
    snapshot = policy.snapshot(datetime(2026, 8, 2, 1, tzinfo=timezone.utc))
    assert snapshot.estimated_cost_usd == pytest.approx(0.69)
    assert snapshot.permitted_remaining_hours == pytest.approx((6.50 - 0.69) / 0.69)


@pytest.mark.parametrize(
    "change",
    [
        {"GPU_HOURLY_USD": ""},
        {"GPU_HOURLY_USD": "bad"},
        {"MAX_COMPUTE_USD": "7"},
        {"PROTECTED_RESERVE_USD": "1"},
        {"POD_START_TIMESTAMP": "not-a-date"},
    ],
)
def test_budget_rejects_unsafe_configuration(change) -> None:
    environment = {
        "GPU_HOURLY_USD": "0.69",
        "MAX_COMPUTE_USD": "6.50",
        "PROTECTED_RESERVE_USD": "1.50",
        "POD_START_TIMESTAMP": "2026-08-02T00:00:00Z",
    }
    environment.update(change)
    with pytest.raises(BudgetConfigurationError):
        BudgetPolicy.from_environment(environment)


def test_budget_guard_warns_and_reserves_checkpoint_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import budget_guard

    start = datetime.now(timezone.utc) - timedelta(hours=7.4)
    monkeypatch.setenv("GPU_HOURLY_USD", "0.70")
    monkeypatch.setenv("MAX_COMPUTE_USD", "5.80")
    monkeypatch.setenv("PROTECTED_RESERVE_USD", "1.50")
    monkeypatch.setenv("POD_START_TIMESTAMP", start.isoformat())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "budget_guard.py",
            "--log",
            str(tmp_path / "cost.jsonl"),
            "--stop-request",
            str(tmp_path / "stop.json"),
            "--checkpoint-buffer-usd",
            "0.70",
        ],
    )

    assert budget_guard.main() == 3
    output = capsys.readouterr().out
    assert "70% SPEND THRESHOLD REACHED" in output
    assert "USD 5.80 CEILING" in output
    assert (tmp_path / "stop.json").is_file()

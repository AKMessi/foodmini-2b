from __future__ import annotations

from datetime import datetime, timezone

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

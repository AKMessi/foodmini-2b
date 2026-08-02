"""State machine preventing false smoke-test success claims."""

from __future__ import annotations

from dataclasses import dataclass, field

REQUIRED_GATES = (
    "images_loaded",
    "model_loaded",
    "module_inspected",
    "lora_targets_discovered",
    "forward",
    "backward",
    "bounded_stop",
    "adapter_saved",
    "adapter_reloaded",
    "checkpoint_saved",
    "checkpoint_resumed",
    "training_task_generation",
    "structured_generation",
)


@dataclass
class SmokeLifecycle:
    gates: dict[str, bool] = field(default_factory=lambda: {name: False for name in REQUIRED_GATES})
    schema_valid_generation_rate: float = 0.0
    training_task_schema_valid_rate: float = 0.0
    non_food_correct: int = 0
    non_food_total: int = 0
    peak_vram_mb: float | None = None
    peak_host_memory_mb: float | None = None
    elapsed_seconds: float | None = None
    estimated_cost_usd: float | None = None

    def mark(self, gate: str) -> None:
        if gate not in self.gates:
            raise KeyError(f"unknown smoke gate: {gate}")
        self.gates[gate] = True

    def failures(self) -> list[str]:
        failures = [name for name, passed in self.gates.items() if not passed]
        if self.schema_valid_generation_rate != 1.0:
            failures.append("schema_valid_generation_rate_not_100_percent")
        if self.training_task_schema_valid_rate != 1.0:
            failures.append("training_task_schema_valid_rate_not_100_percent")
        if self.non_food_total != 8 or self.non_food_correct < 6:
            failures.append("non_food_rejection_below_6_of_8")
        if self.peak_vram_mb is None:
            failures.append("peak_vram_not_recorded")
        if self.peak_host_memory_mb is None:
            failures.append("peak_host_memory_not_recorded")
        if self.elapsed_seconds is None:
            failures.append("elapsed_time_not_recorded")
        if self.estimated_cost_usd is None or self.estimated_cost_usd > 0.69:
            failures.append("cost_not_recorded_or_above_0_69")
        return failures

    @property
    def passed(self) -> bool:
        return not self.failures()

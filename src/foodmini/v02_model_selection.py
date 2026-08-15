"""Hard gates and deterministic lexicographic checkpoint ranking for v0.2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateMetrics:
    checkpoint: str
    canonical_recall: float
    canonical_f1: float
    canonical_precision: float
    food_acceptance: float
    non_food_rejection: float
    mass_mae_g: float
    total_mass_mae_g: float
    semantic_validity: float
    validation_loss: float
    repetition_rate: float = 0.0
    truncation_rate: float = 0.0
    component_hallucination_rate: float = 0.0


def rejection_reasons(
    candidate: CandidateMetrics, baseline: CandidateMetrics | None = None
) -> list[str]:
    reasons: list[str] = []
    if candidate.food_acceptance < 0.90:
        reasons.append("food_collapse")
    if candidate.non_food_rejection < 0.90:
        reasons.append("non_food_collapse")
    if candidate.semantic_validity < 0.99:
        reasons.append("schema_instability")
    if candidate.repetition_rate > 0.01:
        reasons.append("repetition")
    if candidate.truncation_rate > 0.01:
        reasons.append("truncation")
    if baseline is not None:
        if candidate.component_hallucination_rate > max(
            0.10, baseline.component_hallucination_rate * 1.5
        ):
            reasons.append("component_hallucination_explosion")
        if candidate.mass_mae_g > baseline.mass_mae_g * 1.20:
            reasons.append("major_mass_regression")
    return reasons


def rank_candidates(
    candidates: list[CandidateMetrics], baseline: CandidateMetrics | None = None
) -> list[CandidateMetrics]:
    accepted = [item for item in candidates if not rejection_reasons(item, baseline)]
    return sorted(
        accepted,
        key=lambda item: (
            -item.canonical_recall,
            -item.canonical_f1,
            -item.canonical_precision,
            -item.food_acceptance,
            -item.non_food_rejection,
            item.mass_mae_g,
            item.total_mass_mae_g,
            -item.semantic_validity,
            item.validation_loss,
            item.checkpoint,
        ),
    )

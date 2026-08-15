"""Deterministic multi-label failure classification for FoodMini predictions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from foodmini.canonical_foods import FoodCanonicalizer, normalize_food_name

FAILURE_CATEGORIES = (
    "correct",
    "food_false_negative",
    "non_food_false_positive",
    "component_omitted",
    "component_hallucinated",
    "wrong_component_identity",
    "synonym_canonicalization_only_mismatch",
    "component_over_segmentation",
    "component_under_segmentation",
    "mass_overestimate",
    "mass_underestimate",
    "tiny_component_instability",
    "nutrition_resolution_failure",
    "schema_failure",
    "truncation",
    "repetition",
    "image_ingestion_failure",
    "runtime_failure",
)


@dataclass(frozen=True)
class FailureInput:
    expected_is_food: bool
    predicted_is_food: bool | None
    expected_components: dict[str, float]
    predicted_components: dict[str, float]
    schema_valid: bool = True
    truncated: bool = False
    repeated: bool = False
    image_ingestion_ok: bool = True
    runtime_ok: bool = True
    nutrition_unresolved: bool = False


def classify_failures(
    item: FailureInput, canonicalizer: FoodCanonicalizer, *, mass_tolerance: float = 0.25
) -> tuple[str, ...]:
    failures: set[str] = set()
    if not item.runtime_ok:
        failures.add("runtime_failure")
    if not item.image_ingestion_ok:
        failures.add("image_ingestion_failure")
    if not item.schema_valid:
        failures.add("schema_failure")
    if item.truncated:
        failures.add("truncation")
    if item.repeated:
        failures.add("repetition")
    if item.nutrition_unresolved:
        failures.add("nutrition_resolution_failure")
    if item.expected_is_food and item.predicted_is_food is False:
        failures.add("food_false_negative")
    if not item.expected_is_food and item.predicted_is_food is True:
        failures.add("non_food_false_positive")

    expected = {normalize_food_name(key): value for key, value in item.expected_components.items()}
    predicted = {
        normalize_food_name(key): value for key, value in item.predicted_components.items()
    }
    missing = set(expected) - set(predicted)
    extra = set(predicted) - set(expected)
    remaining_missing = set(missing)
    remaining_extra = set(extra)
    canonical_pairs: list[tuple[str, str]] = []
    for expected_name in sorted(missing):
        expected_id = canonicalizer.resolve(expected_name).canonical_id
        if expected_id is None:
            continue
        match = next(
            (
                predicted_name
                for predicted_name in sorted(remaining_extra)
                if canonicalizer.resolve(predicted_name).canonical_id == expected_id
            ),
            None,
        )
        if match is not None:
            canonical_pairs.append((expected_name, match))
            remaining_missing.remove(expected_name)
            remaining_extra.remove(match)
    if canonical_pairs:
        failures.add("synonym_canonicalization_only_mismatch")
    if remaining_missing:
        failures.add("component_omitted")
    if remaining_extra:
        failures.add("component_hallucinated")
    if remaining_missing and remaining_extra:
        failures.add("wrong_component_identity")
    if len(predicted) > len(expected) and extra:
        failures.add("component_over_segmentation")
    if len(predicted) < len(expected) and missing:
        failures.add("component_under_segmentation")

    matched_pairs = [(name, name) for name in sorted(set(expected) & set(predicted))]
    matched_pairs.extend(canonical_pairs)
    for expected_name, predicted_name in matched_pairs:
        truth = expected[expected_name]
        estimate = predicted[predicted_name]
        if truth < 20 and truth > 0 and abs(estimate - truth) / truth > 1:
            failures.add("tiny_component_instability")
        if estimate > truth * (1 + mass_tolerance):
            failures.add("mass_overestimate")
        if estimate < truth * (1 - mass_tolerance):
            failures.add("mass_underestimate")
    if not failures:
        failures.add("correct")
    return tuple(category for category in FAILURE_CATEGORIES if category in failures)


def summarize_failures(classifications: list[tuple[str, ...]]) -> dict[str, float]:
    counts = Counter(
        category for labels in classifications for category in labels if category != "correct"
    )
    denominator = len(classifications)
    return {key: value / denominator for key, value in counts.most_common()} if denominator else {}

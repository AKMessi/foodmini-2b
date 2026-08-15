"""Conservative, deterministic food-name canonicalization."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_food_name(value: str) -> str:
    return " ".join(NON_ALNUM.sub(" ", value.casefold()).split())


@dataclass(frozen=True)
class Resolution:
    source_name: str
    normalized_name: str
    canonical_id: str | None
    status: str
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComponentMetrics:
    precision: float
    recall: float
    f1: float
    true_positive: int
    predicted_count: int
    expected_count: int


class FoodCanonicalizer:
    def __init__(self, aliases: dict[str, tuple[str, ...]], canonical_ids: set[str]) -> None:
        self.aliases = {normalize_food_name(key): value for key, value in aliases.items()}
        self.canonical_ids = frozenset(canonical_ids)
        unknown = sorted({item for values in aliases.values() for item in values} - canonical_ids)
        if unknown:
            raise ValueError(f"aliases reference unknown canonical IDs: {', '.join(unknown)}")

    @classmethod
    def from_files(cls, foods_path: Path, aliases_path: Path) -> FoodCanonicalizer:
        foods_data: dict[str, Any] = json.loads(foods_path.read_text(encoding="utf-8"))
        aliases_data: dict[str, Any] = json.loads(aliases_path.read_text(encoding="utf-8"))
        ids = {str(item["id"]) for item in foods_data["foods"]}
        aliases = {
            str(key): tuple(map(str, values)) for key, values in aliases_data["aliases"].items()
        }
        return cls(aliases, ids)

    def resolve(self, name: str) -> Resolution:
        normalized = normalize_food_name(name)
        candidates = self.aliases.get(normalized, ())
        if not candidates:
            return Resolution(name, normalized, None, "unresolved")
        if len(candidates) > 1:
            return Resolution(name, normalized, None, "ambiguous", candidates)
        return Resolution(name, normalized, candidates[0], "resolved", candidates)


def _scores(expected: Counter[str], predicted: Counter[str]) -> ComponentMetrics:
    true_positive = sum((expected & predicted).values())
    predicted_count = sum(predicted.values())
    expected_count = sum(expected.values())
    precision = true_positive / predicted_count if predicted_count else float(expected_count == 0)
    recall = true_positive / expected_count if expected_count else float(predicted_count == 0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return ComponentMetrics(precision, recall, f1, true_positive, predicted_count, expected_count)


def strict_component_metrics(expected: list[str], predicted: list[str]) -> ComponentMetrics:
    return _scores(
        Counter(map(normalize_food_name, expected)), Counter(map(normalize_food_name, predicted))
    )


def canonical_component_metrics(
    expected: list[str], predicted: list[str], canonicalizer: FoodCanonicalizer
) -> dict[str, float | int]:
    expected_resolutions = [canonicalizer.resolve(item) for item in expected]
    predicted_resolutions = [canonicalizer.resolve(item) for item in predicted]
    expected_ids = Counter(
        item.canonical_id for item in expected_resolutions if item.canonical_id is not None
    )
    predicted_ids = Counter(
        item.canonical_id for item in predicted_resolutions if item.canonical_id is not None
    )
    score = _scores(expected_ids, predicted_ids)
    all_resolutions = expected_resolutions + predicted_resolutions
    denominator = len(all_resolutions)
    unresolved = sum(item.status == "unresolved" for item in all_resolutions)
    ambiguous = sum(item.status == "ambiguous" for item in all_resolutions)
    return {
        "precision": score.precision,
        "recall": score.recall,
        "f1": score.f1,
        "true_positive": score.true_positive,
        "predicted_count": score.predicted_count,
        "expected_count": score.expected_count,
        "unresolved_name_rate": unresolved / denominator if denominator else 0.0,
        "ambiguous_resolution_rate": ambiguous / denominator if denominator else 0.0,
    }

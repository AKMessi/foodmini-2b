"""Small deterministic food-name lookup and mass scaling."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

NUTRIENTS = ("calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fibre_g")


def normalize_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", normalized.lower()).split())


@dataclass(frozen=True)
class NutritionResult:
    totals: dict[str, float]
    resolved: tuple[dict[str, Any], ...]
    unresolved_foods: tuple[str, ...]


@dataclass(frozen=True)
class NutritionReference:
    entries: tuple[dict[str, Any], ...]
    source: str
    _index: dict[tuple[str, str], dict[str, Any]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        index: dict[tuple[str, str], dict[str, Any]] = {}
        for entry in self.entries:
            state = normalize_name(str(entry["state"]))
            names = [entry["name"], *entry.get("aliases", [])]
            for name in names:
                key = (normalize_name(str(name)), state)
                if key in index:
                    raise ValueError(f"duplicate nutrition alias/state: {key}")
                index[key] = entry
        object.__setattr__(self, "_index", index)

    def lookup(self, food_name: str, state: str) -> dict[str, Any] | None:
        return self._index.get((normalize_name(food_name), normalize_name(state)))

    def calculate(self, components: list[dict[str, Any]]) -> NutritionResult:
        totals = {name: 0.0 for name in NUTRIENTS}
        resolved: list[dict[str, Any]] = []
        unresolved: list[str] = []
        for component in components:
            name = str(component["name"])
            state = str(component.get("state", "cooked"))
            mass = float(component["mass_g"])
            if mass < 0:
                raise ValueError("mass_g cannot be negative")
            entry = self.lookup(name, state)
            if entry is None:
                unresolved.append(name)
                continue
            scaled = {
                nutrient: round(float(entry["per_100g"][nutrient]) * mass / 100.0, 3)
                for nutrient in NUTRIENTS
            }
            for nutrient, value in scaled.items():
                totals[nutrient] += value
            resolved.append(
                {
                    "input_name": name,
                    "canonical_name": entry["name"],
                    "state": entry["state"],
                    "mass_g": mass,
                    "nutrition": scaled,
                    "source": entry.get("source", self.source),
                }
            )
        return NutritionResult(
            totals={name: round(value, 3) for name, value in totals.items()},
            resolved=tuple(resolved),
            unresolved_foods=tuple(unresolved),
        )


def load_reference(path: str | Path) -> NutritionReference:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return NutritionReference(entries=tuple(value["entries"]), source=value["source"])

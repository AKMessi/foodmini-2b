"""Deterministic multi-stage USDA FoodData Central entity-linker and app enricher.

Fixes the 26.96% coverage failure in v0.1 without ever fabricating nutrition:
1. Canonical normalization + singularization + parenthetical state extraction.
2. Curated alias expansion for common culinary / Nutrition5k names.
3. Head-noun-aware IDF token + character-trigram scoring over USDA Foundation,
   SR Legacy, and FNDDS public-domain records.
4. Density-consistent tie-breaking: close USDA storage/packaging variants
   (e.g. refrigerated vs shelf-stable almond milk within 15% kcal/100g) resolve
   deterministically instead of falsely abstaining, while genuinely ambiguous
   density conflicts still abstain cleanly.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from foodmini.evaluation.calibration import v2_mass_to_bucket
from foodmini.evaluation.conformal import (
    ConformalInterval,
    LogConformalCalibration,
    MondrianConformalCalibration,
    interval_for_prediction,
    log_interval_for_prediction,
    mondrian_interval_for_prediction,
)
from foodmini.nutrition.grounding import NUTRIENTS, normalize_name

KNOWN_STATES = (
    "raw",
    "cooked",
    "roasted",
    "grilled",
    "fried",
    "baked",
    "boiled",
    "steamed",
    "canned",
    "dried",
    "frozen",
)

STATE_PARSE_ORDER = (
    "canned",
    "frozen",
    "dried",
    "fried",
    "baked",
    "roasted",
    "grilled",
    "boiled",
    "steamed",
    "cooked",
    "raw",
)

COMPOSITE_NOISE_TOKENS = frozenset(
    {
        "topping",
        "salad",
        "soup",
        "pie",
        "cake",
        "breaded",
        "battered",
        "coated",
        "roll",
        "stuffed",
        "baby",
        "fast",
        "restaurant",
        "bean",
        "omelet",
        "margarine",
        "oil",
        "butter",
        "cheese",
        "meat",
        "vegetable",
        "gravy",
        "sauce",
        "syrup",
        "sweetened",
        "imitation",
        "cracker",
        "chip",
        "dip",
        "dressing",
        "sandwich",
        "burrito",
        "taco",
        "casserole",
        "stew",
        "curry",
        "koyadofu",
        "fermented",
        "candied",
        "juice",
        "nectar",
        "jam",
        "jelly",
        "puree",
        "powder",
        "flour",
        "bran",
        "germ",
        "fat",
        "free",
        "skin",
        "muscadine",
        "uncooked",
        "unprepared",
        "dried",
        "dehydrated",
        "rendered",
        "souffle",
        "glutinous",
    }
)


def _detect_entry_state(description: str, fallback: str = "as_published") -> str:
    lowered = description.lower()
    if re.search(r"\b(uncooked|unprepared)\b", lowered):
        return "raw"
    for state in STATE_PARSE_ORDER:
        if re.search(rf"\b{state}\b", lowered):
            return state
    norm_fb = normalize_name(fallback)
    return norm_fb if norm_fb in KNOWN_STATES else "as_published"

STOP_TOKENS = frozenset(
    {
        "with",
        "without",
        "and",
        "or",
        "in",
        "of",
        "on",
        "the",
        "a",
        "an",
        "plain",
        "unsweetened",
        "refrigerated",
        "shelf",
        "stable",
        "fresh",
        "whole",
        "sliced",
        "diced",
        "chopped",
        "prepared",
        "nfs",
        "ns",
    }
)

#: Deterministic culinary aliases -> (canonical query phrase, preferred default state).
CULINARY_ALIASES: dict[str, tuple[str, str | None]] = {
    "apple": ("apples", "raw"),
    "banana": ("bananas", "raw"),
    "berries": ("blueberries", "raw"),
    "mixed berries": ("blueberries", "raw"),
    "blackberries": ("blackberries", "raw"),
    "blueberries": ("blueberries", "raw"),
    "raspberries": ("raspberries", "raw"),
    "strawberries": ("strawberries", "raw"),
    "cantaloupe": ("melons cantaloupe", "raw"),
    "watermelon": ("watermelon", "raw"),
    "pineapple": ("pineapple", "raw"),
    "grapes": ("grapes", "raw"),
    "mandarin oranges": ("tangerines mandarin oranges", "raw"),
    "orange": ("oranges", "raw"),
    "oranges": ("oranges", "raw"),
    "carrot": ("carrots", "raw"),
    "carrots": ("carrots", "raw"),
    "broccoli": ("broccoli", "raw"),
    "cauliflower": ("cauliflower", "raw"),
    "celery": ("celery", "raw"),
    "cherry tomatoes": ("tomatoes grape", "raw"),
    "tomatoes": ("tomatoes", "raw"),
    "tomato": ("tomatoes", "raw"),
    "spinach": ("spinach", "raw"),
    "arugula": ("arugula", "raw"),
    "mixed greens": ("lettuce", "raw"),
    "lettuce": ("lettuce", "raw"),
    "kale": ("kale", "raw"),
    "chard": ("chard swiss", "raw"),
    "cucumber": ("cucumber", "raw"),
    "bell peppers": ("peppers sweet", "raw"),
    "onions": ("onions", "raw"),
    "garlic": ("garlic", "raw"),
    "avocado": ("avocados", "raw"),
    "olives": ("olives", "canned"),
    "corn on the cob": ("corn sweet yellow", "boiled"),
    "corn": ("corn sweet yellow", "boiled"),
    "potatoes": ("potatoes flesh skin", "baked"),
    "roasted potatoes": ("potatoes roasted", "roasted"),
    "hash browns": ("potatoes hash brown home prepared", "as_published"),
    "sweet potato": ("sweet potato", "baked"),
    "yam": ("sweet potato", "baked"),
    "white rice": ("rice white", "cooked"),
    "brown rice": ("rice brown", "cooked"),
    "country rice": ("rice brown", "cooked"),
    "wild rice": ("wild rice", "cooked"),
    "fried rice": ("fried rice", "as_published"),
    "rice": ("rice white", "cooked"),
    "quinoa": ("quinoa", "cooked"),
    "wheat berry": ("wheat bulgur", "cooked"),
    "millet": ("millet", "cooked"),
    "couscous": ("couscous", "cooked"),
    "oatmeal": ("cereals oats regular", "cooked"),
    "pasta": ("pasta", "cooked"),
    "rice noodles": ("noodles rice", "cooked"),
    "bread": ("bread whole wheat", "as_published"),
    "white bread": ("bread white", "as_published"),
    "wheat bread": ("bread whole wheat", "as_published"),
    "toast": ("bread white toasted", "as_published"),
    "almonds": ("nuts almonds", "raw"),
    "walnuts": ("nuts walnuts", "raw"),
    "peanuts": ("peanuts", "roasted"),
    "egg whites": ("egg white fresh", "raw"),
    "egg yolks": ("egg yolk", "cooked"),
    "scrambled eggs": ("egg whole scrambled", "cooked"),
    "eggs": ("egg whole", "cooked"),
    "egg": ("egg whole", "cooked"),
    "chicken": ("chicken broilers fryers breast meat only", "roasted"),
    "chicken breast": ("chicken broilers fryers breast meat only", "roasted"),
    "chicken thighs": ("chicken broilers fryers thigh meat only", "roasted"),
    "turkey": ("turkey meat only", "roasted"),
    "turkey bacon": ("turkey bacon", "cooked"),
    "steak": ("beef steak", "as_published"),
    "beef": ("beef", "cooked"),
    "pork": ("pork loin", "roasted"),
    "bacon": ("pork bacon smoked cured", "cooked"),
    "sausage": ("pork sausage", "cooked"),
    "salmon": ("fish salmon atlantic", "cooked"),
    "tuna": ("fish tuna light", "canned"),
    "fish": ("fish cod", "cooked"),
    "shrimp": ("crustaceans shrimp", "cooked"),
    "tofu": ("tofu firm", "raw"),
    "black beans": ("beans black", "cooked"),
    "chickpeas": ("chickpeas", "cooked"),
    "lentils": ("lentils", "cooked"),
    "cheese": ("cheese cheddar", "as_published"),
    "yogurt": ("yogurt plain lowfat", "as_published"),
    "greek yogurt": ("yogurt greek plain lowfat", "as_published"),
    "caesar salad": ("caesar salad romaine", "as_published"),
    "garden salad": ("lettuce", "raw"),
    "olive oil": ("oil olive", "as_published"),
    "butter": ("butter", "as_published"),
    "hummus": ("hummus", "as_published"),
    "pizza": ("pizza cheese regular crust", "baked"),
    "cheese pizza": ("pizza cheese regular crust", "baked"),
    "pepperoni pizza": ("pizza pepperoni regular crust", "baked"),
    "brussels sprouts": ("brussels sprouts", "cooked"),
    "zucchini": ("squash summer zucchini", "cooked"),
    "squash": ("squash winter", "baked"),
    "chayote squash": ("chayote fruit", "cooked"),
    "green beans": ("beans snap green", "cooked"),
    "asparagus": ("asparagus", "cooked"),
    "mushrooms": ("mushrooms white", "raw"),
    "mushroom": ("mushrooms white", "raw"),
    "cabbage": ("cabbage", "raw"),
    "bok choy": ("cabbage bok choy", "raw"),
    "mustard greens": ("mustard greens", "cooked"),
    "tatsoi": ("cabbage chinese pak choi", "raw"),
    "eggplant": ("eggplant", "cooked"),
    "artichokes": ("artichokes", "cooked"),
    "pears": ("pears", "raw"),
    "pear": ("pears", "raw"),
    "beets": ("beets", "cooked"),
    "edamame": ("edamame", "cooked"),
    "cottage cheese": ("cheese cottage lowfat", "as_published"),
}

RAW_DEFAULT_HEADS = frozenset(
    {
        "apple",
        "banana",
        "berry",
        "blackberry",
        "blueberry",
        "raspberry",
        "strawberry",
        "cantaloupe",
        "melon",
        "watermelon",
        "pineapple",
        "grape",
        "orange",
        "tangerine",
        "carrot",
        "celery",
        "tomato",
        "spinach",
        "arugula",
        "lettuce",
        "kale",
        "cucumber",
        "avocado",
        "almond",
        "walnut",
        "nut",
        "salad",
    }
)

SOURCE_PRIORITY = {
    "USDA FoodData Central Foundation Foods": 3,
    "USDA FoodData Central SR Legacy": 2,
    "USDA FoodData Central FNDDS": 1,
}


def singularize_token(token: str) -> str:
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("oes") and len(token) > 4:
        return token[:-2]
    if token.endswith(("ches", "shes", "xes", "zes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def extract_query_and_state(raw_name: str, explicit_state: str | None = None) -> tuple[str, str | None]:
    """Extract normalized base query and optional cooking/prep state."""
    lowered = raw_name.lower()
    detected_state: str | None = None
    if explicit_state:
        norm_state = normalize_name(explicit_state)
        if norm_state in KNOWN_STATES:
            detected_state = norm_state
    paren_matches = re.findall(r"\(([^)]+)\)", lowered)
    for group in paren_matches:
        for state in KNOWN_STATES:
            if state in group:
                detected_state = detected_state or state
    stripped = re.sub(r"\([^)]*\)", " ", lowered)
    tokens = normalize_name(stripped).split()
    kept: list[str] = []
    for token in tokens:
        if token in KNOWN_STATES and detected_state is None and len(tokens) > 1:
            detected_state = token
            continue
        kept.append(token)
    cleaned = " ".join(kept) or normalize_name(raw_name)
    return cleaned, detected_state


def _content_tokens(text: str) -> tuple[str, ...]:
    tokens = [singularize_token(tok) for tok in normalize_name(text).split()]
    filtered = [tok for tok in tokens if tok and tok not in STOP_TOKENS]
    return tuple(filtered or tokens)


def _char_trigrams(text: str) -> Counter[str]:
    compact = f" {normalize_name(text)} "
    if len(compact) < 3:
        return Counter({compact: 1})
    return Counter(compact[i : i + 3] for i in range(len(compact) - 2))


def _cosine_counter(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(val * right[key] for key, val in left.items() if key in right)
    if dot == 0:
        return 0.0
    norm_l = math.sqrt(sum(v * v for v in left.values()))
    norm_r = math.sqrt(sum(v * v for v in right.values()))
    return dot / (norm_l * norm_r) if norm_l and norm_r else 0.0


@dataclass(frozen=True)
class LinkMatch:
    fdc_id: int
    matched_name: str
    state: str
    source: str
    match_stage: str
    match_score: float
    per_100g: dict[str, float]


@dataclass(frozen=True)
class _IndexedEntry:
    entry: dict[str, Any]
    normalized_name: str
    head_tokens: tuple[str, ...]
    all_tokens: frozenset[str]
    trigrams: Counter[str]
    state: str
    calories_per_100g: float
    priority: int


class UsdaEntityLinker:
    """Deterministic multi-stage linker over pinned USDA FDC reference tables."""

    def __init__(
        self,
        entries: Sequence[dict[str, Any]],
        *,
        source: str = "USDA FoodData Central",
        min_score: float = 0.62,
        ambiguity_margin: float = 0.05,
        max_density_rel_diff: float = 0.22,
        max_density_abs_diff_kcal: float = 25.0,
    ) -> None:
        self.source = source
        self.min_score = min_score
        self.ambiguity_margin = ambiguity_margin
        self.max_density_rel_diff = max_density_rel_diff
        self.max_density_abs_diff_kcal = max_density_abs_diff_kcal
        self._indexed: list[_IndexedEntry] = []
        self._exact: dict[tuple[str, str], _IndexedEntry] = {}
        self._cache: dict[tuple[str, str | None], LinkMatch | None] = {}
        df: Counter[str] = Counter()

        for entry in entries:
            name = str(entry["name"])
            norm_name = normalize_name(name)
            parts = [p.strip() for p in name.split(",") if p.strip()]
            head_part = " ".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else name)
            head_tokens = tuple(
                t for t in _content_tokens(head_part) if t not in KNOWN_STATES
            ) or _content_tokens(head_part)
            all_tokens = frozenset(_content_tokens(name))
            state = _detect_entry_state(name, str(entry.get("state", "as_published")))
            kcal = float(entry.get("per_100g", {}).get("calories_kcal", 0.0))
            priority = SOURCE_PRIORITY.get(str(entry.get("source", self.source)), 0)
            indexed = _IndexedEntry(
                entry=entry,
                normalized_name=norm_name,
                head_tokens=head_tokens,
                all_tokens=all_tokens,
                trigrams=_char_trigrams(head_part + " " + norm_name),
                state=state,
                calories_per_100g=kcal,
                priority=priority,
            )
            self._indexed.append(indexed)
            for token in all_tokens:
                df[token] += 1
            key = (norm_name, state)
            existing = self._exact.get(key)
            if existing is None or indexed.priority > existing.priority:
                self._exact[key] = indexed
            for alias in entry.get("aliases", []):
                alias_key = (normalize_name(str(alias)), state)
                if alias_key not in self._exact:
                    self._exact[alias_key] = indexed

        total_docs = max(1, len(self._indexed))
        self._idf: dict[str, float] = {
            token: math.log((total_docs + 1.0) / (count + 1.0)) + 1.0
            for token, count in df.items()
        }

    @classmethod
    def from_json(cls, path: str | Path, **kwargs: Any) -> UsdaEntityLinker:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["entries"], source=str(payload.get("source", "USDA FDC")), **kwargs)

    def _to_match(self, item: _IndexedEntry, *, stage: str, score: float) -> LinkMatch:
        return LinkMatch(
            fdc_id=int(item.entry.get("fdc_id", -1)),
            matched_name=str(item.entry["name"]),
            state=item.state,
            source=str(item.entry.get("source", self.source)),
            match_stage=stage,
            match_score=round(min(1.0, max(0.0, score)), 4),
            per_100g={
                k: float(v)
                for k, v in item.entry["per_100g"].items()
                if k in NUTRIENTS and v is not None
            },
        )

    def _score_candidate(
        self,
        query_tokens: tuple[str, ...],
        query_trigrams: Counter[str],
        preferred_state: str | None,
        candidate: _IndexedEntry,
    ) -> float:
        if not query_tokens:
            return 0.0
        q_set = set(query_tokens)
        overlap = q_set & candidate.all_tokens
        if not overlap:
            return 0.0
        idf_total = sum(self._idf.get(tok, 1.5) for tok in q_set)
        idf_hit = sum(self._idf.get(tok, 1.5) for tok in overlap)
        weighted_cov = idf_hit / idf_total if idf_total else 0.0
        head_set = set(candidate.head_tokens)
        head_cov = len(q_set & head_set) / len(q_set)
        # Penalize derivative dishes (e.g. "apple pie" or "almond butter") when query is plain
        extra_head = len(head_set - q_set)
        head_precision = len(q_set & head_set) / len(head_set) if head_set else 0.0
        jaccard = len(overlap) / len(q_set | candidate.all_tokens)
        tri_cos = _cosine_counter(query_trigrams, candidate.trigrams)
        score = (
            0.42 * weighted_cov
            + 0.28 * head_cov
            + 0.14 * head_precision
            + 0.08 * jaccard
            + 0.08 * tri_cos
        )
        if preferred_state:
            if candidate.state == preferred_state:
                score += 0.06
            elif preferred_state == "raw" and candidate.state in {"fried", "baked", "canned", "dried"}:
                score -= 0.08
            elif preferred_state in {"cooked", "roasted", "grilled", "baked"} and candidate.state == "raw":
                score -= 0.05
        # Penalize unrequested derivative/composite ingredients (e.g. "Carrots, raw, salad",
        # "Beans and white rice", "Egg white omelet with meat", "Topping from cheese pizza")
        unwanted_noise = (candidate.all_tokens - q_set) & COMPOSITE_NOISE_TOKENS
        if unwanted_noise:
            score -= min(0.27, 0.09 * len(unwanted_noise))
        if extra_head >= 2 and head_cov < 1.0:
            score -= 0.08
        return score

    def _density_consistent(self, first: _IndexedEntry, second: _IndexedEntry) -> bool:
        a = first.calories_per_100g
        b = second.calories_per_100g
        diff = abs(a - b)
        if diff <= self.max_density_abs_diff_kcal:
            return True
        denom = max(a, b, 1.0)
        return (diff / denom) <= self.max_density_rel_diff

    def link(self, raw_name: str, *, cooking_method: str | None = None) -> LinkMatch | None:
        cache_key = (raw_name, cooking_method)
        if cache_key in self._cache:
            return self._cache[cache_key]
        result = self._link_uncached(raw_name, cooking_method=cooking_method)
        self._cache[cache_key] = result
        return result

    def _link_uncached(self, raw_name: str, *, cooking_method: str | None = None) -> LinkMatch | None:
        base_query, detected_state = extract_query_and_state(raw_name, cooking_method)
        if not base_query:
            return None

        # Stage 1: Exact normalized name + state (or default state)
        if detected_state and (base_query, detected_state) in self._exact:
            return self._to_match(
                self._exact[(base_query, detected_state)], stage="exact", score=1.0
            )
        for fallback_state in ("cooked", "raw", "as_published"):
            if (base_query, fallback_state) in self._exact and detected_state is None:
                return self._to_match(
                    self._exact[(base_query, fallback_state)], stage="exact_fallback", score=0.98
                )

        # Stage 2: Curated alias expansion
        stage_prefix = "lexical"
        search_query = base_query
        preferred_state = detected_state
        alias_hit = CULINARY_ALIASES.get(base_query)
        if alias_hit is not None:
            search_query, alias_state = alias_hit
            preferred_state = preferred_state or alias_state
            stage_prefix = "alias_lexical"
        else:
            tokens_initial = _content_tokens(base_query)
            if preferred_state is None and tokens_initial:
                if tokens_initial[0] in RAW_DEFAULT_HEADS:
                    preferred_state = "raw"

        query_tokens = _content_tokens(search_query)
        query_trigrams = _char_trigrams(search_query)

        # Stage 3: Hybrid head-noun-aware lexical ranking
        scored: list[tuple[float, _IndexedEntry]] = []
        for candidate in self._indexed:
            s = self._score_candidate(query_tokens, query_trigrams, preferred_state, candidate)
            if s > 0.0:
                scored.append((s, candidate))
        if not scored:
            return None
        scored.sort(
            key=lambda pair: (
                round(pair[0], 6),
                pair[1].priority,
                -len(pair[1].normalized_name),
            ),
            reverse=True,
        )
        best_score, best = scored[0]
        if best_score < self.min_score:
            return None

        # Exact canonical non-state token match (e.g. "Carrots, raw" for query "carrots"):
        # never allow derivative/composite dishes to veto an exact canonical USDA entry.
        q_nonstate = {t for t in query_tokens if t not in KNOWN_STATES}
        best_nonstate = {t for t in best.all_tokens if t not in KNOWN_STATES}
        if (
            q_nonstate
            and q_nonstate == best_nonstate
            and (preferred_state is None or best.state == preferred_state)
        ):
            return self._to_match(best, stage=f"{stage_prefix}_canonical", score=best_score)

        # Stage 3b: Density-consistent tie-breaking vs genuine ambiguity abstention.
        # Only compare equal-or-higher-priority competitors (and same preferred state if matched)
        # so noisy FNDDS composite variants never falsely veto Foundation/SR Legacy entries.
        best_matches_state = preferred_state is not None and best.state == preferred_state
        close_competitors = [
            cand
            for s, cand in scored[1:5]
            if (best_score - s) < self.ambiguity_margin
            and cand.priority >= best.priority
            and (not best_matches_state or cand.state == preferred_state)
        ]
        if close_competitors:
            if all(self._density_consistent(best, other) for other in close_competitors):
                return self._to_match(
                    best, stage=f"{stage_prefix}_density_cluster", score=best_score
                )
            return None

        return self._to_match(best, stage=stage_prefix, score=best_score)


def _derive_confidence(
    ambiguity: str,
    link_match: LinkMatch | None,
) -> str:
    if ambiguity == "low_quality_or_ambiguous":
        return "low"
    if ambiguity == "partial_occlusion":
        return "medium" if link_match and link_match.match_score >= 0.80 else "low"
    if link_match is None:
        return "medium"
    return "high" if link_match.match_score >= 0.85 else "medium"


def canonicalize_v2_prediction(prediction: dict[str, Any]) -> dict[str, Any]:
    """Deterministically merge duplicate component names at the app boundary.

    Preserves all raw fields while ensuring multi-scoop plates (e.g. two separate
    piles of cherry tomatoes) aggregate cleanly to unique component names with
    bucket-consistent summed grams.
    """
    if not prediction.get("is_food"):
        return dict(prediction)
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for item in prediction.get("foods", []):
        raw_name = str(item["name"]).strip()
        key = normalize_name(raw_name)
        mass_g = int(item["estimated_mass_g"])
        if key not in merged:
            merged[key] = dict(item)
            merged[key]["name"] = raw_name
            merged[key]["estimated_mass_g"] = max(1, min(3000, mass_g))
            order.append(key)
        else:
            combined = max(1, min(3000, int(merged[key]["estimated_mass_g"]) + mass_g))
            merged[key]["estimated_mass_g"] = combined
            merged[key]["mass_bucket"] = v2_mass_to_bucket(combined).label
    return {
        **prediction,
        "foods": [merged[k] for k in order],
    }


def enrich_v2_prediction(
    prediction: dict[str, Any],
    linker: UsdaEntityLinker,
    *,
    conformal_calibration: (
        ConformalInterval | LogConformalCalibration | MondrianConformalCalibration | None
    ) = None,
) -> dict[str, Any]:
    """Combine a Contract v2 VLM output with deterministic USDA lookup + conformal intervals."""
    prediction = canonicalize_v2_prediction(prediction)
    is_food = bool(prediction["is_food"])
    ambiguity = str(prediction.get("ambiguity", "clear"))

    if isinstance(conformal_calibration, MondrianConformalCalibration):
        cal_meta = {
            "method": "mondrian_log_split",
            "nominal_coverage": conformal_calibration.coverage_level,
            "calibration_size": conformal_calibration.global_calibration.calibration_size,
        }
    elif isinstance(conformal_calibration, LogConformalCalibration):
        cal_meta = {
            "method": "log_multiplicative_split",
            "nominal_coverage": conformal_calibration.coverage_level,
            "calibration_size": conformal_calibration.calibration_size,
        }
    elif isinstance(conformal_calibration, ConformalInterval):
        cal_meta = {
            "method": conformal_calibration.method,
            "nominal_coverage": conformal_calibration.coverage_level,
            "calibration_size": conformal_calibration.calibration_size,
        }
    else:
        cal_meta = {"method": "uncalibrated_bucket_bounds", "nominal_coverage": 0.0, "calibration_size": 0}

    if not is_food:
        return {
            "is_food": False,
            "ambiguity": ambiguity,
            "foods": [],
            "total_mass_g": 0,
            "total_mass_range_g": None,
            "nutrition_summary": None,
            "unresolved_foods": [],
            "conformal_metadata": cal_meta,
        }

    enriched_foods: list[dict[str, Any]] = []
    unresolved_foods: list[str] = []
    totals: dict[str, float] = {
        "calories_kcal": 0.0,
        "protein_g": 0.0,
        "carbohydrates_g": 0.0,
        "fat_g": 0.0,
    }
    fibre_values: list[float] = []
    resolved_count = 0
    resolved_mass = 0.0
    total_mass = 0
    total_min = 0
    total_max = 0

    for item in prediction["foods"]:
        name = str(item["name"])
        bucket = str(item["mass_bucket"])
        mass_g = int(item["estimated_mass_g"])
        cooking_method = item.get("cooking_method")

        if isinstance(conformal_calibration, MondrianConformalCalibration):
            ci = mondrian_interval_for_prediction(mass_g, bucket, conformal_calibration)
            min_g, max_g = ci.minimum_g, ci.maximum_g
        elif isinstance(conformal_calibration, LogConformalCalibration):
            ci = log_interval_for_prediction(mass_g, conformal_calibration)
            min_g, max_g = ci.minimum_g, ci.maximum_g
        elif isinstance(conformal_calibration, ConformalInterval):
            ci = interval_for_prediction(mass_g, conformal_calibration)
            min_g, max_g = ci.minimum_g, ci.maximum_g
        else:
            min_g = max(0, round(mass_g * 0.7))
            max_g = min(3000, round(mass_g * 1.3))

        match = linker.link(name, cooking_method=cooking_method)
        link_payload: dict[str, Any] | None = None
        if match is None:
            unresolved_foods.append(name)
        else:
            resolved_count += 1
            resolved_mass += mass_g
            scaled = {
                nutrient: round(match.per_100g[nutrient] * mass_g / 100.0, 3)
                for nutrient in ("calories_kcal", "protein_g", "carbohydrates_g", "fat_g")
                if nutrient in match.per_100g
            }
            fibre = (
                round(match.per_100g["fibre_g"] * mass_g / 100.0, 3)
                if "fibre_g" in match.per_100g
                else None
            )
            for k, v in scaled.items():
                totals[k] += v
            if fibre is not None:
                fibre_values.append(fibre)
            link_payload = {
                "fdc_id": match.fdc_id,
                "matched_name": match.matched_name,
                "match_stage": match.match_stage,
                "match_score": match.match_score,
                "nutrition": {**scaled, "fibre_g": fibre},
            }

        food_entry: dict[str, Any] = {
            "name": name,
            "mass_bucket": bucket,
            "estimated_mass_g": mass_g,
            "mass_range_g": {"minimum": min_g, "maximum": max_g},
            "confidence": _derive_confidence(ambiguity, match),
            "nutrition_link": link_payload,
        }
        if cooking_method is not None:
            food_entry["cooking_method"] = cooking_method
        enriched_foods.append(food_entry)
        total_mass += mass_g
        total_min += min_g
        total_max += max_g

    nutrition_summary = (
        {
            "totals": {
                **{k: round(v, 3) for k, v in totals.items()},
                "fibre_g": round(sum(fibre_values), 3) if fibre_values else None,
            },
            "resolved_component_count": resolved_count,
            "resolved_mass_fraction": round(resolved_mass / total_mass, 4) if total_mass else 0.0,
        }
        if resolved_count > 0
        else None
    )

    return {
        "is_food": True,
        "ambiguity": ambiguity,
        "foods": enriched_foods,
        "total_mass_g": min(6000, total_mass),
        "total_mass_range_g": {
            "minimum": min(6000, total_min),
            "maximum": min(6000, total_max),
        },
        "nutrition_summary": nutrition_summary,
        "unresolved_foods": unresolved_foods,
        "conformal_metadata": cal_meta,
    }

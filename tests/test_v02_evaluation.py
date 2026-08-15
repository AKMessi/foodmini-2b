from pathlib import Path

from foodmini.canonical_foods import (
    FoodCanonicalizer,
    canonical_component_metrics,
    strict_component_metrics,
)
from foodmini.evaluation.benchmark import audit_cross_split_leakage
from foodmini.evaluation.portions import PortionExample, evaluate_portions
from foodmini.failure_taxonomy import FailureInput, classify_failures, summarize_failures
from foodmini.v02_model_selection import CandidateMetrics, rank_candidates, rejection_reasons

ROOT = Path(__file__).resolve().parents[1]


def canonicalizer() -> FoodCanonicalizer:
    return FoodCanonicalizer.from_files(
        ROOT / "data/taxonomy/canonical_foods.json", ROOT / "data/taxonomy/food_aliases.json"
    )


def test_strict_and_canonical_metrics_remain_distinct() -> None:
    strict = strict_component_metrics(["white rice"], ["steamed white rice"])
    canonical = canonical_component_metrics(["white rice"], ["steamed white rice"], canonicalizer())
    assert strict.f1 == 0
    assert canonical["f1"] == 1


def test_unresolved_and_ambiguous_names_are_not_force_resolved() -> None:
    resolver = canonicalizer()
    assert resolver.resolve("mystery stew").status == "unresolved"
    assert resolver.resolve("chips").status == "ambiguous"
    metrics = canonical_component_metrics(["chips"], ["mystery stew"], resolver)
    assert metrics["ambiguous_resolution_rate"] == 0.5
    assert metrics["unresolved_name_rate"] == 0.5


def test_portion_metrics_report_coverage_and_tiny_mass_behavior() -> None:
    metrics = evaluate_portions(
        [PortionExample({"rice": 100, "salt": 1}, {"rice": 120, "salt": 6})]
    )
    assert metrics["matched_component_mass_mae_g"] == 12.5
    assert metrics["mass_scored_coverage"] == 1
    assert metrics["median_ape"] == 2.6
    assert metrics["mean_ape_ge_20g"] == 0.2
    assert metrics["mean_ape_ge_50g"] == 0.2


def test_portion_coverage_exposes_missing_components() -> None:
    metrics = evaluate_portions([PortionExample({"rice": 100, "dal": 50}, {"rice": 90})])
    assert metrics["mass_scored_components"] == 1
    assert metrics["mass_scored_coverage"] == 0.5


def test_failure_taxonomy_detects_canonical_only_and_mass_errors() -> None:
    labels = classify_failures(
        FailureInput(True, True, {"white rice": 100}, {"steamed white rice": 140}),
        canonicalizer(),
    )
    assert "synonym_canonicalization_only_mismatch" in labels
    assert "mass_overestimate" in labels
    summary = summarize_failures([labels])
    assert summary["synonym_canonicalization_only_mismatch"] == 1


def test_leakage_audit_catches_group_and_exact_hash_crossing() -> None:
    train = [
        {
            "example_id": "a",
            "image": {"sha256": "a" * 64},
            "groups": {"dish_id": "d1", "source_image_id": "s1"},
        }
    ]
    validation = [
        {
            "example_id": "b",
            "image": {"sha256": "a" * 64},
            "groups": {"dish_id": "d1", "source_image_id": "s2"},
        }
    ]
    issues = audit_cross_split_leakage({"train": train, "validation": validation})
    assert any("sha256" in issue for issue in issues)
    assert any("dish_id" in issue for issue in issues)


def candidate(name: str, recall: float, **overrides: float) -> CandidateMetrics:
    values = dict(
        canonical_f1=0.8,
        canonical_precision=0.85,
        food_acceptance=0.99,
        non_food_rejection=0.99,
        mass_mae_g=25.0,
        total_mass_mae_g=30.0,
        semantic_validity=1.0,
        validation_loss=0.5,
    )
    values.update(overrides)
    return CandidateMetrics(name, recall, **values)


def test_checkpoint_ranking_prioritizes_recall_over_loss() -> None:
    ranked = rank_candidates(
        [
            candidate("low-loss", 0.7, validation_loss=0.1),
            candidate("recall", 0.8, validation_loss=1.0),
        ]
    )
    assert ranked[0].checkpoint == "recall"


def test_checkpoint_hard_rejects_collapse_and_mass_regression() -> None:
    baseline = candidate("baseline", 0.7, mass_mae_g=20)
    bad = candidate("bad", 0.9, food_acceptance=0.5, mass_mae_g=30)
    assert rejection_reasons(bad, baseline) == ["food_collapse", "major_mass_regression"]
    assert not rank_candidates([bad], baseline)

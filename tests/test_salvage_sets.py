from scripts import build_salvage_sets


def test_frozen_salvage_sets_are_disjoint_and_leakage_free() -> None:
    diagnostic = build_salvage_sets.read_jsonl(build_salvage_sets.DIAGNOSTIC)
    final = build_salvage_sets.read_jsonl(build_salvage_sets.FINAL)
    train = build_salvage_sets.read_jsonl(build_salvage_sets.FROZEN / "principal_train.jsonl")

    build_salvage_sets.validate_sets(diagnostic, final, train)
    assert sum(not record["is_non_food"] for record in diagnostic) == 30
    assert sum(not record["is_non_food"] for record in final) == 80
    assert sum(len(record["component_masses_g"]) <= 2 for record in diagnostic[:20]) == 20
    assert sum(len(record["component_masses_g"]) >= 3 for record in diagnostic[20:30]) == 10

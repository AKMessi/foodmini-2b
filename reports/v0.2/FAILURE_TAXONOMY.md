# FoodMini v0.2 Failure Taxonomy

Each prediction receives zero or more deterministic failure labels; only a prediction with no failure
receives `correct`. The implementation is `src/foodmini/failure_taxonomy.py` and the JSONL CLI is
`scripts/analyze_failures.py`.

Identity failures distinguish omissions, hallucinations, wrong identities, conservative
canonicalization-only mismatches, and over/under-segmentation. Classification failures distinguish
food false negatives and non-food false positives. Portion failures use a configurable relative
tolerance and separately flag instability on measured components below 20 g. Runtime, ingestion,
schema, truncation, repetition, and downstream nutrition-resolution failures remain explicit rather
than being folded into component scores.

The ranked summary denominator is evaluated images, so a future report can state, for example,
`component_omitted: 0.32`. Labels are multi-valued and therefore rates need not sum to one.

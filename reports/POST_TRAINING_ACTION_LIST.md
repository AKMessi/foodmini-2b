# FoodMini-2B: Immediate Action List (free tier first)

Companion to [`POST_TRAINING_PRODUCTION_PLAN.md`](POST_TRAINING_PRODUCTION_PLAN.md). This file is the
executable checklist. Nothing here spends money. Every item is CPU-only, reproducible in this
repository, and ends at an operator gate.

**Do not start any paid GPU phase until every item in P-A through P-C below is complete.** That rule
exists because the v0.1 run spent GPU money optimising cross-entropy against the wrong output
contract, and the repository's own artifacts show it.

---

## P-A — Contract alignment (CPU, USD 0)

### A1. Freeze schema v2  ⟶ operator sign-off required

Create `schemas/food_analysis_v2.schema.json` as a strict subset of the frozen v1:

- keep the frozen `schemas/food_analysis.schema.json` **byte-identical** as the audit record
- make `foods[].visible_ingredients`, `foods[].cooking_method`, `foods[].mass_range_g` and
  `foods[].confidence` **optional in the model contract** (they are derived by the app, see WS3)
- add `foods[].mass_bucket` as an **enum** over the ladder in
  [`src/foodmini/evaluation/calibration.py`](../../src/foodmini/evaluation/calibration.py)
- keep `additionalProperties: false`, `required` on `name`, `estimated_mass_g` (or `mass_bucket`),
  and keep the exact non-food branch unchanged

**Acceptance:** the operator signs off on the *honesty rule* — the model emits only fields it can
ground; the app derives the rest deterministically.

### A2. Training contract == inference contract

- add `schemas/training/full_food_v2.schema.json` that is **identical** to the v2 production schema
- update `src/foodmini/training/supervision.py` so `SupervisionTaskType.FULL_FOOD_SCHEMA` targets v2
  and the policy check blocks only fields that are genuinely ungrounded
- add a test asserting, for **every** record in the built training dataset:
  `validate_task_target(FULL_FOOD_SCHEMA, grounded_target) == []`

**Acceptance:** the round-trip test passes for all records; a model that cannot represent the answer
is impossible by construction.

### A3. One prompt for training and inference

- collapse `TRAINING_PROMPTS` and `PRODUCTION_SYSTEM_PROMPT` in
  `src/foodmini/training/formatting.py` onto a single string
- add the two format-tax variants as explicit, named options:
  `direct_json` (current), `analysis_then_json` (short free text then strict JSON)

**Acceptance:** a test asserts the string used at training time is byte-identical to the string used
by `generate_evaluation.py`.

---

## P-B — Benchmark rebuild (CPU, USD 0)

### B1. Visibility annotation pass

For every ground-truth component in the frozen Nutrition5k evaluation split, record
`visible` / `partially_visible` / `not_visible`. Publish the assignment and its rationale.

**Acceptance:** new manifest with its own SHA-256; v1 manifest left untouched.

### B2. Hard-negative set

Add ≥ 300 adversarially chosen non-food images (packaging, menus, receipts, empty/eaten plates, blur,
hands, drinks, pet food, labels, screenshots, grocery aisles, food-shaped objects) with per-item
licence and provenance.

**Acceptance:** balanced-accuracy and false-food-at-fixed-threshold are both computable; the source
distribution is documented honestly.

### B3. Calibration split

Expand toward ~200 records drawn from neither training nor the frozen test set.

**Acceptance:** conformal quantiles fitted on it; coverage measured on the test set and reported.

### B4. Robustness grid

Re-encode the evaluation images under JPEG quality sweep, mild blur, rotation/off-angle, exposure,
and crop. **Acceptance:** a degradation curve per metric, not a single number.

### B5. External, licence-clean benchmark

Adopt the **January Food Benchmark (JFB, CC BY 4.0)** as a held-out external report (meal name,
ingredient F1, macro WMAPE). It has no mass metric, so it complements Layer 1. **Acceptance:** the JFB
result is published once per release and is **never** used for checkpoint selection or prompt tuning.

### B6. Dataset exclusion list (enforce in the manifest validator)

Record and enforce that these may **not** enter training: MM-Food-100K and CalorieBench-80K
(non-commercial; portion/calorie labels are model-generated), Food-101N, MetaFood3D, FoodInsSeg
(non-commercial), Food2K (gated restrictive agreement), Food-101 (no licence; eval only),
VIREO Food-172 (licence unverified). **Acceptance:** a test that a manifest declaring one of these as
a training source fails validation.

---

## P-C — Harness, conformal module, dry run (CPU, USD 0)

### C1. Unified decoder

Add the grammar-constrained generation path to `scripts/generate_evaluation.py` so evaluation and
production use the identical prompt, schema and decoder. **Acceptance:** the same input produces
byte-identical output in both paths at temperature 0.

### C2. Metrics the current harness lacks

Empirical interval coverage (already implemented in
[`src/foodmini/evaluation/conformal.py`](../../src/foodmini/evaluation/conformal.py)), selective
prediction risk/coverage curves, predicted-mass histograms, per-slice and per-hard-negative-type
breakdowns, robustness degradation, and cross-runtime agreement.

**Acceptance:** `python -m pytest` green, including `tests/test_calibration.py`.

### C3. **The decisive free experiment**  ⟶ highest information per dollar in the project

Run the **existing v0.1 adapter** through the new harness with:

1. the matching prompt (the contract it was actually trained on), and
2. grammar-constrained decoding,

then compare against the frozen v1 numbers.

This single run answers the only question that determines the size of the paid plan:

> how much of the 89.71% catastrophe rate and the 10.78% schema validity was **contract mismatch**
> versus genuine model capability?

Expected outcome based on `reports/salvage/EVALUATION_REPORT.md`: structure goes to ~100% and
catastrophes to ~0%, while recognition/mass stay roughly where the salvage run put them. **If that is
what happens, no new SFT is needed to fix structure, and the paid budget should go to WS3/WS4
(calibration and RLVR), not to more epochs of the same SFT.**

**Acceptance:** a written report separating contract-fixable failures from capability failures, with
per-example evidence.

---

## P-D onward — paid phases (require a NEW operator approval)

Only after P-A–P-C. Per `AGENTS.md`: a 20-example smoke on the exact new contract must pass before any
full training run; every phase ends at an operator gate; every paid run records actual runtime and
cost; the USD 1.50 reserve stays untouched.

See Section 8 of the main plan for the phase table and Section 6 for the cost model
(measured unit: one 1-epoch SFT pass over ~1.7k examples ≈ **USD 0.64 / 0.9 GPU-hour** at
USD 0.27 per GPU-hour).

Two arms are cheap and have larger published effect sizes than the adapter itself — budget them
explicitly or drop them explicitly, but do not omit them:

- **P-E2 / context conditioning (WS8).** ACETADA measured up to **−41 kcal** calorie MAE and **−55 g**
  portion MAE from adding timestamp/locale/food metadata across eight LMMs. Train an optional context
  block with a "context absent" path; evaluate with **and** without context; keep any location signal
  coarse, on-device and user-consented.
- **P-F2 / geometry (WS9).** Nutrition5k's own image-only mass baseline is 40.4 g versus **29.4 g**
  with a volume scalar. Decide the capture contract (one RGB photo vs guided second capture / LiDAR)
  **before** freezing the mass gate; the app owns the geometry, the model only names components.

---

## Definition of done (production grade)

A release is production grade only when **all** of the following are true and recorded:

1. 100% production-schema validity and 0% catastrophic outputs on the frozen benchmark, guaranteed by
   grammar-constrained decoding and verified on a 300-image soak with zero crashes.
2. Every Section 4.2 quality gate met on a benchmark frozen **before** training, with visibility-aware
   component metrics and a separately reported adversarial negative set.
3. Conformal interval coverage reported with its nominal level and measured empirical coverage.
4. Entity-link coverage and end-to-end nutrition error measured on the **system** path, not just the
   model path.
5. Model card updated with measured numbers only; no planned work presented as completed; licences
   verified per source; the Indian-food slice remains explicitly blocked until a licensed source is
   verified.
6. Q4 quantized build within a predeclared delta of BF16 on every primary metric, with the parity
   report attached.

Until then the honest classification of the v0.1 checkpoint stays: **`USABLE_USER_CORRECTED_PROTOTYPE`**,
not nutrition ground truth.

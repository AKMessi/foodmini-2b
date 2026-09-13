# FoodMini-2B: Post-Training and Benchmarking Plan to Production Grade

Status: **plan, not results.** Nothing in this document is a claim of measured improvement. All
numbers labelled "current" are re-derived from artifacts already committed in this repository; all
numbers labelled "target" are proposed acceptance gates, not achieved outcomes.

Operating constraints from `AGENTS.md` remain in force: no paid GPU work, no model/dataset download,
and no upload without a new operator approval; every phase ends at an operator gate; every paid run
records actual runtime and cost. This document is the input to that operator review.

---

## 1. Executive summary

### 1.1 The finding that reframes the problem

The v0.1 model is **not** primarily limited by capacity, data volume, or "not enough epochs". It is
limited by a **training/inference contract mismatch**, and that mismatch is confirmed by the repo's
own artifacts rather than inferred.

Evidence chain:

1. The training mixture contains exactly two task contracts
   (`data/training/principal_train.jsonl`): 1600 `portion_nutrition` and 108 `non_food`.
   `task_counts` confirm `food_recognition` and `full_food_schema` contribute **zero** training
   records (the smoke mixture in `reports/PHASE_2B_STATUS.md` had 9 `food_recognition`, but the
   principal run had none).
2. The `portion_nutrition` grounded targets use **inference-only key names**:
   `{"foods":[{"name":..., "estimated_mass_g":...}], "is_food":true, "measured_nutrition":{...},
   "measured_total_mass_g":...}`. `measured_nutrition` is remapped to
   `direct_nutrition_estimate` only in the *semantic* field-path namespace
   (`semantic_field_path()` in `src/foodmini/training/supervision.py`); the **literal string the model
   is trained to emit** is `measured_nutrition`.
3. The production schema (`schemas/food_analysis.schema.json`) requires `direct_nutrition_estimate`
   and sets `additionalProperties: false` at every level. Food components additionally require
   `mass_range_g` (object with integer `minimum`/`maximum`), `visible_ingredients`,
   `cooking_method`, and `confidence` — **none of which was ever supervised or even emitted in
   training**, because `_task_policy_errors()` explicitly forbids supervising them.
4. Training set a system prompt telling the model to return "only compact JSON" for
   `portion_nutrition` and to *not* add ranges, ingredients, cooking method, confidence, or
   uncertainty (`TRAINING_PROMPTS` in `src/foodmini/training/formatting.py`). Evaluation then asked
   for the complete strict schema.
5. Result, directly restated in `reports/ERROR_ANALYSIS.md`: 89.71% catastrophic outputs, 10.78%
   strict-schema validity, with exactly the predicted error classes — missing `mass_range_g` objects,
   missing `confidence`/`cooking_method`/`visible_ingredients`, float instead of integer nutrition,
   and root-level fields that belong inside a component.

In short: **the released checkpoint was trained to produce a different object than the one it is
scored on.** No amount of additional epochs on the same mixture can fix that; it trains the model
harder on the wrong target.

The second finding is equally important and is also already in the repo: **when the model is asked in
the exact grammar it was trained against, structure is not a problem at all.** The salvage run's
compact contract scores 100% JSON validity, 100% compact-schema validity, 100% semantic validity, 0%
catastrophic outputs, 100% food acceptance and 100% non-food rejection on the frozen 100-image set
(`reports/salvage/EVALUATION_REPORT.md`). The earlier "GGUF rejects all food" regression was an
evaluation-contract artifact, not a weight problem, as `reports/salvage/05_TRAINING_DECISION.md`
states explicitly.

**Conclusion: ~90% of the "catastrophic output" failure is contract engineering, not model
capability. It is fixable at near-zero GPU cost.**

### 1.2 What is actually left that *does* need post-training

After the contract is fixed, three genuine capability gaps remain, and they need different tools:

| Gap | Evidence | Right tool |
|---|---|---|
| **Mass calibration is worse than a constant** | Matched-component mass MAE 31.4 g on a mean GT mass of 26.0 g and median 4.0 g; 53.2% of ground-truth components are under 5 g; 59.5% of training components are under 15 g. Q4 GGUF collapses onto the mode `109` (108/270 predictions) and `100` (38). | Regression-aware training (binned/log targets), robust loss, quantity rewards, conformal intervals. Not more SFT epochs. |
| **Component recall is far below any usable level** | Component F1 41.62% at only 31.88% recall on the salvage set; 13.92% recall on the v0.1 frozen set. Mixed plates collapse to one generic dish. | Grounded supervision at ingredient granularity + set/F1-based RL rewards + a benchmark whose labels are *visible* components. |
| **Nutrition via lookup underperforms direct generation** | DB-route calorie MAE 188.12 kcal vs direct 102.77 kcal, lookup coverage 26.96%. | Complete the entity-linking pipeline (coverage is the failure, not the concept) and evaluate it as a *system*, with an explicit abstain path. |

### 1.3 The plan in one line

**Fix the contract first (free), then buy capability in strict ROI order: contract-aligned SFT →
calibrated numeric supervision → context/geometric conditioning → GRPO with verifiable rewards →
preference optimization only if the budget allows → constrained decoding + conformal uncertainty as
the production guarantee layer.**

### 1.4 Two levers the v0.1 design missed entirely, both with published effect sizes larger than SFT

**Context conditioning.** ACETADA
([arXiv:2507.07048](https://ar5iv.labs.arxiv.org/html/2507.07048)), an 806-image controlled-feeding
study with dietitian-verified weights, measured eight LMMs including GPT-4o, Claude 3.7 and
Gemini 2.5 Pro: zero-shot calorie MAE ~166–211 kcal (MAPE 23–34%) and portion MAPE 26–43%. Adding
**GPS + timestamp + food metadata** reduced calorie MAE by up to **~41 kcal** and portion MAE by up to
**~55 g**. That is a larger effect than the entire measured v0.1 adapter gain (mass MAE 59.18 → 45.13 g
on the frozen set). It is a **text-side input requiring no new vision capability** and it should be a
first-class trained arm with an on-device, user-consented privacy rule.

**Geometry.** Nutrition5k's own baselines show image-only mass MAE **40.4 g / 18.8%** versus
**29.4 g / 13.7%** for image + a volume scalar, and depth is present for roughly 3.5k of ~5k dishes —
depth the current manifests ignore. iPhone 14 Pro and newer Pro models carry LiDAR. If the product can
use a second view, a depth cue, or an in-frame reference object, the mass gate should be set against
the volume-augmented references; if it is strictly one RGB photo, the gate must be set at the
image-only level and the uncertainty carried by conformal intervals. **This is a product decision that
must be made before the mass gate is frozen, not a modelling detail.**

### 1.5 Honest budget reality

The repo records a scanned GPU hourly rate of **USD 0.27** on an RTX A5000 and a completed salvage run
that cost **USD 0.447** for 5,964 s (`artifacts/salvage/cost_summary.json`). `AGENTS.md` states a
maximum planned compute of USD 6.50 with a USD 1.50 protected reserve. That is roughly **24 GPU-hours**
of usable paid compute.

That is enough for the plan in Section 8 — but only if the cheap CPU-only and free-tier steps are
actually executed first. Section 6 gives a hard cost model. **The single largest risk to this project
is spending GPU money re-running SFT before the free contract fix and the CPU evaluation rebuild are
done.** v0.1 already made that mistake once.

---

## 2. What the current artifacts actually say (measured, not assumed)

All figures below were re-derived by reading the committed artifacts in this checkout. Raw images are
**not** present locally (`data/raw/` is gitignored and absent), so these are re-analyses of preserved
predictions, not new inference.

### 2.1 v0.1 frozen evaluation (204 records: 180 Nutrition5k test, 24 Commons negatives)

From `reports/EVALUATION_REPORT.md`:

| Metric | Vanilla | v0.1 step 300 | Reading |
|---|---:|---:|---|
| Strict production-schema valid | 10.78% | 10.78% | Adapter changed nothing here — consistent with the contract-mismatch diagnosis |
| Catastrophic-output rate | 89.71% | 89.71% | Identical to four significant figures |
| Food/non-food accuracy | 74.02% | 77.94% | Real but small gain |
| Component precision / recall / F1 | 25.56 / 6.83 / 10.78 | 65.99 / 13.92 / 22.99 | Precision up, recall still ~14% |
| Portion mass MAE | 59.18 g | 45.13 g | Still ≈1.7× the mean component mass |
| Direct calorie MAE | 138.66 | 102.77 | Improvement, still far from usable |
| DB-grounded calorie MAE | 182.55 | 188.12 | Lookup made it **worse** |

The fact that the adapter moved recognition and mass but left structural validity *bit-identical* is
the strongest single piece of evidence that structure is a contract problem, not an optimization
problem.

### 2.2 Salvage compact contract (100 frozen images: 80 food, 20 non-food)

From `reports/salvage/EVALUATION_REPORT.md`:

| Metric | Adapter (Transformers) | Q4_K_M GGUF (grammar) |
|---|---:|---:|
| JSON valid | 64% | 100% |
| Semantic valid | 62% | 100% |
| Catastrophic output | 38% | 0% |
| Food/non-food accuracy | 60% | 100% |
| Component F1 | 20.57% | 41.62% |
| Component recall | 12.63% | 31.88% |
| Matched-component mass MAE | 33.41 g | 40.84 g |
| Matched-component mass MAPE | 74.19% | 552.05% |
| Mean latency | 3.99 s | 0.47 s |

Two things to take from this:

- **Grammar-constrained decoding buys +38 points of schema validity and eliminates catastrophes for
  free.** This should be non-negotiable in production regardless of what else is done.
- **It also destroys mass calibration** (MAPE 74% → 552%, and the Q4 model puts 40% of all component
  predictions on the single value `109`). This is the concrete, repo-specific demonstration of the
  decoder-side "format tax": masking forces the model to commit to one integer token where its
  distribution was diffuse, and the argmax under the grammar is the mode, not the mean. Mass must be
  fixed in training and in the target representation, not by trusting greedy decoding.

### 2.3 Mass distribution: the reason MAE is structurally misleading

Re-derived from `data/manifests/frozen_v0_1/principal_train.jsonl` (10,312 components, 1,600 dishes):

- mean component mass **32.5 g**, median **6.6 g**, p10 **0.3 g**, p90 **96.2 g**
- **59.5%** of supervised components are under 15 g; **23.6%** are exactly 0 g
- only **0.49%** of components are ≈100 g

Re-derived from the v0.1 predictions:

- the adapter's most frequent mass values are `10` (36×), `100` (28×), `1` (27×), `0` (10×)
- the Q4 model's most frequent value is `109` (108×), then `100` (38×), `103` (28×)

So the model is emitting a small number of memorised constants at roughly 10× the true median. The
metric that hides this is MAPE on tiny components; the metric that exposes it is the **distribution**
of predicted mass and the **calibration** of the predicted interval.

### 2.4 The benchmark itself is not yet a production benchmark

Re-derived from `data/manifests/salvage_final_100.jsonl` and the adapter predictions:

- 80 food images contain **483 ground-truth components**, i.e. **6.0 components per plate**
- **53.2%** of those components are under 5 g, and 134 are exactly 0 g
- the adapter produces a **name-exact match for only 13.5%** of ground-truth components (65/483), and
  it is against exactly those 65 that the 31.4 g MAE is computed
- constant predictors on that matched subset score 51.4 g (predict mean) and 67.8 g (predict median),
  i.e. the model only beats a constant *on the 13.5% it chose to attempt*

Nutrition5k's ground truth is designed for **weighing-based nutrition calculation**, not for
image-visible decomposition: it includes salt, oil, vinegar, pepper, lemon juice and other items that
are invisible in a photograph. Recall against it is therefore not a fair image-reasoning metric, and
component F1 is inflated by cross-dish name collisions (a predicted "almonds" can match any dish's
almonds).

**Any production claim built on the current frozen set is unfalsifiable in both directions.** The
benchmark must be rebuilt (Section 7) before accuracy claims are meaningful.

### 2.5 Other repo-level issues worth fixing in passing

- `scripts/generate_evaluation.py` has **no constrained-decoding path** (Transformers generation),
  while the mobile path does. Production and evaluation must use the same decoder or the comparison is
  meaningless.
- The `food_recognition` task contract exists in the codebase but is **unused in the principal run**;
  the mixture is effectively 94% portion/nutrition and 6% non-food with no pure-recognition and no
  full-schema negative examples.
- Non-food negatives: 108 train / 12 validation / 24 evaluation. That is small for a binary gate that
  must hold at ≥99% in production, and the negative distribution is Wikimedia buildings/objects, not
  the hard negatives a phone camera actually produces (hands, packaging, menus, empty plates, blur).
- `data/raw/` is absent, so **none of the plan below can be executed in this checkout** without a
  re-download step; all image-derived work must happen on the Pod or be fetched under a new approval.

---

## 3. What the literature says (and how it changes the plan)

This section is intentionally short and only keeps what changes decisions. Citations are the primary
sources.

### 3.1 Structured-output performance is a *training* problem, not a decoder problem

["The Format Tax" (arXiv:2604.03616)](https://ar5iv.labs.arxiv.org/html/2604.03616) measures JSON /
XML / Markdown / LaTeX output across six open-weight and four API models on MATH-500, GPQA,
ZebraLogic and WritingBench. Two findings matter here:

1. The dominant accuracy loss comes from the **format-requesting prompt**, before any decoder
   constraint is applied. Grammar-constrained decoding (GCD) adds only a minority of the loss.
2. **Decoupling reasoning from formatting recovers most of the lost accuracy**, and few-shot examples
   or schema descriptions in the prompt do **not** close the gap.

For FoodMini this has a direct, non-obvious consequence. The v0.1 system prompt is essentially pure
format instruction with no reasoning budget, and the model trained on a *different* format
instruction. That is the worst of all worlds: maximum format tax, zero format alignment. The fix is
not "add more schema description to the prompt" — the paper says that does not work. The fix is
**(a) make the training target literally the production object, and (b) give the model a short
reasoning budget that is separate from the emitted JSON**. Concretely: a two-field response where a
short free-text `analysis` precedes the strict JSON, or extended-thinking enabled, with only the JSON
parsed by the app. This must be validated empirically for the 2B model, not assumed.

### 3.2 Constrained decoding is still worth it here, but its known cost must be engineered around

[Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning (EMNLP 2023)](https://aclanthology.org/2023.emnlp-main.674/)
shows GCD can *help* on structured tasks and reduce spurious output, which matches the repo's own
100% schema validity result. The Format Tax gives the counterweight: GCD biases the sampled
distribution. Both are true, and the repo has measured both effects already (Section 2.2).

Design consequence: **train under the grammar, and make the numeric target robust to the argmax
under the grammar.** If mass is emitted as a raw integer token sequence, GCD + greedy decoding will
keep collapsing it onto a mode. Emitting mass as a small set of discrete bins (e.g. a `mass_bucket`
enum whose value maps to a canonical gram value, or mass rounded to 5 g in the supervised target)
makes the constrained argmax well-behaved and makes the uncertainty interval meaningful.

### 3.3 Food-R1 is the right *recipe* even though its weights were rejected as a *teacher*

[Food-R1 (arXiv:2606.04986)](https://ar5iv.labs.arxiv.org/html/2606.04986) is the closest published
system to this exact task: Qwen3-VL-8B, two-stage training, SFT on mixed food tasks with
chain-of-thought cold start, then **GRPO with four rewards** — ingredient-match IoU, an
ingredient–quantity match reward `r_qty = 2e^{-d}/(1+e^{-d})` with `d = |v_pred − v_ref|`, a total
nutrition match reward, and a **binary format reward**. Reported Nutrition5k results: calorie MAE
27.6 (14.4% MAPE), mass MAE 44.3 g (18.0%). Food-101 top-1 95.21%, VireoFood-172 ingredient F1
84.61%.

Two implications:

- The reward shaping that solves FoodMini's two real gaps (quantity calibration and format) already
  exists in a peer-reviewed form. It should be reused rather than reinvented.
- This repo made the right call **rejecting Food-R1 outputs as labels** (`reports/TEACHER_FILTER_REPORT.md`,
  zero accepted) and the wrong inferred conclusion that the *method* is unusable. Food-R1's value is
  its recipe and its benchmark, not its generations. The 27.6 kcal / 44.3 g numbers also give an
  honest external reference point: a well-post-trained **8B** model reaches 44.3 g mass MAE. A 2B
  model should not be expected to beat that, and a plan that promises sub-20 g mass MAE on
  Nutrition5k is not credible.

### 3.4 RL with verifiable rewards is a better fit than preference optimization for this task

GRPO and its successors — [DeepSeekMath/GRPO](https://arxiv.org/abs/2402.03300),
[DAPO](https://export.arxiv.org/pdf/2503.14476), [SimPO](https://arxiv.org/abs/2405.14734) — matter
here for a specific reason: **our reward is checkable without a human or a reward model.** Schema
validity is a function; component set overlap is a function; mass error is a function; non-food
rejection is a function. That is exactly the RLVR regime, and it lets us train directly against the
production metric instead of against token cross-entropy (which is what v0.1 optimised, and which
improved monotonically to 0.2437 while catastrophes stayed at ~90%).

DPO-style methods need paired preferences and a reference model; their evidence base is strongest for
open-ended quality/style, which is not our bottleneck. They are a **conditional** step (Section 8,
Tier 3), not a default.

### 3.5 Calibration has a cheap, exact answer for this deployment

For the interval fields (`mass_range_g`) the schema already demands min/max integers. Rather than
asking a 2B model to *invent* a calibrated interval, the production-correct design is:

- model emits a point estimate (or a binned estimate),
- the app derives the interval from **conformal prediction** on a held-out calibration split
  (`data/manifests/frozen_v0_1/principal_calibration.jsonl` already exists with 50 records),
- the reported interval then carries a **guarantee**, not a guess.

This turns an unmeasurable "is the model honest about uncertainty" field into a measurable coverage
metric (empirical coverage vs nominal 1−α), and it is exactly the kind of field that
`AGENTS.md` forbids filling with a guessed value.

---

## 4. Proposed target definition ("production grade")

These are proposed gates to be ratified by the operator **before** any paid run, and frozen into the
manifest before evaluation, exactly as v0.1 did. They are deliberately split by *what the app can
guarantee* versus *what the model can achieve*.

### 4.1 Hard structural gates (must be 100%, guaranteed by construction)

| Gate | Target | Mechanism |
|---|---:|---|
| JSON parse rate | 100% | JSON-schema grammar in llama.cpp |
| Production-schema validity | 100% | same grammar, validated with the same `schemas/food_analysis.schema.json` (or the frozen successor) |
| Catastrophic-output rate | 0% | grammar + value-range + semantic validator + one bounded retry |
| Crash rate over a 300-image soak | 0 | runtime soak test |
| Determinism at temperature 0 | 100% agreement across re-runs | fixed seed, `cache_prompt=false` |

### 4.2 Model-quality gates (targets, measured on the new benchmark)

| Metric | v0.1 current | Proposed gate | Rationale |
|---|---:|---:|---|
| Food/non-food balanced accuracy | 77.94% | **≥ 95%** | a binary gate must be near-perfect to be shippable |
| False-food rate on hard negatives | 12.50% | **≤ 3%** | hallucinating food on a non-food photo is the worst UX failure |
| Visible-component F1 (new visible-only labels) | n/a | **≥ 60%** | measured against genuinely visible components |
| Visible-component recall | 13.92% | **≥ 65%** | recall is the user-visible failure today |
| Component mass MAE (matched, visible-only) | 31.4 g | **≤ 28 g image-only; ≤ 22 g with geometry** | the published image-only reference is 40.4 g and the volume-augmented reference is 29.4 g; 31.4 g is measured on only 13.5% coverage, so the gate moves at similar coverage but must beat a constant predictor by a wide margin |
| Component mass MAPE | 74.19% (Transformers) / 552% (Q4 grammar) | **≤ 35% image-only** | relative error is what users feel; the Q4 number shows grammar collapse |
| Component mass interval coverage (90%) | not measured | **88–92% empirical** | conformal guarantee must actually hold |
| Total-energy MAE (system path) | 102.77 kcal | **≤ 60 kcal** | between v0.1 and Food-R1's 27.6 kcal |
| Total-energy ±20% accuracy | not reported | **≥ 50%** | a clinically-used style tolerance band |
| DB entity-link coverage | 26.96% | **≥ 75%** | the lookup failed on coverage, not concept |
| Abstention precision (when model says low-confidence) | not measured | **≥ 80%** | selective prediction should be trustworthy |
| On-device latency (Q4, iPhone 14 Pro) | not measured | **≤ 2.5 s p95** | deployment budget |

**External positioning (verified):** the best published specialist VLM, Food-R1 (8B), reaches
Nutrition5k calorie MAE 27.6 kcal / 14.4% and mass MAE 44.3 g / 18.0% — note it is **worse on mass
than on calories**, and FoodLMM's 39.7 g is better still. A 2B model should not be expected to beat an
8B specialist on mass. The gates above are set to be demanding but achievable, and every one of them
must be reported **alongside a constant-predictor baseline** on the same matched subset, because v0.1's
31.4 g MAE was achieved over only 13.5% coverage.

**Anti-gaming rule (must be enforced in code):** every quality gate is computed on a manifest that
was frozen *before* the model was trained, with dish IDs and perceptual near-duplicates excluded from
all training and teacher-label selection, as `AGENTS.md` requires. The new benchmark must record its
own SHA-256 and must not be used for checkpoint selection.

---

## 5. Benchmark suite to build (Phase B, CPU-only, free)

This is the highest-ROI work in the entire plan and it costs **zero GPU dollars**. Without it, every
later number is unfalsifiable.

### 5.1 Layer 1 — Real-photo, visible-component benchmark (the primary metric)

- **Source:** Nutrition5k official test split (already frozen, CC BY 4.0) for images and weighed
  component masses.
- **The change:** introduce a **visibility annotation pass**. For each ground-truth component, record
  one of `visible`, `partially_visible`, `not_visible` (e.g. salt, oil, vinegar, pepper, lemon juice
  are typically `not_visible`). This is a *label about the image*, derivable by a human rater in
  minutes per image and auditable.
- **Then report three separate numbers and never blend them:**
  1. **Visible-component F1/recall** — the primary, fair metric.
  2. **Hidden-component precision** — the model must *not* confidently invent unobservable items
     (this is currently a stated failure: "hidden ingredients may be overclaimed").
  3. **Whole-plate measured-mass MAE** — computed on total mass, which is measurable and not
     visibility-sensitive, as a secondary sanity metric.
- **Why this is legitimate:** it does not weaken the benchmark; it splits a metric that is currently
  measuring annotation conventions instead of vision. It must be documented as such, with the
  exclusion list published.

### 5.2 Layer 2 — Adversarial food/non-food gate set

- Keep the 24 Commons negatives, but add **hard negatives** that a phone actually sees: packaging,
  menus, receipts, empty plates, partially eaten plates, blurry shots, hands holding food, drinks,
  pet food, nutrition labels, screenshots, grocery aisles, and near-food-but-not-food (candles,
  soap, fruit-shaped decorations).
- Target ≥ 300 negatives with source/licence recorded per item, and a **balanced-accuracy** metric
  plus an explicit false-food rate at a fixed operating threshold.
- This is the only way to make a ≥95% gate meaningful.

### 5.3 Layer 3 — Cuisine-diversity slice (currently blocked, must stay blocked if unlicensed)

`reports/FINAL_STATUS.md` records the Indian-food slice as **blocked** for lack of a verified source,
which was the correct call. The plan must not quietly unblock it. The honest path:

- Prefer a **licence-verified** source; if none is found, **build a small, fully-cleared internal
  slice** (operator-owned or explicitly licensed photos) rather than scraping a mirror.
- Report cuisine-slice performance separately and label under-representation explicitly. An
  unmeasured slice is acceptable; a falsely claimed one is not.

### 5.4 Layer 4 — Calibration and robustness sets

- **Calibration split:** the existing 50-record `principal_calibration.jsonl`, expanded toward
  ~200 records, used only for conformal quantiles. Never used for training or selection.
- **Robustness grid:** the same images under JPEG recompression, mild blur, rotated/off-angle,
  bright/dim exposure, and different aspect ratios/crops. Report the **degradation curve**, because
  on-device users will produce all of these.

### 5.5 Layer 5 — System-level nutrition benchmark

Score the *whole pipeline* the app will ship: model → name normalisation → database lookup →
conformal total. Report entity-link coverage, end-to-end calorie MAE, and abstention rate separately.
This is the metric the "database beats direct generation" hypothesis should have been tested with;
v0.1 tested a 26.96%-coverage lookup and correctly reported a falsification of *that* pipeline.

### 5.6 Layer 6 — Independent external benchmark (licence-clean)

Adopt the **January Food Benchmark (JFB)** as a secondary, externally authored evaluation: 1,000
real-world mobile photos with human-validated meal names, ingredient lists and macronutrients, under
**CC BY 4.0**. It scores meal-name embedding similarity, **ingredient F1** (Hungarian matching), macro
WMAPE, plus latency/cost and a composite score. Published reference points: JFB's own model 86.2
overall / ingredient F1 0.883 / macro WMAPE 14.2%; GPT-4o 74.1 / 0.737 / 23.5%; Gemini 2.5 Pro
60.7 overall. It has **no mass/portion metric**, so it complements rather than replaces Layer 1 — but
it is the only licence-clean, externally authored benchmark available, which makes it the honest
defence against "you built your own benchmark to pass it".

**Anti-gaming rule for this layer:** JFB must not be used for checkpoint selection or prompt tuning.
It is a held-out external report, published once per release.

---

## 6. Cost model and budget tiers

Scanned rate: **USD 0.27/GPU-hour** (RTX A5000, from `reports/salvage/00_ENVIRONMENT.md`).
`AGENTS.md`: max planned compute **USD 6.50**, reserve **USD 1.50**.

**Confirm before approving any paid phase:** the recorded rate and the current account balance. The
salvage run's own budget state (`artifacts/salvage/cost_summary.json`) tracked a USD 3.10 ceiling,
which is lower than the USD 6.50 in `AGENTS.md`; the tier table below assumes the `AGENTS.md` ceiling,
so if the actual available balance is lower the tiers must be truncated at T2 or T4 rather than
planned against a number that is not there. No phase cap is approved until the operator states the
live rate and balance.

### 6.1 Measured cost of the previous SFT run (for scaling)

- 427 optimizer steps, micro-batch 1, grad-accum 4 ⇒ 1,708 examples/epoch
- 3,198.91 s total, 3,097.12 s in the Trainer loop = **0.138 steps/s**
- stage cost **USD 0.636565**
- peak allocated VRAM 4,023.93 MiB, peak host RSS 15.27 GiB

So a **single 1-epoch SFT pass over ~1.7k examples ≈ USD 0.64 and ~0.9 GPU-hour**. That is the unit
of account for everything below.

### 6.2 Tiered plan

| Tier | Content | GPU hours | Est. USD | Cumulative |
|---|---|---:|---:|---:|
| **T0 — Free** | Contract fix, grammar eval path, benchmark build, conformal calibration, adversarial sets, CPU unit tests | 0 | **0.00** | 0.00 |
| **T1 — Contract-aligned SFT** | Rebuild targets as literal production schema; add full-schema + recognition + hard-negative mixture; 1–2 epochs; 3-seed or 3-config sweep with early stop | 3–5 | **0.81–1.35** | ≤1.35 |
| **T2 — Calibrated numeric SFT** | Binned/log-mass targets, integer-safe targets, class-balanced component sampling; reuse T1 infrastructure | 2–3 | **0.54–0.81** | ≤2.16 |
| **T3 — GRPO/RLVR** | Verifiable rewards (format, set-F1, quantity, nutrition bucket); 8 rollouts/prompt; ~2–4k prompts; expensive, budget-capped | 6–10 | **1.62–2.70** | ≤4.86 |
| **T4 — GGUF/MLX build + device soak** | Quantization, parity evals, 300-image soak, latency | 1–2 | **0.27–0.54** | ≤4.86 |
| **T4b — Context arm (WS8)** | Train + evaluate an optional-context path on the T1/T2 checkpoint | 1–2 | **0.27–0.54** | ≤5.40 |
| **T4c — Geometry arm (WS9)** | Image-only vs image+volume/depth on the same held-out images | 1–2 | **0.27–0.54** | ≤5.94 |
| **T5 — Conditional: DPO/SimPO** | Only if preference data is cheap and T3 plateaus; **drop T5 before dropping T4b/T4c** | 1–2 | **0.27–0.54** | ≤6.48 |
| Contingency | Failed runs, retries, re-verification | — | **0.50** | **≤6.98** |

The summed worst case slightly exceeds the USD 6.50 ceiling, which is why the drops are explicit and
ordered: **if P-F (GRPO) runs over cap, drop T5 first, then T4c, then T4b** — never the smoke, never
the parity/soak, and never the reserve. The minimum credible paid programme is T1 + T2 + T4
(≈USD 1.62–2.70).

### 6.3 Non-negotiable cost rules

1. Every paid run is preceded by a **20-example smoke on the exact new contract** and a CPU dry run of
   the data pipeline. No exceptions (`AGENTS.md`).
2. Every run logs actual seconds and USD to a new append-only cost log, and stops at its phase cap.
3. No run starts unless remaining budget ≥ phase estimate + USD 1.50 reserve.
4. All free work (Section 5, Section 7.1–7.3) completes before the first paid run.

---

## 7. The plan, workstream by workstream

Ordering is by ROI, and it is strict. Each item lists *what*, *why*, *files*, *verification*.

### WS1 (T0, free) — Contract alignment: make training target == production object

**What.** Replace the inference-only keys in the supervised target with the literal production
schema, and start supervising the currently-forbidden-but-required fields using *deterministically
derivable* values only.

The critical design decision: **do not let the model guess `mass_range_g`, `confidence`,
`cooking_method`, or `visible_ingredients` as ungrounded text.** `AGENTS.md` forbids supplying a
missing annotation with a guess. So the plan is to **shrink the model's contract to what is honestly
knowable from an image**, and derive the rest deterministically:

- `is_food` — supervised (grounded).
- `foods[].name` — supervised (grounded).
- `foods[].estimated_mass_g` — supervised (measured).
- `foods[].visible_ingredients` — supervised **only** where a visible-ingredient annotation exists;
  otherwise the field is **absent from the contract**, not empty-string-filled.
- `foods[].cooking_method` — supervised only where annotated; otherwise absent.
- `foods[].confidence` — **derived**, not generated: computed by the app from the model's own
  calibrated quantities (see WS3), so it can be honest.
- `foods[].mass_range_g` — **derived** by conformal prediction (WS3), not generated.
- `direct_nutrition_estimate` — supervised only where measured; system path recomputes from the
  database, and the field is reported as an estimate with provenance.

This implies a **schema v2** that is a strict subset relationship with the current one:
`schemas/food_analysis_v2.schema.json` keeps the same top-level shape, makes the
non-observable fields optional, and is the *only* schema the model is trained and decoded against.
The current `food_analysis.schema.json` remains frozen and untouched as the audit record; the v0.1
checksum claim stays intact.

**Why.** Section 1.1. This single change is predicted to move schema validity from 10.78% toward
100% and catastrophes toward 0% without touching weights — and it is a prerequisite for every later
measurement being meaningful.

**Files to touch (implementation map):**

| File | Change |
|---|---|
| `schemas/food_analysis_v2.schema.json` | new, production contract; optional derived fields |
| `schemas/training/full_food_v2.schema.json` | new, training contract == production contract |
| `src/foodmini/training/supervision.py` | allow the full-v2 contract; remove the policy error that forbids required fields **when they are grounded**; keep the ban when ungrounded |
| `src/foodmini/training/formatting.py` | one `PRODUCTION_SYSTEM_PROMPT` used for **both** training and inference; add the short-reasoning-then-JSON variant for A/B |
| `src/foodmini/training/dataset_builder.py` | emit full-v2 records; assert `validate_task_target(FULL_FOOD_SCHEMA, target)` passes for every record |
| `scripts/build_training_dataset.py` | new mixture with explicit task ratios (see WS2) |
| `scripts/generate_evaluation.py` | add the grammar-constrained generation path so eval and production share a decoder |

**Verification.** A new test that takes every `grounded_target` in the built dataset and asserts it
validates against `food_analysis_v2.schema.json`, plus a **round-trip test**: render each target the
way the app parses it and assert the app's validator accepts 100% of training targets. A model that
cannot even represent the answer cannot learn it.

### WS2 (T0/T1) — Data mixture that matches the deployment distribution

**What.** The principal run had no `food_recognition` and no `full_food_schema` records. Build a
mixture that covers the actual deployment surface:

| Task | Purpose | Target share | Source |
|---|---|---:|---|
| `full_food_v2` | learn the exact production object | ~35% | Nutrition5k with grounded fields only, generated deterministically from measured values |
| `portion_nutrition` | mass + nutrition calibration | ~30% | Nutrition5k measured |
| `food_recognition` | pure recognition, recall pressure | ~20% | Nutrition5k names; plus classification-only sources if licensed |
| `non_food` **hard negatives** | rejection robustness | ~15% | Commons + new adversarial set (WS5.2) |

Mixture must be **deterministic and seeded**, and the per-task counts asserted in a test so a silent
mixture regression is impossible (this is what happened in v0.1).

**Also add:** a small number of **abstention/uncertainty** examples teaching the model to say
`not_sure`/low confidence when the image is ambiguous (blur, extreme angle, occlusion). Selective
prediction is a production requirement, and it must be trained, not hoped for.

### WS3 (T0/T1) — Numeric calibration: the mass problem

**What.** Three complementary changes:

1. **Target representation.** Replace raw integer gram regression with a **coarse log-spaced bin**
   plus optional refinement (e.g. bins `[0, 5, 10, 20, 40, 80, 150, 300, 600+]` g, then a within-bin
   offset). This matches the heavy-tailed distribution (median 6.6 g, p90 96.2 g), reduces the
   effective vocabulary the model must control, and makes the constrained argmax stable. Report the
   bin accuracy *and* the reconstructed gram MAE.
2. **Loss.** Evaluate a **robust regression loss** on the reconstructed value (Huber / log-space MSE)
   against plain cross-entropy on digit tokens, and class-balanced sampling so the 0 g and <5 g
   components do not dominate.
3. **Interval derivation.** Implement **conformal prediction** on the calibration split to produce
   `mass_range_g` with a measured empirical coverage (target 90%, accept 88–92%). Also produce
   conformal intervals for total energy. This satisfies the honesty requirement in `AGENTS.md` — the
   interval is computed, not hallucinated — and gives a real coverage metric to report.

**Verification.** A test that the conformal quantile is computed on calibration data only and that
evaluation coverage is reported with its nominal level. A plotting/report step that emits the
predicted-mass histogram next to the ground-truth histogram, because the v0.1 constant-collapse
(109/100/10) was invisible in the aggregate MAE and obvious in the histogram.

### WS4 (T3) — GRPO / RLVR against the production metric

**What.** After contract-aligned SFT, run GRPO with **verifiable rewards** closely following the
[Food-R1](https://ar5iv.labs.arxiv.org/html/2606.04986) design:

- `r_format` — binary, output parses and validates against the frozen production schema.
- `r_set` — IoU/F1 between predicted visible-component name set and ground-truth visible set.
- `r_qty` — `2e^{−d}/(1+e^{−d})` on matched components' mass error (start with log-space distance so
  small components are not ignored).
- `r_energy` — bucketed total-energy reward (e.g. within ±20% / ±35% / else).
- `r_reject` — non-food correctness, weighted **higher** than the food rewards so rejection is not
  traded away for F1.
- Optional `r_abstain` — reward correct abstention on the adversarially-ambiguous subset.

Recipe anchors from the literature and the repo's own cost data: 8 rollouts per prompt
(Food-R1's setting), KL coefficient ~0.04, equal reward weights initially and then a small sweep,
GRPO-family algorithm (start with GRPO; evaluate [DAPO](https://export.arxiv.org/pdf/2503.14476)
clipping only if collapse appears), 2–4k prompts, budget-capped at USD 2.70.

**Why this is the right T3.** Token cross-entropy improved monotonically in v0.1 (0.305 → 0.244) while
the production metric did not move. RLVR optimises the production metric directly, which is the only
way to make schema+set+calibration improve together.

**Risks and guards.** Reward hacking (e.g. emitting many components to raise recall) → F1 not recall,
plus a component-count penalty; format collapse → keep `r_format` and validate every rollout;
instability → small LR (~1e-6, as Food-R1), KL anchor to the SFT checkpoint, and a hard step cap with
validation-based early stop. **Every rollout is validated before it can earn reward**, and rollouts
are preserved (`AGENTS.md`: raw teacher/rollout outputs are immutable artifacts).

### WS5 (T0) — Constrained decoding as the guarantee layer, and the reasoning/format decoupling test

**What.**

1. Ship the production schema as a llama.cpp JSON-schema grammar (this already works in the salvage
   path; the gap is that the *Transformers* eval path lacks it). Make generation, evaluation and
   mobile use the identical grammar and the identical prompt string.
2. **A/B the format-tax mitigation** described in
   [The Format Tax](https://ar5iv.labs.arxiv.org/html/2604.03616): (a) single-pass strict JSON vs
   (b) short free-text `analysis` then strict JSON vs (c) extended-thinking enabled then strict JSON.
   Measure *both* schema validity and content metrics, because the paper's point is that the tax hits
   content, not syntax. This is a cheap CPU/GPU-light experiment and potentially a large content win.
3. Keep the single bounded retry on semantic failure, and make failure a **structured** response
   (never leak malformed text), matching `release/mobile/README.md`.

### WS6 (T5, conditional) — Preference optimization

Only run if: preference pairs can be obtained cheaply (they can be constructed automatically from
GRPO rollouts by ranking on the same verifiable rewards), and T3 has plateaued on ≥2 consecutive
evaluations. Method: **SimPO** ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)) is the natural
first choice because it removes the reference model and the associated memory — meaningful on a
2B/24 GB budget. DPO is the fallback. Budget cap USD 0.54. This is explicitly a *maybe*, not a pillar.

### WS7 (T0) — Evaluation harness rebuild

**What.** One harness that (a) generates with the production decoder, (b) validates with the frozen
production schema, (c) computes every Section 4.2 metric including calibration and selective
prediction, (d) writes per-example raw output plus provenance, (e) refuses to score a benchmark whose
SHA-256 does not match the frozen manifest.

**Metric additions the current harness lacks:** empirical interval coverage, selective-prediction
risk/coverage curve at several confidence thresholds, predicted-mass histogram, per-cuisine and
per-hard-negative-type breakdowns, robustness degradation curve, and cross-runtime agreement
(Transformers/GGUF/MLX) — the last one because the repo already found a 35.58% component F1 agreement
between Transformers and BF16 GGUF that nobody should ship without investigating.

### WS8 (T1/T4) — Context conditioning: the largest published lever we have not used

**What.** Condition the model on cheap, on-device, user-consented context that is available before or
alongside the photo: meal slot and time of day, prior-meal summary (text), locale/cuisine prior, the
user's own correction history, and optionally an in-frame reference object or known utensil size.
Implement as a structured, optional input block in the prompt with a trained "context absent" path so
the model degrades gracefully to image-only.

**Why.** ACETADA measured up to **−41 kcal** calorie MAE and **−55 g** portion MAE from adding GPS +
timestamp + metadata across eight LMMs — larger than the entire measured v0.1 adapter gain
(`reports/EVALUATION_REPORT.md`: mass MAE 59.18 → 45.13 g). It requires no new vision capability.

**Design rules.**
- Context is **optional and explicit**; the model must never invent it.
- Every context-conditioned run is evaluated **both with and without** context, and the delta is
  reported. A context gain that only appears when context is present is not a model improvement.
- **Privacy:** any location signal stays on-device, is coarse (city-level or cuisine-prior only),
  never transmitted, and is covered by the model card's privacy wording. This is a hard constraint,
  not a preference.
- **Leakage check:** context must not encode the answer. Meal-slot priors are acceptable; the
  dataset's own calorie total is not.

**Acceptance:** a controlled arm showing the context delta on the frozen benchmark, with the
privacy statement updated in the model card.

### WS9 (T1/T4) — Geometry and multi-view: the second-largest published lever

**What.** Test whether a second view, a depth cue (LiDAR / ARKit on iPhone Pro), or an in-frame
fiducial reference object materially reduces mass error, using the depth/metadata that Nutrition5k
already provides for roughly 3.5k dishes.

**Why.** Nutrition5k's own baselines: image-only mass MAE 40.4 g / 18.8%, image + volume scalar
**29.4 g / 13.7%**, depth-as-4th-channel calorie 47.6 / 18.8%. MetaFood challenges report volume MAPE
~3–11% for 3D/multi-view methods. Single view is the weak regime.

**Design rules.**
- Decide the product capture contract **before** freezing the mass gate: strictly one RGB photo, or
  an optional guided second capture.
- If multi-view is allowed, the app owns the geometry (segmentation + depth/volume → density table)
  and the model only names components; do not ask a 2B model to do metric reconstruction in text.
- **Learn from the capture bias risk:** Nutrition5k was captured by a fixed robotic rig and the
  original authors warn models can exploit reusable background structures. Any geometry model must be
  evaluated on the robustness grid (Section 5.4), not just on the frozen set.

**Acceptance:** a measured mass-MAE comparison of image-only vs image+geometry on the same held-out
images, with the gate set from the winning capture contract.

### WS10 (T4) — Quantization, parity, device

**What.** Re-run the GGUF + MLX build on the *new* model, re-run parity evals, and only then run the
300-image soak. Add MXFP4/int8 alternatives if the pinned llama.cpp supports them, since the repo
found a genuine precision/quality interaction (BF16 vs Q4 decision agreement 96%, component F1 −4.63
points). **Gate:** Q4 must stay within a predeclared delta of BF16 on every primary metric, otherwise
fall back (the repo already has that rule; keep it).

---

## 8. Phased execution with operator gates

Every phase ends at an operator review, per `AGENTS.md`.

| Phase | Name | Compute | Deliverable | Exit gate |
|---|---|---|---|---|
| **P-A** | Contract design + schema v2 + supervision refactor | CPU, $0 | new schemas, updated `supervision.py`/`formatting.py`, full test suite green | operator approves the v2 contract and the honesty rules |
| **P-B** | Benchmark rebuild (visibility labels, hard negatives, calibration set, robustness grid) | CPU, $0 | new frozen manifests + SHA-256 + preparation report | benchmark frozen **before** any training; operator approves |
| **P-C** | Harness rebuild + conformal module + CPU dry run | CPU, $0 | eval harness, conformal coverage proof on calibration set | 20-example CPU dry run of the whole chain passes |
| **P-D** | Paid smoke on the new contract | ~0.05 h | 20-example smoke: forward/backward/save/resume/reload/generate | all smoke gates pass or the run is aborted |
| **P-E** | T1/T2 SFT sweep (3 configs, early stop) | 5–8 h | best checkpoint by frozen validation | capability gates improve **and** structure gates hold |
| **P-E2** | **WS8 context arm** (with/without context, same checkpoint) | 1–2 h | measured context delta | delta is real and privacy rule holds; otherwise context is dropped, not faked |
| **P-F** | T3 GRPO | 6–10 h (hard cap) | RL checkpoint + preserved rollouts | production metric improves over P-E; no reward hacking |
| **P-F2** | **WS9 geometry arm** (image-only vs image+geometry) | 1–2 h | measured mass-MAE comparison | decides the capture contract and therefore the frozen mass gate |
| **P-G** | Quantize + parity + soak | 1–2 h | GGUF/MLX artifacts + parity + latency | Q4 within predeclared delta of BF16 |
| **P-H** | Operator-owned device test | off-GPU | iPhone latency/memory/thermal/quality record | device gates pass |
| **P-I** | Release packaging + model card update | $0 | model card with honest measured numbers | operator approves publication |

**Budget guard:** P-E2 and P-F2 are the designated drops if P-F runs over cap. Neither is required for
a shippable release; both are required before *claiming* the improvements they are meant to measure.

**Absolute rules carried from v0.1:** never weaken a gate to pass a run; if the smoke fails, stop and
fix, do not proceed; never use the frozen test set for selection; never present planned work as done.

---

## 9. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Benchmark changes make v0.1 numbers non-comparable | certain | medium | publish both; label the old set "annotation-convention benchmark" and keep it as a historical record |
| Contract v2 is a "moving goalposts" perception | medium | high | freeze v2 with the operator **before** training, publish the exact diff vs v1, and keep v1 untouched |
| Conformal coverage fails on the phone distribution shift | medium | medium | robustness grid + per-slice coverage; degrade gracefully to wider intervals, never to fake precision |
| GRPO reward hacking (component spam) | high if unguarded | high | F1 not recall, count penalty, format reward, every rollout validated, human read of 50 rollouts before trust |
| 2B model cannot reach the mass target | medium | medium | the gate is set below the 8B Food-R1 reference; if missed, ship honest calibrated intervals and abstention rather than fake accuracy |
| Budget overrun | medium | high | hard caps per phase, USD 1.50 reserve untouched, T3 is the designated drop, watchdog already exists |
| Licensing on new data | medium | high | no new dataset without verified licence evidence; prefer building a small fully-cleared internal slice; keep the Indian slice blocked until proven |
| Image data absent locally | certain | blocking for execution | all image work happens on the Pod under a new approval; CPU-only phases are designed to be executable without images where possible |

---

## 10. What I would do first, concretely

If the operator approves only the free tier, do exactly this, in order:

1. Freeze the v2 contract (WS1) and write the round-trip validation test.
2. Rebuild the benchmark with visibility labels and hard negatives (WS5.2 / Section 5).
3. Re-run the **existing** v0.1 adapter through the new harness with grammar-constrained decoding and
   the matching prompt. This costs ~$0 and will quantify exactly how much of the 89.71% catastrophe
   rate was contract and how much was capability. **This single measurement determines the size of
   the paid plan.**
4. Implement conformal intervals on the calibration split and report real coverage.
5. Only then request P-D/P-E approval with a measured justification.

Step 3 is the highest-information, lowest-cost action available in this entire project. It should be
done before a single additional dollar of GPU time is spent.

---

## 11. References

Primary sources used above:

- The Format Tax — <https://ar5iv.labs.arxiv.org/html/2604.03616>
- Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning (EMNLP 2023) —
  <https://aclanthology.org/2023.emnlp-main.674/>
- Food-R1: A Unified Multi-Task Food Vision-Language Model with Reinforcement Learning —
  <https://ar5iv.labs.arxiv.org/html/2606.04986>
- ACETADA: controlled-feeding LMM nutrition benchmark (portion/calorie MAE, metadata lever) —
  <https://ar5iv.labs.arxiv.org/html/2507.07048>
- January Food Benchmark (CC BY 4.0 external benchmark) — <https://arxiv.org/html/2508.09966>
- MetaFood3D (CC BY-NC 4.0, measured mass + mesh volume) — <https://ar5iv.labs.arxiv.org/html/2409.01966>
- Nutrition5k (CC BY 4.0 dataset + reference baselines) — <https://arxiv.org/html/2103.03375v2>
- DAPO: An Open-Source LLM Reinforcement Learning System at Scale —
  <https://export.arxiv.org/pdf/2503.14476>
- SimPO: Simple Preference Optimization with a Reference-Free Reward —
  <https://arxiv.org/abs/2405.14734>
- GRPO (DeepSeekMath) — <https://arxiv.org/abs/2402.03300>
- QLoRA — <https://arxiv.org/abs/2305.14314>
- Efficient guided generation for LLMs (Outlines) — <https://arxiv.org/abs/2307.09702>
- FoodSeg103 SOTA reference (Swin-TUNA, 2025) — <https://arxiv.org/html/2507.17347>
- Qwen/Qwen3.5-2B — <https://huggingface.co/Qwen/Qwen3.5-2B>
- Nutrition5k and MobileSalvage internals are cited from committed repository reports and artifacts
  listed inline above.

**Datasets excluded on licence/provenance grounds (do not enter training):** MM-Food-100K and
CalorieBench-80K (non-commercial, model-generated portion/calorie labels), Food-101N (non-commercial),
MetaFood3D and FoodInsSeg (non-commercial), Food2K (gated restrictive agreement), VIREO Food-172
(licence unverified). See `reports/POST_TRAINING_LITERATURE_REVIEW.md` §1.8 for the full audit.

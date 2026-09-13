# Literature Review: Post-Training Methods for FoodMini-2B

Scope note: this is a **decision-focused** review. Each entry states what it is, what it changes in
this project, and how strong the evidence is. Every claim is either linked to a primary source or
explicitly marked as engineering judgement. Where I could not verify a specific numeric claim, I say
so rather than quoting a number.

---

## 1. Method-by-method assessment

### 1.1 Supervised fine-tuning (SFT) with LoRA/QLoRA — **necessary, and the first thing to fix**

- **What:** LoRA adapters on a frozen quantized base
  ([QLoRA, Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)). v0.1 used NF4 double-quant,
  BF16 compute, rank 16, alpha 32, language-only LoRA on 186 discovered modules, frozen vision tower.
- **Repo evidence:** the adapter produced real gains on recognition and mass and *zero* gain on
  structure. `reports/TRAINING_REPORT.md` shows validation token loss falling monotonically
  (0.305 → 0.244) while catastrophes stayed at ~90%. **Token cross-entropy is a poor proxy for this
  task.** This is the single most important methodological lesson in the repo.
- **The actual SFT defect:** not the hyperparameters — the **target contract**. See
  `POST_TRAINING_PRODUCTION_PLAN.md` §1.1. SFT is still required to teach the v2 contract; it is just
  not the thing that was missing.
- **LoRA configuration guidance:** rank 16 is small for a task that must learn a wholly new output
  grammar. A rank sweep (16/32/64) with the fixed contract is cheap insurance — one extra epoch at
  rank 32 costs roughly USD 0.64–1.00 at the repo's measured rate. Whether unfreezing the vision
  tower helps is genuinely task-dependent and **should be measured, not assumed**; the frozen-tower
  choice was a budget decision, not an empirical result.
- **Evidence strength:** high for "QLoRA works at this scale"; medium for any specific rank/target
  recommendation on Qwen3.5-2B, because I found no public ablation for this exact base.

### 1.2 Constrained decoding — **the cheapest large win available, with a known cost**

- **What:** mask tokens that cannot occur under a JSON-schema grammar
  ([Willard & Louf, Outlines](https://arxiv.org/abs/2307.09702);
  [Geng et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.674/)).
- **Repo evidence, both directions:** the salvage run reached **100% JSON validity, 100% semantic
  validity, 0% catastrophic output** with a llama.cpp JSON-schema grammar — but matched-component
  **mass MAPE exploded from 74% to 552%**, with 40% of predictions collapsing onto `109`
  (`reports/salvage/EVALUATION_REPORT.md`). EMNLP 2023 reports GCD *improving* structured tasks;
  the repo's mass result shows the counter-case.
- **Why this happens:** GCD samples from `p(x)·1[x valid]`, which is biased relative to `p(x)`. For a
  diffuse numeric distribution, greedy decoding under the grammar picks the mode. The repo's component
  mass distribution is heavy-tailed (median 6.6 g, p90 96.2 g), which is exactly the bad case.
- **Decision:** use GCD — it converts ~90% catastrophes into ~0% for free — **and** remove the
  numeric fragility at its source by emitting a bucketed target
  (`src/foodmini/evaluation/calibration.py` is a working implementation of that ladder).
- **Evidence strength:** high; the repo contains both the win and the loss as measured artifacts.

### 1.3 The format tax and reasoning/format decoupling — **a cheap, unmeasured opportunity**

- **What:** ["The Format Tax"](https://ar5iv.labs.arxiv.org/html/2604.03616) decomposes the accuracy
  cost of structured output into a **prompt-level** cost (dominant) and a **decoder-level** cost
  (minor), across 6 open-weight + 4 API models, 4 formats, and 4 task families. Few-shot examples and
  explicit schema descriptions **do not** close the gap; **decoupling reasoning from formatting does**
  (either a two-pass "answer freeform, then reformat" pipeline, or extended thinking inside one
  generation).
- **Why it matters here:** v0.1's prompt is *pure* format instruction with no reasoning budget, and it
  differs from the training prompt. That is the maximum-tax configuration. A named A/B
  (`direct_json` vs `analysis_then_json`, see `reports/POST_TRAINING_ACTION_LIST.md` A3) is one of the
  cheapest potentially-large content improvements available — and, crucially, the paper warns that the
  tax shows up in **content metrics (mass, recognition), not schema validity**, so the A/B must score
  content, not just parse rate.
- **Caveat:** the paper reports near-zero format tax for recent *closed-weight* models, so the effect
  size on a 2B open-weight model is likely to be the large end — but it must be measured on our task.
- **Evidence strength:** high for the phenomenon; unknown for the magnitude on this model.

### 1.4 RL with verifiable rewards (GRPO family) — **the right tool for the real capability gaps**

- **What:** [GRPO](https://arxiv.org/abs/2402.03300) removes the value critic by normalising rewards
  within a sampled group; [DAPO](https://arxiv.org/abs/2503.14476) adds decoupled clipping and dynamic
  sampling for stability at scale.
- **Why it fits this task specifically:** our reward is **checkable by a function** — schema validity,
  component-set F1, mass error, non-food correctness. That is precisely the RLVR regime, and it lets
  training optimise the production metric that SFT failed to move.
- **Peer-reviewed recipe for this exact domain:** [Food-R1](https://ar5iv.labs.arxiv.org/html/2606.04986)
  (Qwen3-VL-8B) uses CoT cold-start SFT then GRPO with four rewards: ingredient-match IoU,
  ingredient–quantity match `r_qty = 2e^{−d}/(1+e^{−d})` with `d = |v_pred − v_ref|`, total-nutrition
  match, and a **binary format reward**. Reported Nutrition5k: **calorie MAE 27.6 (14.4% MAPE), mass
  MAE 44.3 g (18.0%)**; Food-101 top-1 95.21%; VireoFood-172 ingredient F1 84.61%. Their GRPO settings:
  8 completions per prompt, KL coefficient 0.04, LR 1e-6, equal reward weights.
- **Critical reading for this project:** Food-R1 is an **8B** model. Its 44.3 g mass MAE is the honest
  external reference for "well-post-trained food VLM". A 2B model should be expected to land *worse*
  than that, so any plan promising sub-20 g mass MAE on Nutrition5k is not credible. That is why the
  gate in the main plan is ≤25 g **on a visibility-filtered, matched subset** and is explicitly
  compared against constant-predictor baselines.
- **Risk:** reward hacking via component spam. Guard with F1 (not recall), a component-count term, and
  mandatory validation of every rollout before it can earn reward.
- **Evidence strength:** high that RLVR helps structured/verifiable tasks; medium that a 2B model gets
  the same relative gain as an 8B one.

### 1.5 Preference optimisation (DPO / SimPO / KTO / ORPO) — **conditional, not a pillar**

- **What:** learn from pairwise (or binary) preferences. [SimPO](https://arxiv.org/abs/2405.14734)
  removes the reference model, which matters on a 2B/24 GB budget.
- **VLM-specific evidence:** preference tuning has been used to reduce hallucination
  (e.g. [POVID, arXiv:2402.11411](https://huggingface.co/buckets/huggingchat/papers-content/tree/2402/2402.11411.md)),
  which maps onto FoodMini's "overclaims hidden ingredients" failure.
- **Why it is only conditional here:** it needs preference pairs, and our strongest signal is already
  a verifiable scalar (so RLVR dominates). Preference tuning is the right *follow-up* when the reward
  signal saturates or when we want to shape abstention/honesty, and pairs can be harvested for free
  from GRPO rollouts ranked by the same verifiable rewards.
- **Evidence strength:** high for DPO-family methods generally; medium for a unique benefit over GRPO
  in a verifiable-reward setting.

### 1.6 Calibration and uncertainty — **required by the schema, best solved exactly**

- **What:** the production schema demands integer `mass_range_g`; `AGENTS.md` forbids guessing an
  absent annotation. Those two constraints together mean the interval must be **derived**, not
  generated.
- **Method:** split conformal prediction with the absolute-residual score gives a finite-sample
  marginal coverage guarantee and, unlike a model-generated range, is **measurable**
  (empirical coverage vs nominal level). Implemented and tested in
  [`src/foodmini/evaluation/conformal.py`](../../src/foodmini/evaluation/conformal.py) and
  [`tests/test_calibration.py`](../../tests/test_calibration.py); the Gaussian sanity check recovers
  ≈0.92 empirical coverage at nominal 0.90.
- **Alternative considered:** quantile/evidential regression heads. Those need architectural changes
  and more training signal than 1.7k examples justify. Conformal is strictly better value here.
- **Evidence strength:** high (conformal prediction is a mature, assumption-light technique).

### 1.7 Distillation from a larger teacher — **previously rejected for good reason; keep it rejected as labels, usable as rollouts**

- **Repo evidence:** 25 Food-R1 responses were generated; **23 rejected, 2 review, 0 accepted**
  (`MODEL_CARD.md`), and zero teacher data entered training. That was the correct call under
  `AGENTS.md`'s "Food-R1 is a noisy teacher, not ground truth".
- **Reassessment:** the lesson is narrower than "distillation is unusable". Teacher output is untrusted
  **as a label**, but a larger model's output is still useful as a *proposal distribution* to be
  filtered by the same deterministic checks we can run ourselves (schema validity, mass plausibility,
  visibility consistency, agreement with measured values). Rejection sampling against **measured**
  Nutrition5k values is legitimate; copying teacher text is not.
- **Evidence strength:** high for the repo's rejection decision; medium for the value of filtered
  resampling given the tiny teacher budget.

### 1.8 Datasets and benchmarks — verified licence and annotation audit

Assessed against primary sources. **[V] = fetched from the primary source; [U] = unverified, do not
rely on it.**

| Dataset | Licence | Size | Component mass? | Masks? | Verdict |
|---|---|---|---|---|---|
| **Nutrition5k** [V] | **CC BY 4.0, explicitly "even commercially"**; Google captured the images itself | ~5,006 plates, 181 GB, depth for ~3.5k | **Yes — weighed on a ±1 g scale**, per-ingredient grams + USDA nutrition | No | **Keep as the core supervision source** — the only public set with weighed component mass |
| **Food-101** [V] | **No licence stated**; images are third-party (Foodspotting) | 101 classes / 101,000 | No | No | Evaluation only; assume non-commercial. Official page warns of label noise |
| **Food-101N** [V] | **Non-commercial research only**; "we may not own the underlying rights" | ~310k, ~20% noise | No | No | Do **not** use for a shipped model |
| **Food2K** [V] | Application-gated signed agreement; crawling disallowed | 2,000 classes / 1,036,564 | No | No | Only with explicit approval |
| **FoodSeg103 / 154** [V] | **Apache-2.0 for code only**; images appear Recipe1M-derived; annotation licence unstated; password-gated | 7,118 → 9,490 | No | **Yes — ingredient semantic masks** | Usable only if image rights are resolved; currently **unverified** |
| **FoodInsSeg** [V] | **CC BY-NC-SA 4.0** | same 7,118 images, 119,048 instance masks | No | Yes (instances) | Research only |
| **MetaFood3D** [V] | **CC BY-NC 4.0**, gated | 637–743 objects (sources conflict) | **Yes — measured weight + mesh volume ⇒ density** | Yes (3D, RGB-D, point clouds) | Density priors and geometry benchmarks; **not commercial**; single objects, not plated dishes |
| **UECFoodPixComplete** [V] | Non-commercial only | 10,000 images, 102 dish classes | No | Dish-level | Research only |
| **UECFood-256** [V] | Non-commercial only | 256 classes + bboxes | No | No | Research only |
| **VIREO Food-172** [U] | **Unverified** | 172 Chinese classes / 110,241 [U] | No | No | Do not use until the licence is confirmed |
| **January Food Benchmark (JFB)** [V] | **CC BY 4.0** | 1,000 real mobile photos, human-validated name + ingredients + macros | No | No | **Best licence-clean holistic eval benchmark.** Adopt as a secondary evaluation |
| **ACETADA** [V] | Release "planned" — **not yet available** [U] | 806 controlled-feeding images; dietitian-verified weights ±0.1 g; fiducial scale marker | Yes | No | Watch it; strongest future external validation set |
| **BenchSeg / FoodKit** [V] | CC BY-NC-ND 4.0 | 55 scenes, 25,284 frames | No | Multi-view | Research only |
| **MM-Food-100K** [V] | **OpenRAIL-M but card states non-commercial; separate commercial licence required** (Codatta) | 100,000 images (of a 1M pool) | No — `portion_size` and calories are **model-generated** | No | **Reject as ground truth.** Teacher-generated labels |
| **CalorieBench-80K** [V] | OpenRAIL tag only; inherits the same Codatta image pool → assume non-commercial [U exact terms] | 80K filtered from MM-Food-100K, 75K/5K split | No — labels are GPT-4.1/Qwen2.5-VL-72B/GPT-4o derived | No | **Use its numbers as an external reference, never as labels** |

**The cross-cutting finding that shapes the plan (verified):** *no public dataset provides plated
mixed-dish component masks together with component mass.* Nutrition5k has mass but no masks;
FoodSeg103/FoodInsSeg have masks but no mass. That intersection is exactly where teacher-generated
labels would be least trustworthy. This independently confirms the repo rule to prefer grounded labels
over teacher labels, and it is why the visibility-annotation pass (main plan §5.1) is work we must do
ourselves rather than download.

**Direct consequence for this repo's rules.** The two largest food-VLM training sets available —
MM-Food-100K and CalorieBench-80K — are (a) **not commercially licensed** and (b) annotated by
models, not weighed. `AGENTS.md` already forbids treating an unverified dataset as commercially usable
and treats teacher output as noise, so both must stay out of training. They are useful only to
contextualise published numbers. This also closes the "just train on a bigger food dataset" shortcut:
there is no large, licence-clean, weighed food dataset other than Nutrition5k.

### 1.9 Portion estimation: geometry is the evidence-backed big lever

- **Nutrition5k's own baselines** [V] on the official test split: 2D direct calorie **70.6 kcal /
  26.1%**, mass **40.4 g / 18.8%**; depth as a fourth channel calorie **47.6 / 18.8%**; **image +
  volume scalar mass 29.4 g / 13.7%**; end-to-end calorie **41.3 / 16.5%**.
- **Depth exists for roughly 3.5k of ~5k dishes** (overhead Intel RealSense D435). Our frozen
  manifests currently ignore it.
- MetaFood challenges report volume MAPE around **3–11%** for methods using 3D/multi-view, versus
  far worse for monocular multi-food [V]. **Single view is the weak regime; multi-view/depth is the
  strong one.**
- The repo's own numbers fit that story: v0.1 matched-component mass MAE 31.4 g at only 13.5%
  name-match coverage, i.e. already near the image-only ballpark and far from the volume-augmented
  references.

**Consequence for the gate:** if the product allows a second capture path (depth, LiDAR on iPhone Pro,
a fiducial reference object, or a short multi-view sweep), the mass gate should be set against the
volume-augmented references (~13–19% relative), not the image-only ones. If it is strictly one RGB
photo, the gate must be set honestly at the image-only level and the uncertainty carried by conformal
intervals. This is a product decision, not a modelling one.

### 1.10 External reference numbers (all verified from primary sources)

These are the numbers a credible FoodMini release should be positioned against. **Note that the
largest published food VLM still does worse on mass than on calories**, which is why mass is the gate
that matters here.

| Benchmark | Metric | Best published | Source |
|---|---|---|---|
| **Nutrition5k** | calorie MAE | Food-R1 **27.6 kcal / 14.4%**; FoodLMM 67.3 / 26.6%; RoDE 52.4% | [Food-R1](https://ar5iv.labs.arxiv.org/html/2606.04986) Table 5 |
| **Nutrition5k** | mass MAE | FoodLMM **39.7 g / 20.7%**; Food-R1 44.3 g / 18.0% | same |
| **Nutrition5k** (2D vs depth) | mass MAE | 2D 40.4 g / 18.8%; **image+volume 29.4 g / 13.7%** | Nutrition5k paper |
| **CalorieBench-80K** | calorie MAE | Food-R1 **42.56**; FoodLMM-s1 57.99; GPT-4o-mini 88.40; Qwen3-VL-8B 195.18; LLaVA-7B 200.79; Gemini-2.5-flash 301.87 | [Food-R1](https://ar5iv.labs.arxiv.org/html/2606.04986) Table 1 |
| **Food-101** | top-1 accuracy | **Food-R1 95.21%**; RoDE 94.02; FoodLMM 93.93; PRENet 91.13 | same, Table 3 |
| **VIREO Food-172** | ingredient F1 | **Food-R1 84.61** (IoU 78.50); RoDE 73.54; FoodLMM 68.97 | same, Table 3 |
| **FoodSeg103** | mIoU | Swin-TUNA **50.56**; FDSNet 47.34; FoodSAM 46.42; SeTR 45.1 | [Swin-TUNA](https://arxiv.org/html/2507.17347) |
| **UECFoodPixComplete** | mIoU | Swin-TUNA 74.94; FoodSAM 66.14; DeepLabv3+ 55.5 | same |
| **ACETADA** (zero-shot LMMs) | portion MAPE | 26–43% (GPT-4o 33.4%) | [ACETADA](https://ar5iv.labs.arxiv.org/html/2507.07048) |

The CalorieBench row is a good sanity check on how weak specialist VLMs still are: on
model-generated calorie labels, **six of eight strong baselines have a negative R²**, i.e. they are
worse than predicting the mean. FoodMini v0.1's direct calorie MAE of 102.77 kcal and negative-R²-like
behaviour sits inside that same regime. This is not a reason to lower the bar; it is the reason the
plan leans on deterministic database lookup plus calibrated intervals rather than on the model's
nutrition head.

### 1.11 VLM vs dietitian, and the metadata lever

- **ACETADA** [V] (806 controlled-feeding images, 152 participants, dietitian-verified consumed
  weights): across eight LMMs including GPT-4o, GPT-4.1, Claude 3.7 Sonnet, Gemini 2.5 Pro, Qwen2.5-VL
  and Gemma-3, **zero-shot calorie MAE was ~166–211 kcal (MAPE 23–34%)** and **portion MAPE 26–43%**
  (GPT-4o baseline 260 g / 33.4%). Its documented failure modes are exactly FoodMini's: hallucinated
  portions, region-specific dish misidentification, invisible oil/butter, occlusion, depth ambiguity,
  mixed dishes.
- **The most decision-relevant number in that paper:** adding **GPS + timestamp + food metadata**
  reduced calorie MAE by up to **~41 kcal** and portion MAE by up to **~55 g** — larger than the
  entire measured effect of the v0.1 adapter.

**This is an evidence-backed workstream the v0.1 design omitted entirely.** Production should condition
on cheap context (meal slot and time of day, prior meals, locale/cuisine prior, user-corrected
history, optional in-frame reference object). It is a text-side input, needs no new vision
capability, and its published effect size exceeds what SFT alone delivered. It must be trained and
evaluated as a labelled arm, with a strict rule that any location/locale use stays on-device and
user-consented, consistent with the model card's privacy positioning.

---

## 2. Ranked recommendation by return on investment

| Rank | Method | Cost | Expected effect | Why this rank |
|---|---|---|---|---|
| **1** | **Contract alignment (SFT on the exact production object + matching prompt)** | ~USD 0.6–1.4 | schema validity 11% → ~100%; catastrophes ~90% → ~0% | The repo already proves structure is free once contracts match; without this, every other measurement is noise |
| **2** | **Constrained decoding as the production guarantee layer** | USD 0 | 100% parse, 0% catastrophe, 0 crashes | Already demonstrated in the salvage run; no training needed |
| **3** | **Benchmark rebuild + visibility-aware metrics + constant-predictor baselines** | USD 0 | turns unfalsifiable numbers into falsifiable ones | Revealed that 53% of "ground truth" components are <5 g and that the model beats a constant only on the 13.5% it attempts |
| **4** | **Calibrated numeric supervision (mass buckets + robust loss) and conformal intervals** | ~USD 0.5–0.8 | fixes the mode-collapse (109/100/10) and makes ranges honest | Addresses the one failure GCD makes *worse*; conformal turns honesty into a measured metric |
| **5** | **GRPO / RLVR with format + set-F1 + quantity + rejection rewards** | ~USD 1.6–2.7 | the only method that optimises the production metric directly | Token loss moved while production metrics did not; Food-R1 validates this exact reward design for this exact domain |
| **6** | **Format-tax A/B (`analysis_then_json` vs `direct_json`)** | ~USD 0–0.3 | potentially large content gains at near-zero cost | Cheapest untested hypothesis in the project; must score content, not parse rate |
| **7** | **Preference optimisation (SimPO/DPO)** | ~USD 0.3–0.5 | hallucination/abstention shaping | Only worthwhile once RLVR saturates; pairs are free from rollouts |
| **8** | **Vision-tower unfreezing / rank sweep** | ~USD 0.6–1.0 | unknown, task-dependent | Worth one controlled arm, not a default; the frozen tower was a budget choice, not a finding |
| **9** | **Teacher resampling as filtered proposals** | ~USD 0.2–0.5 | possibly better hard examples | Legitimate only against measured ground truth; keep the "noisy teacher" rule intact |

**Explicit non-recommendations:**
- More epochs on the existing v0.1 mixture. `reports/ERROR_ANALYSIS.md` already concludes this is not
  justified, and the contract is wrong regardless.
- Chasing an aggregate "calories MAE" headline without fixing name normalisation and entity-link
  coverage — the repo's 26.96% coverage made the database route look worse than direct generation;
  that is a pipeline-coverage result, not a nutrition-science result.
- Any claim of Indian-cuisine capability without a licence-verified evaluation slice.

---

## 3. What I could not verify (and how to close each gap)

1. **A published rank/alpha/target-module ablation for Qwen3.5-2B multimodal QLoRA.** I found no
   authoritative source. Close it with one controlled arm inside the planned sweep, not with a guess.
2. **The magnitude of the format tax on a 2B food VLM.** The phenomenon is well supported; the effect
   size on our task is unknown. Close it with the P-C A/B, which is free.
3. **Whether component recall above ~40% is achievable against Nutrition5k's full label set.** The
   visibility analysis suggests a large fraction of the label set is not visually recoverable at all.
   Close it with the visibility annotation pass *before* setting the recall gate.
4. **Licence status of several candidate cuisine-diverse datasets.** Not verified here; `AGENTS.md`
   forbids treating an unverified dataset as commercially usable. No new dataset may enter training
   until its licence is evidenced in the manifest.

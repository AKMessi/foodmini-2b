# FoodMini-2B v2 — Final Social Launch Copy (Zero AI Slop)

> **Pro tip for X algorithm reach:** Attach `paper/launch_video/FoodMini-2B-v2-Launch.mp4` directly to Post 1 and keep external links in Reply 1 (or the final reply) so X doesn't suppress reach on the main video post.

---

## Option A: Single-Post Video Banger (Best for X Reach)

### Post 1 *(attach `FoodMini-2B-v2-Launch.mp4`)*
my v0.1 2B food model was embarrassing. 10.8% valid JSON, 188 kcal error, and it guessed "109g" literally 108 times in a row.

spent ~$10 on colab rebuilding the whole stack on Qwen3.5-2B instead of throwing more parameters at it.

FoodMini-2B v2 is live now — 1.3 GB Q4_K_M, Apache-2.0, runs in 0.35s on A100 / 0.61s on L4, 0 crashes across 768 untouched test images:

- 61.9 kcal DB calorie MAE (BF16) / 63.0 (Q5) / 64.2 (Q4) — beats Google's Nutrition5k CVPR'21 single-RGB baseline (~70.6 kcal) without the VLM predicting a single calorie
- 16.5g visible mass MAE (44% lower than per-food constant median baselines)
- 99.0% balanced acc on 300 hard non-food negatives (menus, receipts, empty plates, pet food)
- 90.4% empirical 90% split conformal coverage

the trick wasn't a bigger model. stop asking a 2B VLM to memorize USDA tables. let the VLM output visible items + log mass buckets, and let a deterministic 13.5k-entry USDA linker + conformal layer do the math.

weights, paper (with DOI), and code below.

### Reply 1 *(links + honest caveat)*
everything is open (Apache-2.0, 100% commercial-clean data — no scraped non-commercial sets):

GGUFs (Q4_K_M, Q5_K_M, Q8_0, BF16 + mmproj + imatrix):
https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF

paper on alphaXiv (DOI: 10.83249/pydw-1j71):
https://www.alphaxiv.org/abs/2612.foodmini

code + reproducible colab notebooks:
https://github.com/AKMessi/foodmini-2b

one honest caveat: this is trained/benchmarked on Nutrition5k cafeteria dishes and is obviously not a medical device. also we tested passing a scalar LiDAR plate volume in text and it did basically nothing (34.65g vs 34.67g plate MAE) — left that negative result right in the paper.

---

## Option B: Full 5-Post Engineering War-Story Thread (X)

### 1/5 *(attach `FoodMini-2B-v2-Launch.mp4`)*
my first 2B food VLM was awful: 10.8% valid JSON, 188 kcal calorie error, and it collapsed onto guessing "109g" 108 times in a row.

instead of scaling up, I spent ~$10 on colab fixing the contract, post-training, and quantization on Qwen3.5-2B.

today I'm open-sourcing FoodMini-2B v2 (1.3 GB GGUF, Apache-2.0):
- 61.9 kcal DB calorie MAE (63.0 Q5 / 64.2 Q4) — beats Nutrition5k CVPR'21 RGB (~70.6 kcal) without directly regressing a single calorie
- 16.5g mass MAE (44% better than per-food median baselines)
- 99.0% balanced acc on 300 hard negatives (0% FPs on menus/receipts)
- 90.4% empirical 90% conformal coverage
- 0.35s mean latency, 0/768 crashes

what actually moved the needle (and what didn't):

### 2/5 *(attach `paper/figures/fig1_accuracy_progression.png`)*
1. stop asking a 2B model to memorize calorie tables.

v0.1 failed because the schema forced it to hallucinate calories, macros, and ranges it was never grounded on.

in v2, the VLM only emits compact JSON in coarse-to-fine order:
is_food -> ambiguity -> foods[name -> mass_bucket -> estimated_mass_g]

then a deterministic app layer links each item to 13,545 public-domain USDA FoodData Central records and attaches split conformal intervals.

funny bug we caught along the way: our first USDA linker had 57% coverage because naive substring matching tagged "Strawberries, canned" as "raw" ("raw" is inside "strawberries") and "Rice, uncooked" as "cooked". fixing 4 bugs like that jumped USDA coverage from 27% -> 99.5% and cut oracle calorie MAE 3.6x with zero extra GPU spend.

### 3/5 *(attach `paper/figures/fig2_calibration_and_buckets.png`)*
2. curing mode collapse took 3 things together:
- full BF16 LoRA (no NF4) adapting LM + multimodal projector (visual.merger) + top-4 ViT blocks at 393k pixels
- 2.5x cross-entropy loss weight specifically on mass_bucket and integer gram tokens so JSON syntax doesn't drown out numbers
- 400-step GRPO/DAPO RLVR with a smooth live USDA calorie reward + shifted-log mass kernel + 2x-weighted non-food rejection

result: mode collapse completely gone (126 unique gram values, 65% exact bucket / 97% within-1 bucket acc), and disjoint Layer-3 split conformal intervals hit 90.4% (BF16) and 89.7% (Q4) empirical coverage on 768 untouched images.

### 4/5
3. Qwen3.5's hybrid Gated-DeltaNet layers hate naive quantization.

in v0.1, BF16 vs GGUF only agreed on 35.6% component F1.

computing a domain imatrix on held-out v2 JSON completions + fixing --jinja / enable_thinking=false + grammar decoding fixed it:
- 99.6% binary parity (765/768) between BF16 and Q4_K_M
- 76.9% component F1 parity on Q5_K_M
- Q4_K_M actually beat BF16 on ground-truth F1 (0.631 vs 0.611) while running 7.6x faster (0.35s mean, 0/768 crashes).

also an honest negative result: passing a single scalar RealSense/LiDAR plate volume in the prompt did almost nothing (34.65g vs 34.67g plate MAE). one plate-level number can't tell the encoder which item is tall vs flat greens — real 3D lift needs per-component depth fusion.

### 5/5
all weights, code, SHA-256 manifests, and the 7-page technical report are public (Apache-2.0, 100% commercial-clean data — Qwen3.5-2B + Nutrition5k CC-BY-4.0 + USDA Public Domain + Wikimedia Commons):

Hugging Face GGUFs (Q4_K_M / Q5_K_M / Q8_0 / BF16 + mmproj):
https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF

alphaXiv paper (DOI: 10.83249/pydw-1j71):
https://www.alphaxiv.org/abs/2612.foodmini

GitHub (code + end-to-end Colab notebooks):
https://github.com/AKMessi/foodmini-2b

if you run it on real messy phone photos or non-Western meals, tell me where it breaks — building a commercial-clean global/Indian benchmark is next.

---

## Option C: LinkedIn Launch Post *(attach `FoodMini-2B-v2-Launch.mp4`)*

Most on-device food AI demos look great on 3 cherry-picked photos and fall apart on real inputs — hallucinating calories, guessing "100g" for everything, or logging an empty table or restaurant menu as a 400 kcal meal.

My own v0.1 prototype on Qwen3.5-2B had every one of those problems: 10.8% strict schema validity, 188.1 kcal database calorie MAE, severe mode collapse onto "109g" (108 times in a row), and a 35.6% F1 parity gap between PyTorch and GGUF.

Instead of jumping to a larger cloud model, I rebuilt the entire post-training, grounding, calibration, and quantization pipeline under a ~$10 Colab compute budget (~65–70 Compute Units). Today I'm open-sourcing **FoodMini-2B v2** (Apache-2.0 weights, code, and technical report).

**The core architectural shift: stop asking a 2B VLM to memorize nutrition tables.**
The 2B model only outputs a compact, coarse-to-fine JSON contract: food/non-food gating, visible component names, log-spaced mass buckets, and integer gram refinements. A deterministic application layer handles everything else — linking each component to 13,545 public-domain USDA FoodData Central records (with exact `fdc_id` provenance) and attaching finite-sample shifted-log split conformal 90% mass intervals.

**Results on 768 completely untouched evaluation images (468 official Nutrition5k test dishes + 300 real-world Wikimedia hard non-food negatives):**
• **61.9 kcal** end-to-end DB calorie MAE on BF16 / **63.0 kcal** on 1.5 GB Q5_K_M / **64.2 kcal** on 1.3 GB Q4_K_M — a 3x reduction from v0.1 and below Google's original Nutrition5k CVPR 2021 single-RGB baseline (~70.6 kcal), without the VLM directly regressing a single calorie
• **16.5g** visible component mass MAE (44% lower error than per-food constant median baselines) with mode collapse eliminated (126 unique gram outputs, 65% exact / 97% within-1 bucket accuracy)
• **98.4%–99.0% balanced accuracy** and **1.67%–2.33% false-food rate** across 300 hard negatives (0% false positives on menus, receipts, laptops, and kitchen counters)
• **99.5% USDA link coverage** (up from 27.0% after fixing 4 subtle entity-linking bugs — including `"raw"` substring-matching inside `"strawberries, canned"`)
• **89.7%–90.4% empirical 90% conformal coverage** transferred from a disjoint 200-dish calibration split
• **0 crashes across 768 consecutive images** on `llama-server` (`0.35s` mean / `0.68s` p95 on A100; `0.61s` / `1.32s` on L4) with **99.6% binary parity** between BF16 and domain-`imatrix` Q4_K_M

**What didn't work (and is documented honestly in the paper):**
Passing a single scalar RealSense/LiDAR dish-volume cue in the text prompt yielded virtually zero lift over overhead RGB (34.65g vs 34.67g plate MAE). A plate-level scalar cannot tell the model which component has height versus flat leafy greens — real 3D gains require per-component depth-map fusion.

Every weight, SHA-256 manifest, and Colab reproduction notebook is open under Apache-2.0 using 100% commercial-clean datasets (Qwen3.5-2B Apache-2.0, Nutrition5k CC BY 4.0, USDA FDC Public Domain, Wikimedia Commons CC/PD). Clearly not a medical device, and current food benchmarks are Nutrition5k cafeteria dishes — expanding to commercial-clean Indian and global mixed-dish benchmarks is next.

• Technical Report (alphaXiv, DOI `10.83249/pydw-1j71`): https://www.alphaxiv.org/abs/2612.foodmini
• Open GGUF Weights (Q4_K_M, Q5_K_M, Q8_0, BF16, mmproj, imatrix): https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF
• Code & Reproducible Pipeline: https://github.com/AKMessi/foodmini-2b

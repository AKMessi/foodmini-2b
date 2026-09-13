# Datasets, Benchmarks, and SOTA for Food/Meal Image Analysis with VLMs

**Purpose.** Technical brief for FoodMini-2B: a ~2B on-device VLM that must (1) classify food vs
non-food, (2) decompose a plate into visible components, (3) estimate component and total mass in
grams, and (4) emit nutrition via deterministic database lookup.

**Verification legend.**
- **[V]** — fetched from the primary source during this research session (HTTP 200), or stated by the
  dataset/benchmark authors on their own page/paper.
- **[2°]** — number comes from a primary paper describing *another* study, or from a peer-reviewed
  review; not independently reproduced.
- **[?]** / **[U]** — could not verify from a primary source. Treat as unconfirmed; do not build on it.

**Sourcing honesty.** Everything below is either marked **[V]** or explicitly flagged. Numbers were not
invented. Where the literature is inconsistent or a cited work could not be retrieved, that is said.

---

## 0. Executive findings

1. **No public dataset combines plated mixed-dish component *masks* with component *mass*.** Nutrition5k
   has weighed per-ingredient mass but no masks; FoodSeg103 / FoodInsSeg have ingredient masks but no
   mass. That intersection is exactly where teacher-generated label risk concentrates.
2. **Mass, not recognition, is the bottleneck.** On Nutrition5k, image-only mass MAE is 38.1 g / 29.5 %;
   adding a metric volume cue drops it to 29.4 g / 13.7 % [V]. Current SOTA for per-component mass is
   ≈16–17 g (≈21–24 % PMAE) using a small head trained under mass supervision, beating 2026 flagship
   MLLMs by ~32 % [V].
3. **Single-image, scale-free general MLLMs are not accurate enough for nutrition.** They land at
   ≈25–45 % calorie MAPE / ≈55–110 kcal MAE; on the same images, dietitians beat them on portion
   (43.6 g vs 54.6 g) but themselves carry ~41 % error with large inter-rater spread [V].
4. **Licence hygiene is the biggest legal risk, not modelling.** Food-101 has no stated licence;
   Food-101N and UECFoodPixComplete are explicitly non-commercial; FoodSeg103's Apache-2.0 covers code
   only while its images are Recipe1M-derived; MM-Food-100K/CalorieBench-80K are non-commercial;
   MetaFood3D is CC BY-NC. Nutrition5k (CC BY 4.0, Google-captured) is the rare commercial-clean option.
5. **The "SFS / Semantic Food Segmentation (arXiv 2312.10230)" and "Food-475" pointers in the request are
   bad citations** — 2312.10230 is a meta-RL paper, and HF `Food-475` is an empty dataset [V].

---

## 1. Datasets — licence, size, annotation richness, known issues

### 1.1 Quick matrix

| Dataset | Licence (images / annotations / code) | Size | Category | Box | Mask | Mass | Nutrition | Ingredients | Recipe | Depth/3D |
|---|---|---|---|---|---|---|---|---|---|---|
| Nutrition5k | **CC BY 4.0 (all data)** [V]; code licence absent [U] | 5,006 plates / 5,066 dishes | ✗ | ✗ | ✗ | **✓ per-ingredient weighed** | **✓ USDA-derived** | ✓ list | ✗ | ✓ RGB-D (3.5k) |
| Food-101 | **none stated** [V]; images third-party | 101 cls / 101,000 | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Food-101N | **non-commercial research only** [V] | 101 cls / ~310,009 | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Food2K | **gated agreement; Meituan images** [V] | 2,000 cls / 1,036,564 | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| ISIA Food-500 | data licence [U] (paper CC BY 4.0 only) | 500 cls / 399,726 | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| VIREO Food-172 | [U] | 172 cls / 110,241 | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| UECFood-256 | **non-commercial only** [V] | 256 cls | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| UECFoodPixComplete | **non-commercial only** [V] | 102 dish cls / 10,000 imgs | ✓ | ✗ | ✓ dish-level | ✗ | ✗ | ✗ | ✗ | ✗ |
| FoodSeg103 | **Apache-2.0 = code only**; images Recipe1M-derived → rights unresolved [V] | 103 ingr cls / 7,118 imgs / 42,097 masks | ✓ | ✗ | ✓ ingredient | ✗ | ✗ | ✓ | ✗ | ✗ |
| FoodInsSeg | **CC BY-NC-SA 4.0** [V] | 103 cls / 7,118 imgs / 119,048 instance masks | ✓ | ✗ | ✓ instance | ✗ | ✗ | ✓ | ✗ | ✗ |
| MetaFood3D | **CC BY-NC 4.0, gated** [V] | 743 objects (paper) / 637 (site) | ✓ | ✗ | ✓ | **✓ measured** | **✓ FNDDS** | ✓ | ✗ | ✓ mesh/RGB-D |
| Recipe1M / Recipe1M+ | images third-party blogs [V]; text/annotations separate | >1M recipes | ✓ | ✗ | ✗ | ✗ | ✗ (some) | ✓ | ✓ | ✗ |
| MM-Food-100K | **OpenRAIL-M, non-commercial** [V] | 100,000 imgs (of 1M) | ✓ | ✗ | ✗ | ~ (AI-estimated) | ~ (AI-estimated) | ✓ | ✗ | ✗ |
| CalorieBench-80K | HF tag `openrail`; inherits MM-Food provenance [U] | ~80,000 imgs (75K/5K) | ✓ | ✗ | ✗ | ~ | ~ (AI-generated CoT) | ✓ | ✗ | ✗ |
| JFB | **CC BY 4.0** [V] | 1,000 real-world photos | ✓ | ✗ | ✗ | ✗ | ✓ (macros) | ✓ | ✗ | ✗ |
| ACETADA | not yet released [U] | 806 before-meal imgs | ✓ | ✗ | ✗ | **✓ weighed ±0.1 g** | **✓ dietitian-verified** | ✓ | ✗ | ✗ (fiducial) |
| Khana | **CC BY-NC-ND 4.0** [V] | ~130K imgs / 80 Indian dishes | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |

### 1.2 Per-dataset notes

**Nutrition5k** — [V] <https://raw.githubusercontent.com/google-research-datasets/Nutrition5k/refs/heads/main/README.md>;
paper <https://arxiv.org/html/2103.03375v2>
- Licence: README — "We release all Nutrition5k data under the Creative Commons V4.0 license… even
  commercially." Images were captured by Google in Google cafeterias → Google can license them. **Code:
  no LICENSE file in the repo [U].**
- Size: 5,006 plates (README) vs 5,066 unique dishes (paper Table 1) — a real discrepancy. ~20k short
  videos; >250 ingredients; avg 5.7 ingredients/dish (1–35); mean dish 255 kcal / 215 g. Tarball 181.4 GB.
- Annotations: per-dish totals **and** per-ingredient `name/grams/calories/fat/carb/protein`.
  Component mass = **weighed incrementally on a ±1 g scale**. Component nutrition = per-gram USDA value
  × incremental weight. No masks, no bbox, no non-food labels, no recipe text, no volume GT.
- Nutrition DB: **USDA Food and Nutrient Database** (README + paper) — not a commercial DB.
- Splits: official Nutri-Train / Nutri-Test ~90/10; all incremental scans of a plate stay in one split.
  Split lists live at `dish_ids/splits/` **inside the tarball**, not in the GitHub repo [V via repo tree
  API]. Exact train/test counts **[U]** — pull the split files and count before trusting any reproduction.
- Capture: 4 Raspberry Pi side cams, alternating 30°/60°, 90° apart, each sweeping 90° → full 360°,
  1920×1080; overhead Intel RealSense D435 RGB-D (depth units 1e-4, clipped at 0.4 m) for only ~3.5k of
  ~5k dishes.
- Known issues: single California cafeteria → "mostly western style dishes" (paper §3.6; README "Dataset
  Bias Disclaimer"). Robotic capture gives fixed viewing distances and reusable background structures —
  the paper itself warns models may exploit these. No ingredient masks.
- Baselines (Nutri-Test MAE, paper Tables 3–4): 2D direct calorie **70.6 / 26.1 %**, mass **40.4 g /
  18.8 %**; depth as 4th channel calorie 47.6 / 18.8 %; image + depth-volume mass **29.4 g / 13.7 %**;
  end-to-end calorie **41.3 / 16.5 %**; image-only mass **38.1 g / 29.5 %**.

**Food-101** — [V] <https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/>; HF card
<https://huggingface.co/datasets/ethz/food101>
- **No licence stated on the official page**; HF lists licence **"unknown."** Images are third-party
  (Foodspotting) → do not assume commercial use.
- 101 classes, 101,000 images (750 train / 250 test per class), max side 512 px. Class label only.
- Known issue, stated by the authors: "the training images were not cleaned, and thus still contain some
  amount of noise… intense colors and sometimes wrong labels."

**Food-101N** — [V] <https://kuanghuei.github.io/Food-101N/>
- Explicit terms: "intended for **non-commercial research purposes only**… without extending any license
  or other intellectual property rights… we may not own the underlying rights in the images."
- ~310,009 images, 101 classes, estimated noise ~20 %; verification labels on 52,868 train + 4,741 val.
- ResNet-50 top-1: Food-101N 81.44 % vs Food-101 81.67 %.

**Food2K** — [V] <https://arxiv.org/html/2103.16107v3>; <http://123.57.42.89/FoodProject.html>
- Download is **application-gated** (signed "Agreement and Disclaimer" emailed to the authors); images
  sourced from Meituan, and the paper states images are "not allowed [to be] crawled without
  authorization." Assume restrictive. Exact terms **[U]**.
- 2,000 categories, 1,036,564 images; 1,710 eastern / 290 western categories; 12 super-classes;
  [153, 1999] images/class. Single dish class only.
- Its Table I is the most convenient citable cross-dataset size table: UEC Food100 100/14,361; UEC
  Food256 256/25,088; ETH Food-101 101/101,000; Vireo Food-172 172/110,241 (Chinese); ChineseFoodNet
  208/192,000; FoodX-251 251/158,846; ISIA Food-500 500/399,726; Food2K 2,000/1,036,564.

**ISIA Food-500** — [V abstract] <https://arxiv.org/abs/2008.05655>
- 500 categories drawn from a Wikipedia list, **399,726 images**. The arXiv paper is CC BY 4.0, but that
  covers the *paper*, not the data; the dataset's own download terms are **[U]** — do not assume.

**VIREO Food-172** — **[U]**. No primary source page retrieved. Secondary/citable facts only: 172 Chinese
food categories, 110,241 images, and ingredient supervision (Food2K Table I [V]; Food-R1 uses it for
ingredient recognition, reporting IoU/F1 [V]). **Licence unverified — do not rely on it.**

**UECFood-256** — [V] <http://foodcam.mobi/dataset256.html>
- "this dataset **can be used only for non-commercial research purpose**."
- 256 categories, bounding box per photo, Japanese-centric. No mass/nutrition.

**UECFoodPixComplete** — [V via subagent, official site <https://mm.cs.uec.ac.jp/uecfoodpix/>]
- 10,000 images (9,000 train / 1,000 test), 103 labels = background + 102 dish categories, 16,060 masks.
- Masks are **dish-level, not ingredient-level**. Non-commercial research only.
- Official DeepLabv3+ aAcc 0.668 / mIoU 0.555; FoodSAM 66.14 mIoU; Swin-TUNA 74.94 mIoU.
  vs UECFoodPix: manual vs GrabCut masks, 16,060 vs 14,011 masks, mIoU 55.5 vs 41.6.

**FoodSeg103 / FoodSeg154** — [V] <https://raw.githubusercontent.com/ada-yl325/FoodSeg103/main/README.md>;
<https://xiongweiwu.github.io/foodseg103.html>; <https://arxiv.org/html/2105.05409>
- **Licence CRITICAL:** the GitHub repo is Apache-2.0, which is the **code**. Images are web-mined
  (widely reported as Recipe1M-derived), so image rights are third-party and **not granted by the repo**.
  Annotations have no separate explicit licence; download is a password-gated SMU LARC zip. Treat
  images **and** annotations as **UNVERIFIED / restrictive**.
- Size: README (2021) 7,118 images / 103 ingredient classes (+background) / 42,097 masks / avg 6
  ingredients per image; split 4,983 train (29,530 masks) / 2,135 test (12,567 masks). Official homepage
  now describes FoodSeg154 = FoodSeg103 + 2,372 Asian images (112 classes, 55 % overlap) = 9,490 images /
  59,773 masks; the Asian subset is reportedly not public. OVFoodSeg later built FoodSeg195.
- No mass, volume, nutrition, depth or recipe.
- SOTA mIoU: SeTR 45.1 (2021 baseline); FoodSAM 46.42 / mAcc 58.27 / aAcc 84.10
  (<https://arxiv.org/html/2308.05938v1>); FDSNet(Swin) 47.34; Swin-TUNA 50.56 / 63.16 / 85.32 (2025,
  Swin-L IN22k, 640×640 — different backbone, not strictly comparable,
  <https://arxiv.org/html/2507.17347>); OVFoodSeg (CVPR 2024, open-vocabulary) = **+4.9 mIoU over SAN on
  novel classes** (<https://arxiv.org/abs/2404.01409>).
- Issues: long-tailed classes, texture confusion (pineapple vs potato), heavy occlusion, huge resolution
  variance, photos of plated dishes rather than single ingredients.

**FoodInsSeg** — [V] <https://raw.githubusercontent.com/jamesjg/FoodInsSeg/main/README.md>
- Same 7,118 images and same split as FoodSeg103 but **119,048 ingredient-instance masks** in COCO
  format (82,716 train / 36,332 test; ~17 masks/image). **CC BY-NC-SA 4.0 (non-commercial).**

**MetaFood3D** — [V] <https://arxiv.org/abs/2409.01966>; <https://lorenz.ecn.purdue.edu/~food3d/>
- **CC BY-NC 4.0, non-commercial only, gated request form.**
- Size conflict: paper v2 = 743 objects / 131 categories / 220 unique items / 743 FNDDS codes; official
  site = 637 objects / 108 categories. **Flag before relying on either.**
- Annotations: textured mesh, RGB-D video (720° turntable + flipped capture), depth, segmentation masks
  (GroundingDINO + SAM + Cutie), Blender renders + camera params, point clouds, FNDDS food code,
  **measured weight (g)**, energy/protein/carb/fat. Nutrition = `w/100 × per-100 g FNDDS density`. Mass
  from mesh is derivable (measured weight + mesh volume → density); synthetic plate scenes ship per-item
  and total weight/nutrition (paper Fig. 5 example: 1,433 g / 1,944 kcal).
- Caveat: **single objects, not plated mixed dishes** (synthetic scenes added later). Categories derive
  from US dietary databases (WWEIA/VFN + NHANES) → US-diet-centric.
- Challenge SOTA: CVPR 2024 MetaFood reconstruction — winner VolETA volume MAPE 0.10973, Chamfer
  0.00726; VolETA++ MAPE 4.26 %, CD 0.0028; VolE point-cloud MAPE 3.08 %. CVPR 2025 MetaFood Challenge 1
  (monocular multi-food): 10 scenes / 24 objects, best MDMS MAPE 0.21, L1 Chamfer 5.70; GPT-5.2 baseline
  MAPE 0.34 (<https://arxiv.org/abs/2602.13041>).

**Recipe1M / Recipe1M+** — [V abstract of Nutrition5k related work; dataset itself **[U]**]
- >1M structured cooking recipes with images, ingredients, instructions. **Images are scraped from third-
  party food blogs; text/annotations are a separate concern.** Nutrition is not systematically provided
  (Recipe1M+ is used for ingredient supervision but nutrition labels are less reliable — so stated by
  Food-R1 [V]). It is the image source that contaminates FoodSeg103.

**MM-Food-100K** — [V] <https://huggingface.co/datasets/Humanbased-AI/MM-Food-100K/raw/main/README.md>
(arXiv 2508.10429)
- Licence: **OpenRAIL-M**, and the card states "available for **non-commercial use**. For any commercial
  use, a separate license must be obtained."
- 100,000 images released (subset of a 1M-image internal pool). Fields: `image_url, dish_name, food_type,
  ingredients, portion_size` (e.g. `"eggs:100g"`), `nutritional_profile {calories_kcal, protein_g, fat_g,
  carbohydrate_g}`, `cooking_method`, provenance probabilities.
- **Provenance / label trust:** images from the "Booster" campaign (Codatta × Binance, ~50,000 users).
  Annotation = human pre-annotation (region/name/category/brand/portion) → **automated annotation by
  GPT-4o + Qwen-max-latest** (ingredients, cooking method, calories) → human secondary QC. `portion_size`
  and calories are **model-estimated, not weighed**. Treat as noisy teacher labels, never ground truth.
  The card self-reports "calorie estimation for Asian dishes can have an error rate as high as 76 %"
  (their motivation claim, not independently verified).

**CalorieBench-80K** — [V] <https://huggingface.co/datasets/zy12123/CalorieBench-80K>; paper
<https://ar5iv.labs.arxiv.org/html/2606.04986> (Food-R1, arXiv 2606.04986)
- HF tag `openrail` only; provenance inherits MM-Food-100K → **assume non-commercial [U]**.
- ~80,000 samples filtered from MM-Food-100K by GPT-4.1 plausibility checks (ingredient consistency,
  portion plausibility, calorie plausibility; 93 % agreement with humans on a 500-sample audit). Then
  Qwen2.5-VL-72B granularity alignment (90 % agreement on 200 samples), Qwen2.5-VL-72B dietary-advice
  annotation, and GPT-4o Chain-of-Thought calorie rationales. Split 75K train / 5K test.
- **Label trust is the weakest here**: filtered, re-aligned and supplemented by three different teacher
  models. It is a benchmark of teacher-annotated calorie labels.
- Calorie MAE (kcal) on CalorieBench-80K test [V, Table 1]: Food-R1 **42.56** (RMSE 112.89, R² 0.81) <
  FoodLMM-s1 57.99 < GPT-4o-mini 88.40 < Qwen2.5-VL-72B 120.95 < FoodLMM 170.35 < Qwen3-VL-8B 195.18 <
  LLaVA-7B 200.79 < InternVL3-8B 218.70 < Gemini-2.5-flash 301.87. Most zero-shot models have **negative
  R²** (worse than predicting the mean).

**January Food Benchmark (JFB)** — [V] <https://arxiv.org/html/2508.09966>
- **CC BY 4.0** (stated). 1,000 real-world mobile photos sourced from a health app, human-validated meal
  name + ingredient list + macronutrients. Cuisine: 31.7 % American, 29.8 % "Other."
- Metrics: meal-name embedding cosine similarity, ingredient F1 (Hungarian matching, cosine > 0.75
  threshold), macronutrient **WMAPE**, latency/cost, and a weighted composite **Overall Score**.
- SOTA: `january/food-vision-v1` Overall **86.2**, ingredient F1 0.883, macro WMAPE 14.2 %; GPT-4o (Best)
  74.1 / 0.737 / 23.5 %; Gemini 2.5 Pro (Best) 60.7. **No mass/portion metric.**

**ACETADA** — [V] <https://ar5iv.labs.arxiv.org/html/2507.07048>
- 806 before-meal images from a 152-person controlled-feeding crossover trial (Perth, Australia);
  **dietitian-verified consumed weights to ±0.1 g**, AUSNUT 2011–2013 nutrition, fiducial scale marker,
  second-level timestamps, GPS. Public release "planned" → **not yet available [U]**.
- Best-designed source for real-world portion error, but not usable for training today.

**Khana** — [V via subagent] <https://arxiv.org/html/2509.06006>
- ~130K images, 80 Indian dish labels, 500×500. Licence **CC BY-NC-ND 4.0** (non-commercial, **no
  derivatives**). Baselines top-1: ConvNeXT-S 86.72, ViT-B-16 85.34, ResNet-152 81.00,
  EfficientNet-V2-S 80.47. No mass/nutrition.

**2025–26 additions worth knowing**
- **BenchSeg** (arXiv 2601.07581) — 55 dish scenes, 25,284 annotated multi-view video frames (Nutrition5k
  + Vegetables&Fruits + MetaFood3D + FoodKit). Paper licence CC BY-NC-ND 4.0.
- **Implicit-Scale 3D Reconstruction benchmark** (arXiv 2602.13041) — 10 multi-food plate scenes / 24
  objects from MetaFood3D; plates and utensils as *implicit* scale references.
- **DIWALI** (EMNLP 2025, arXiv 2509.17399) — ~8k cultural concepts from 36 Indian sub-regions across 17
  facets including food; shows LLMs adapt food concepts mostly from UP/MP/Maharashtra/Punjab
  (<https://nlip-lab.github.io/nlip/publications/diwali/>). Text, not images, but the clearest
  sub-regional Indian coverage/bias evidence found.
- **Food Portion Benchmark (FPB)** (IEEE Access 2025, doi 10.1109/ACCESS.2025.3603287) — 14,083 photos,
  138 classes, Central Asian/Kazakh cuisine, lab-measured component weights, top-down + 4 side views.
  Primary PDF not retrievable; stats **[2°]** via <https://arxiv.org/html/2607.16514v1>.
- **SimpleFood45** (arXiv 2404.12257) — 45 food items with volume, weight and energy annotations.
- **Food-R1** (arXiv 2606.04986) — unified multi-task food VLM, Qwen3-VL-8B + CoT-SFT + GRPO; see §3.

**Bad citations to discard**
- **"SFS / Semantic Food Segmentation (arXiv 2312.10230)"** — 2312.10230 is *"Constrained
  Meta-Reinforcement Learning for Adaptable Safety Guarantee with Differentiable Convex Programming"*
  [V]. No such food dataset verified. Closest real items: SEG-FOOD (IEEE DataPort DOI
  10.21227/k4rv-ht08; food-vs-background only; underlying Food101/PFID images third-party → licence
  unclear) and Hussain & Ortis, SPIE 2023 (paywalled [U]).
- **"Food-475"** — the only matching artefact is an **empty** HF dataset
  (`AsianSniper1220/Food-475`, no card, no licence, 2.42 kB) [V]. No credible primary source.

---

## 2. Benchmarks, metrics, and current SOTA

| Task | Benchmark | Metric(s) | Current best reported |
|---|---|---|---|
| Food recognition | Food-101 | top-1 | **Food-R1 95.21 %** [V] (PRENet 91.13, FoodLMM 93.93, RoDE 94.02) |
| Food recognition | Food2K | top-1 | PRENet-family baselines; dataset is the canonical large-scale transfer benchmark [V] |
| Ingredient recognition | VIREO Food-172 | IoU / F1 | **Food-R1 IoU 78.50 / F1 84.61**; RoDE 65.95 / 73.54; FoodLMM 56.94 / 68.97 [V] |
| Food segmentation | FoodSeg103 | mIoU / mAcc / aAcc | Swin-TUNA 50.56 mIoU (2025); FoodSAM 46.42; open-vocab OVFoodSeg = +4.9 over SAN [V] |
| Dish segmentation | UECFoodPixComplete | mIoU / aAcc | Swin-TUNA 74.94 mIoU; FoodSAM 66.14; official DeepLabv3+ 55.5 [V] |
| Nutrition regression | Nutrition5k | MAE (kcal / g) and % of mean | Food-R1 calorie **27.6 / 14.4 %**; mass **44.3 g / 18.0 %**; DPF-Nutrition mass 21.2 g / 10.6 % [V] |
| Calorie estimation | CalorieBench-80K | MAE / RMSE / R² | **Food-R1 42.56 kcal** / 112.89 / 0.81 [V] |
| Multimodal meal eval | JFB | meal-name similarity, ingredient F1, macro WMAPE, Overall Score | **january/food-vision-v1 86.2 / 0.883 / 14.2 %**; GPT-4o (Best) 74.1 / 0.737 / 23.5 % [V] |
| 3D food reconstruction | MetaFood challenge | volume MAPE, Chamfer distance | VolETA++ MAPE 4.26 %, CD 0.0028; VolE 3.08 % [V] |
| Portion / mass | Nutrition5k, FPB, NV-Real | per-food MAE (g), PMAE | **≈16–17 g / ≈21–24 %** with a trained geometry head (2026) [V] |

**Caution on "SOTA".** Reported numbers are protocol-dependent. Segmentation numbers come from different
backbones and resolutions; mass numbers differ between per-dish and per-component protocols. Compare only
within a paper's own table.

---

## 3. Portion-size and mass estimation — methods and reported accuracy

### 3.1 Anchor: what a metric cue is worth
- Nutrition5k [V]: image-only mass **38.1 g / 29.5 %** → image + depth-derived volume **29.4 g / 13.7 %**.
  Adding depth as a 4th channel: calorie 70.6 → 47.6 kcal. **A metric scale cue roughly halves mass error.**
- The paper's own human study (10 deliberately simple plates, 4 nutritionists, 16 amateurs; reference
  points given): nutritionists **~41 %** average error, non-nutritionists **~53 %** [V]. The paper itself
  calls this "not an exhaustive study," and the Fig. 7 caption (calories) and body text (mass) disagree.

### 3.2 Legacy geometric / depth / reference-object methods
Numbers below are **[2°]** via Doulah et al., *A Systematic Review of Technology-Driven Methodologies for
Estimation of Energy Intake*, IEEE Access 2019 (<https://pmc.ncbi.nlm.nih.gov/articles/PMC7266287/>, Table 3),
unless marked [V].
- Rahman 2012 — stereo + feature matching → 3D model: **volume error 7.7 %** (6 foods).
- Sun 2015 — food-specific shape models + utensil detection + FNDDS: **volume error 30 %**.
- Fang 2015 — geometric scene context: **energy error 6 %** (19 foods); checkerboard scale.
- Liao 2016 — depth camera + per-food specific-gravity function: **mass error 7.5 %** (3 foods).
- Hippocrate 2016 — cutlery as in-frame scale reference: **mass error 6.78 %** (15 foods).
- Hassannejad 2017 — point-cloud 3D model: **volume accuracy 92 %**.
- Pouladzadeh 2014 — SVM portioning: energy accuracy 86 %; recognition 92.21 % single food but
  **35–65 % on mixed plates**.
- Meyers et al., **Im2Calories** (ICCV 2015) [V <https://openaccess.thecvf.com/content_iccv_2015/papers/Meyers_Im2Calories_Towards_an_ICCV_2015_paper.pdf>]:
  MenuMatch (646 imgs, 41 items, 3 restaurants, expert-nutritionist GT) calorie MAE kcal — prior-mean
  baseline **239.9**, MealSnap crowdsourced humans **330.9**, prior MenuMatch system **232.0**, theirs
  **163.43 / 152.95**. Generic-food path: single-image depth relative error 0.18 m; volume validated
  **only on rubber replicas**; **up to 35 % discrepancy** between USDA NNDB and expert replica labels;
  end-to-end test outside restaurants **not performed**.
- Ando et al., **DepthCalorieCam** (ACM MADiMa 2019) [V slides]: iPhone RGB-D volume → volume-to-calorie
  regression; **only 3 food categories**; exact MAE only in charts [U].
- ECUSTFD (Liang et al., arXiv 1705.07632) [V abstract]: 2,978 images, 160 unique foods, **volume + mass**
  records, **coin calibration reference**; Faster R-CNN detector. No MAE in abstract.
- Myers et al. 2015 (segmentation + depth → voxel volume): primary PDF not retrievable [U]; Nutrition5k's
  related work notes its evaluation "is limited to plastic food replicas used for training nutritionists."

### 3.3 Density and its uncertainty
- Density is usually the **uncontrolled** term. Direct evidence is thin:
  - Sensors 2026 Phase 2 (doi 10.3390/s26010076) [V abstract]: YOLO mAP 0.873; RGB + depth volume +
    **per-food density conversion tables calibrated experimentally**; validation **rice 5.07 % error,
    chicken 3.75 % error** (small closed food set).
  - Meyers 2015: up to **35 %** disagreement between USDA-derived and expert calorie content for the same
    nominal food [V] — an energy-density lookup error of the same order as volume error.
  - Ando et al.: "limited in their food density data," successful experiments for **only 3 items** [2°].
  - Open-KNEAD (2026) shows FNDDS density bias dominating on non-US cuisine: even with oracle labels and
    portions, MAE on the Australian set was ≈201 vs 152 kcal [V].
- **Gap:** no paper found that cleanly decomposes variance into mass error vs density error vs recognition
  error. This is an open problem.
- Useful released artefact: `arunapb/food-density-nutrition` on HF — **CC BY 4.0**, 103 FoodSeg103 classes,
  density + nutrition (small, <1K rows) [V].

### 3.4 2024–2026 SOTA: learned geometry heads beat MLLMs
- **Geometry-Enhanced Portion Estimation for Multimodal LLMs** (arXiv 2607.16514, 2026) [V
  <https://arxiv.org/html/2607.16514v1>]. Frozen MLLM supplies per-food name/box/density-range; a small
  trainable head on frozen DINOv2 ViT-S/14 predicts structured softmax-ownership volume × density.
  **No depth, no scale reference, no MLLM fine-tune.**
  - Per-food MAE / PMAE: Nutrition5k **28.1 g / 36.1 % → 16.7 g / 21.4 %** (−41 %); FPB 66.9 / 31.8 % →
    **43.6 g / 19.3 %**; NV-Real 41.0 / 33.1 % → **27.4 g / 21.0 %**.
  - Dish-total vs the original papers (image-only, no depth): N5k 40.4 g / 18.8 % → 36.6 g / 18.4 %;
    NV-Real 115.9 g / 27.2 % → 68.6 g / 16.1 %; FPB per-food 90.95 g / 40.3 % → 43.6 g / 19.3 %.
  - Flagship MLLMs used as direct per-food weighers (100 multi-food N5k dishes): Gemini-3.5-Flash
    **24.1 g (34.7 %)**; Gemini-3.1-Pro 25.8 g; GPT-5.5 26.7 g; Claude-Fable-5 35.7 g (51.3 %);
    Claude-Opus-4.8 36.2 g (52.9 %); the trained head 16.5 g (23.7 %). **The small trained head beats every
    2026 flagship by ~32 % on per-component mass.**
  - Stated limits: single-view footprint→pile-height is fundamentally ambiguous (heavy tail
    under-predicted); invisible oil/sugar/salt/sauces missed; weights are dataset-specific; nutrients not
    evaluated.
- **DPF-Nutrition** (arXiv 2310.11702) [V]: monocular RGB → predicted depth → RGB-D fusion. Nutrition5k
  **calorie MAE 37.9 kcal / 14.7 %; mass 21.2 g / 10.6 %** (per-dish protocol — not directly comparable to
  the per-food numbers above).
- **Open-KNEAD** (arXiv 2607.12911, 2026) [V <https://arxiv.org/html/2607.12911v1>]: training-free, locally
  hosted open MLLM + FNDDS (~5,400 entries) retrieval grounding + agentic disambiguation + invisible-
  ingredient recipe prior. Portion MAE (g), direct → grounded agent: Nutrition5k **80.2 → 66.7**;
  OmniFood8K (CN) **62.4 → 43.5**; ACETADA (AU) **254.1 → 167.3**. Energy MAE: N5k 109.7 kcal / 43.3 %.
  - **Negative results highly relevant to a 2B on-device model** (Table 13): monocular metric depth scale
    is unreliable at plate scale (~1.2 m estimated vs ~0.35 m true); **projected-area→mass correlation
    −0.02**; extra camera views **worsen** portion error (+13.6 g N5k, +27.2 g OmniFood); promptable
    segmentation does not give mass; SigLIP-2 crop↔FNDDS matching at chance (MRR 0.31 vs 0.29 random).
- **VoIETA++** (CVPRW 2026) [V]: fully automatic depth-free radiance-field reconstruction + checkerboard-
  driven metric scale; MTF dataset APE **4.26 ± 2.90 %** (abs 12.84 cm³); best baseline VolE 3.08 %.
  Ablation: manual scale factor **+63.5 %** absolute error, manual mask +58 %, both +66 %. Still requires a
  **checkerboard in scene**; heavily occluded lower surfaces bias volume.

### 3.5 Reference-object-free vs reference-conditioned
- **Reference-conditioned** (coin, checkerboard, cutlery, plate prior): ECUSTFD (coin); Fang (checkerboard);
  MetaFood challenges and VoIETA++ (**checkerboard required for metric scale**); Hippocrate (cutlery,
  mass 6.78 %); Lo et al. GPT-4V reference-object prompt 52.9 g vs standard-serving prior 57.2 g on
  Kenyan/Ghanaian meals.
- **Reference-free**: Nutrition5k image-only 38.1 g / 29.5 %; learned geometry head 16.7 g / 21.4 %; the
  un-geometry Open-KNEAD agent 66.7 g (no scale calibration).
- **Practical implication:** if the on-device pipeline cannot require a fiducial, the strongest known
  design is a **small head trained under mass supervision** that learns a latent height/ownership
  representation, not a monocular-depth estimator.

---

## 4. Nutrition databases and entity linking

### 4.1 Composition databases

| DB | Licence | Size / coverage | API | Commercial |
|---|---|---|---|---|
| **Open Food Facts** | **ODbL** (database); **DbCL** (contents); images **CC BY-SA 3.0** [V] | Crowdsourced packaged products, global; nightly dumps; barcode-centric | REST JSON API + MongoDB/JSONL/CSV/Parquet exports, HF parquet [V] | Yes, but ODbL **share-alike** obligations + attribution; images CC BY-SA |
| **USDA FoodData Central** | U.S. federal data, generally **public domain / not subject to copyright**; API key free via api.data.gov — **[U, page not fetchable this session]** | Foundation Foods, SR Legacy, FNDDS, Branded Foods | Yes (free key) | Presumed yes — **verify** |
| **IFCT 2017 (India, NIN/ICMR)** | **No open licence stated.** FAO lists it as "Free access" but only as a **static PDF + mobile app**; copyright NIN/ICMR [V <https://www.fao.org/food-composition/tables-and-databases/detail/(country--date)-title-9/en>] | Indian foods (regional) | **No official API** | **Commercially risky — assume no** |
| **FooDB** | **[U]** — historically free for academic use, commercial licensing separate; page not fetchable | Compounds/food constituents (not per-100 g dish nutrition) | Web | **Verify** |
| **Canadian Nutrient File (CNF)** | Likely **Open Government Licence – Canada**; **[U]** | Canadian foods | Listed as an API resource on open.canada.ca [U] | Likely yes with attribution — verify |
| McCance & Widdowson / CIQUAL / Fineli / AUSNUT / MEXT | Various; CIQUAL and Fineli are typically open with attribution; **[U]** | National composition tables | Varies | Verify per-country |

**Key entity-linking problem:** USDA FDC / FNDDS are US-centric; Indian, South-Asian and other regional
dishes frequently have no exact entry. Open-KNEAD quantified this: FNDDS density bias dominates error on
non-US cuisine, and even oracle labels + portions gave ≈201 vs 152 kcal MAE on Australian meals [V].

### 4.2 Name normalization / entity linking
- Approaches seen in the literature: string/fuzzy matching, embedding retrieval, LLM mapping, ontology
  mapping (FoodOn, LanguaL, SNOMED-CT, AGROVOC), and hybrid pipelines. The ACETADA paper uses a simple
  normalization (lowercase + punctuation strip) before a zero-shot BART cuisine classifier [V].
- Food-R1 uses **FNDDS-style retrieval grounding** rather than free-text matching [V].
- **Reported match coverage numbers are the weakest part of the literature** — no clean, citable
  "X % of free-text items mapped" figure was verified this session.
- Relevant lead (not fetched, **[U]**): "Evaluation of Large Language Models for Mapping Dietary Data to
  Food Databases," J Acad Nutr Diet 2026 (<https://www.sciencedirect.com/science/article/pii/S0022316626003275>).
- **Recommendation for FoodMini-2B:** treat the lookup stage as retrieval over a curated, versioned local
  table with explicit `unmatched` handling. Never fill an absent annotation with an inferred value
  (matches repo rule), and log match provenance per output field.

---

## 5. How well do VLMs do vs dietitians? Documented limits

### 5.1 Head-to-head on the same images
**Lo et al. (arXiv 2312.08592; IEEE JBHI, PMID 38900623)** — real Kenyan/Ghanaian meals, weighed food
records as truth, dietitians **trained on those cuisines**:
- **Portion MAE: GPT-4V 54.6 g vs dietitians 43.6 g — dietitians win.** r vs GT: GPT-4V 0.78, humans 0.77.
- Calorie MAE: 69.2 ± 34.7 kcal item-based (n=32); 151.2 ± 125.3 kcal episode-based (n=10); per-episode
  errors ranged 1.2–628.0 kcal. Items **<30 g could not be estimated well**.
- Food detection 71.9 % → 87.5 % with origin context. [V via subagent]

**Nutrition5k** — model mass error 13.7 % (with volume) vs nutritionists ~41 % / amateurs ~53 % [V].
But note the human study used only 10 simple plates and 4 experts.

**Conclusion:** general single-image MLLMs do **not** beat dietitians on portion; domain-specialised models
can beat *visual* dietitian estimation on the Nutrition5k-style task. Dietitians are a **noisy reference**,
not ground truth — FoodNExTDB (arXiv 2504.06925: 9,263 images, 50,000 labels from 7 experts, ≥3/image)
documents "lack of consensus" and had to invent Expert-Weighted Recall; cooking style and sauces/oils could
not be reliably determined from the image alone.

### 5.2 MLLM benchmark numbers
- **ACETADA** (arXiv 2507.07048) [V]: 8 LMMs, baseline zero-shot calorie MAE ≈166–211 kcal (MAPE 23–34 %)
  and **portion MAPE 26–43 %** (GPT-4o baseline 259.96 g / 33.37 %). GPS + timestamp + food metadata cut
  calorie MAE by up to ~41 kcal and portion MAE by up to ~55 g.
- **DiningBench 2026** (arXiv 2604.10425) [V]: 29 VLMs, 1,650 nutrition samples. Calorie MAPE / MAE kcal:
  Gemini-3-Pro 19.99 % / 55.11; GPT-5 25.14 % / 68.38; Claude-Sonnet-4.5 35.01 % / 91.14; GPT-4.1
  36.88 % / 94.27; **GPT-4o 41.67 % / 105.65**; InternVL-3.5-8B 38.16 % / 93.50. Multi-view helps at 1→2
  views then plateaus; CoT often **degrades** regression for small models.
- **FoodLMM** (arXiv 2312.14991): Nutrition5k calorie 67.3 kcal / 26.6 %, mass 38.8 g / 20.2 % — essentially
  **ties the 2021 specialised CNN** (70.6 / 26.1 %).
- **JFB** [V]: GPT-4o macro WMAPE 23.5 %, ingredient F1 0.737; a specialised model reaches 14.2 % / 0.883.
- **Food-R1** [V]: Nutrition5k calorie 27.6 kcal / 14.4 %, mass **44.3 g / 18.0 %** — better on calories,
  **worse on mass** than FoodLMM. CalorieBench-80K MAE 42.56 vs GPT-4o-mini 88.40.
- **DietAI24** (Commun Med 2025, PMC12589391) [V]: MLLM + FNDDS RAG. ASA24 energy MAE 47.7 kcal;
  Nutrition5k energy MAE 68.2 kcal, weight MAE 45.1 g — a tie with the 2021 CNN, not a win.
- **NutritionVerse** (arXiv 2309.07704) [V]: 84,984 synthetic + 889 real; direct calorie MAE 128.7, mass
  77.2 g; trying to recover occluded food **made error worse** (amodal 451.3 vs semantic 418.1 kcal MAE).
- **Systematic review** (Cofre et al., Br J Nutr 2025;133(9):1241–1253) [V]: 13 studies, 61.5 % preclinical,
  calorie r > 0.7 in only 6, moderate risk of bias in 61.5 %.

### 5.3 Documented failure modes (quantified)
- **Occlusion / hidden ingredients** — amodal reconstruction worsened calorie MAE [V]; FoodNExTDB reports
  sauces/oils "visually indistinguishable."
- **Invisible cooking fat** — recipe prior recovered 50–130 kcal of systematically missing energy on
  Chinese dishes [V].
- **Depth/scale ambiguity** — removing depth moved Nutrition5k calorie 16.5 %→26.1 %, mass 13.7 %→29.5 %
  [V]; monocular depth estimated ~1.2 m vs ~0.35 m true [V].
- **Unknown recipe/preparation** — Im2Calories could not test outside restaurants because grilling vs
  frying changes calories [V].
- **Mixed dishes** — avg Nutrition5k plate has 5.7 ingredients; mixed-food recognition 35–65 % [2°].
- **Small portions** — items <30 g could not be estimated well by GPT-4V [V].
- **Cuisine/plate priors** — GPT-4V reference 52.9 g vs prior 57.2 g; FNDDS US density bias on Australian
  meals [V].
- **Error direction is not fixed** — MenuMatch methods underestimate (−21 to −37 kcal); NutritionVerse
  semantic predicted 371 vs 1,609 kcal; per-episode errors spanned ~0 to +628 kcal [V].
- **Extra views do not reliably help** — Open-KNEAD found additional views *worsened* portion MAE [V];
  DiningBench found a 1→2 view gain that then plateaus [V].

---

## 6. Cuisine bias and fairness

- **No peer-reviewed paper was found that states an explicit per-class "accuracy drops Y % → Z % on Indian
  dishes" number for food recognition.** Flagged as a genuine gap. The strongest primary admissions are:
  - Nutrition5k authors: data came from "a single real world cafeteria… the limited geographic nature of
    the collection inherently skews the food seen to **mostly western style dishes**" [V, §3.6].
  - MetaFood3D categories are built from **US** dietary databases (WWEIA/VFN + NHANES) [V].
  - MM-Food-100K card self-reports **"calorie estimation for Asian dishes can have an error rate as high as
    76 %"** (their motivation claim, not independently verified) [V].
- **FoodieQA** (arXiv 2406.11030) [V] — Chinese food culture, multimodal VQA. Human multi-image ZH 91.69 %,
  single-image ZH 74.41 %, text QA 56.2 %. GPT-4o multi-image ZH 86.35 % / EN 80.64 %; open VLMs:
  Phi-3-vision-4.2B 29.03 %, Qwen-VL-12B 32.26 %, Mantis-8B 46.65 %, Idefics2-8B 50.87 % (multi-image ZH).
  Abstract: open VLMs "fall short by **41 %** on multi-image and **21 %** on single-image"; revealing the
  dish name raises Yi-VL-6B from ~49.6 % → 73.8 % — the model can reason but **cannot recognise**.
- **MixCuBe / "When Tom Eats Kimchi"** (arXiv 2503.16826, ACL C3NLP 2025) [V] — 5 countries, 4 ethnicities;
  MLLMs show "higher accuracy and lower sensitivity to such perturbation for **high-resource cultures**";
  GPT-4o shows up to **58 % accuracy difference** between original and ethnicity-perturbed settings in
  low-resource cultures.
- **WorldCuisines** (NAACL 2025) [V] — VQA across 30 languages/dialects, >1M data points; VLMs do better
  with correct location context but "struggle with adversarial contexts and predicting specific regional
  dishes."
- **World Wide Dishes** (arXiv 2406.09496) [V] — 765 community-contributed dishes across 6 continents
  (majority African), built explicitly to measure representational bias; uses CLIP + text-to-image
  generation to surface stereotypes.
- **DIWALI** (EMNLP 2025, arXiv 2509.17399) [V] — ~8k cultural concepts / 36 Indian sub-regions, 17 facets
  including food; LLMs adapt food concepts mostly from Uttar Pradesh, Madhya Pradesh, Maharashtra and
  Punjab — i.e. **even within India, coverage is sub-regionally biased**.
- **Khana** (arXiv 2509.06006) [V] — 130K images / 80 Indian dishes; explicit motivation is the gap in
  Indian-cuisine coverage. Licence CC BY-NC-ND (research only).
- **Fairness evaluation caveat:** the field lacks a standard per-cuisine fairness benchmark with nutrition
  ground truth. FoodieQA/WorldCuisines/DIWALI measure cultural knowledge and VQA, not mass or calorie
  accuracy by cuisine.

---

## 7. Ranked shortlist for FoodMini-2B (small budget)

| Rank | Resource | Why | Licence call |
|---|---|---|---|
| 1 | **Nutrition5k** | Only public source of per-ingredient **weighed** mass + USDA per-gram nutrition. Ideal for mass-head supervision and mass/nutrition eval. | **CC BY 4.0 — commercial-clean.** Pull `dish_ids/splits` from the tarball. |
| 2 | **FoodSeg103** (+ FoodInsSeg for instances) | Only ingredient-mask benchmarks with a real leaderboard (mIoU); needed for component decomposition. | **Code Apache-2.0 only; images Recipe1M-derived → rights unresolved.** Benchmark/eval yes; shipping commercially: not on current evidence. FoodInsSeg is CC BY-NC-SA. |
| 3 | **JFB** | 1k licence-clean real-world meals with human-validated ingredients + macros; holistic, cheap eval suite (ingredient F1 + macro WMAPE). | **CC BY 4.0.** |
| 4 | **Food-101** | Standard recognition benchmark for sanity-checks and comparison to a huge literature (Food-R1 95.21 %). | **No licence stated; images third-party.** Eval only; do not ship. |
| 5 | **MetaFood3D** | Mass + mesh + FNDDS + masks; the best source for density priors and synthetic plate-scene supervision. | **CC BY-NC 4.0, gated.** Research only. |
| 6 | **UECFoodPixComplete** | Dish-level masks incl. background → useful for food-vs-non-food and plate-region work. | **Non-commercial only.** |
| 7 | **Khana** | 130K Indian-dish images; the most practical public remedy for South-Asian underrepresentation. | **CC BY-NC-ND 4.0** — non-commercial, no derivatives. |
| 8 | **Food2K** | Largest recognition set (1M+ imgs, 2000 cls) if a big pretraining corpus is wanted. | **Application-gated agreement; Meituan images.** Only if the request is approved. |

**Deliberately excluded:** Food-101N (explicitly non-commercial, no image rights), MM-Food-100K /
CalorieBench-80K (non-commercial **and** teacher-generated portion/calorie labels — violates the
"prefer grounded labels" rule for supervision; usable only as an external comparison benchmark),
ACETADA (not yet released), Food-475 / "SFS" (bad citations).

**Pipeline recommendation implied by the evidence:**
1. Supervise **mass** with Nutrition5k per-ingredient grams (grounded). Do **not** supervise mass from
   MM-Food-100K / CalorieBench teacher estimates.
2. Supervise **component decomposition** with FoodSeg103/FoodInsSeg masks (research) — but treat the
   image-rights question as unresolved before any commercial use.
3. Use a **learned geometry/ownership head under mass supervision** rather than a monocular-depth module;
   the 2026 evidence says monocular depth is unreliable at plate scale and extra views can hurt.
4. Keep **nutrition lookup deterministic** and separate from the model; log per-field provenance; emit
   `unmatched` rather than inferring. Prefer **Open Food Facts** (ODbL/DbCL, with attribution and
   share-alike care) plus a locally curated region table; do **not** assume IFCT 2017 is redistributable.
5. Evaluate per **component** MAE and PMAE, not just dish totals, and add a per-cuisine breakdown
   (Indian/South-Asian slice) using Khana-style data.

---

## 8. Open gaps / must-verify before acting

1. **USDA FoodData Central licence and record counts** — not fetchable this session; verify on
   <https://fdc.nal.usda.gov/> (API key via api.data.gov) before shipping.
2. **FooDB licence** and **CNF licence/version/API** — unverified.
3. **IFCT 2017 redistribution/commercial status** — no open licence found; treat as restricted.
4. **Name→database entity-linking coverage** — no reliable published "% mapped" figure verified. Measure it
   locally on a held-out list of Indian/South-Asian dish names.
5. **VIREO Food-172 licence and exact size** — no primary source retrieved.
6. **MetaFood3D object count** — 743 (paper) vs 637 (site); reconcile before citing.
7. **Nutrition5k official split counts** — must be read from `dish_ids/splits` inside the tarball.
8. **No dataset combines plated mixed-dish component masks with weighed component mass.** Any bridging
   labels are teacher-generated and carry the risks the repo rules flag.
9. **No clean per-cuisine food-recognition accuracy-gap benchmark exists** with nutrition GT.
10. **No variance decomposition** separating mass error, density error, and recognition error.

---

*Prepared as a research artefact. Licence findings are best-effort from primary sources and are not legal
advice; confirm each licence with counsel before commercial distribution.*

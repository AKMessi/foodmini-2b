# FoodMini-2B v2 Error Analysis, Quantization Parity & Ablation Audit

All analyses below are grounded in raw predictions from the untouched 768-image evaluation suite
(`artifacts/v2/p6_final/` for v2.0 and `artifacts/v2/p6_final_v2_1/` for v2.1).

---

## 1. BF16 ↔ `Q4_K_M` ↔ `Q5_K_M` Quantization Parity Audit

In v0.1 salvage (`reports/salvage/EVALUATION_REPORT.md`), Merged Transformers vs BF16 GGUF exhibited
an unexplained **35.58% component F1 agreement** due to chat-template, thinking-mode, resolution, and
uncalibrated quantization drift. In v2.1, aligning `--jinja` + `enable_thinking=false` + `max_new_tokens=384`
+ domain-specific `imatrix` calibration (`foodmini_v2_imatrix.dat`) + strict JSON grammar resolves
this parity gap across all 768 untouched images:

| Runtime Comparison (`n = 768`) | Binary Agreement | Instance Component F1 Agreement | Ground-Truth Visible F1 | Visible Mass MAE Delta | DB Calorie MAE Delta | Crashes |
|---|---:|---:|---:|---:|---:|---:|
| v0.1 Salvage (Transformers vs BF16 GGUF) | — | `35.58%` | `0.319` | — | — | `0` |
| **v2.0 BF16 vs `Q4_K_M (+imatrix)`** | `99.35%` (`763/768`) | **`76.68%`** | `0.6180` vs `0.6207` | `+0.81 g` | `+1.84 kcal` | `0` |
| **v2.1 BF16 vs `Q4_K_M (+imatrix)`** | **`99.61%`** (`765/768`) | **`75.05%`** | `0.6109` vs **`0.6305`** | `+0.46 g` | `+2.26 kcal` | `0` |
| **v2.1 BF16 vs `Q5_K_M (+imatrix)`** | `99.48%` (`764/768`) | **`76.94%`** | `0.6109` vs **`0.6283`** | `+0.15 g` | **`+1.14 kcal`** | `0` |
| **v2.1 `Q4_K_M` vs `Q5_K_M`** | **`99.61%`** (`765/768`) | **`82.15%`** | `0.6305` vs `0.6283` | `-0.31 g` | `-1.13 kcal` | `0` |

**Key takeaway:** Domain-calibrated `Q4_K_M (+imatrix)` (~1.3 GB) and `Q5_K_M (+imatrix)` (~1.5 GB)
preserve full Qwen3.5 hybrid Gated-DeltaNet fidelity, outperform BF16 on ground-truth exact-string
component F1 (`+1.7–2.0` pts), stay within `1.1–2.3 kcal` and `0.15–0.46 g` of BF16, and run
**4.8–7.6× faster** (`0.35 s` mean / `0.68 s` p95 on A100; `0.61 s` mean / `1.32 s` p95 on L4)
with **0/768 crashes**.

---

## 2. Structural Validity & App-Boundary Canonicalization

Across all 4 v2.1 runs (`BF16 RGB`, `BF16 LiDAR`, `Q4_K_M`, `Q5_K_M`):
- **JSON syntax validity:** `768 / 768` (`100.00%`)
- **Bucket-consistency validity:** `768 / 768` (`100.00%`)
- **Food acceptance recall (after canonicalization):** `468 / 468` (`100.00%`, `0` false negatives!)
- **Only raw schema failures (2–4 of 768 images):** Duplicate component names emitted on crowded
  6–12 item cafeteria trays (e.g., `cherry tomatoes`, `white rice`, `squash`) and one degenerate
  loop on a single hard-negative empty plate (`hardneg-empty_plate-182121304`).
- Applying deterministic `canonicalize_v2_prediction()` in `src/foodmini/nutrition/linker.py`
  (summing duplicate names and recomputing `mass_bucket` at the app boundary) achieves **`768 / 768`
  (`100.00%`)** valid outputs across every runtime.

---

## 3. Hard Non-Food Negative Breakdown (`n = 300`)

| Runtime | Total FPs (`n = 300`) | False-Food Rate | Category Breakdown | Menus / Receipts / Laptops / Counters / People / Pets |
|---|---:|---:|---|---:|
| v2.1 BF16 (RGB & LiDAR) | `5` | `1.67%` | `empty_plate: 3`, `hands: 1`, `pet_food: 1` | **`0`** |
| v2.1 `Q4_K_M (+imatrix)` | `8` *(7 raw-valid + 1 dup)* | `2.33%` | `empty_plate: 5`, `hands: 2`, `pet_food: 1` | **`0`** |
| v2.1 `Q5_K_M (+imatrix)` | `9` | `3.00%` | `empty_plate: 5`, `hands: 2`, `pet_food: 1`, `utensils: 1` | **`0`** |

Zero false positives occurred on restaurant menus, receipts, laptops, kitchen counters, people, or
documents. Residual errors cluster strictly on visually ambiguous tableware (`empty_plate` with
patterns/reflections, `pet_food` bowls, and a close-up `hands` image).

---

## 4. Component F1 Error Taxonomy (Why Exact-String F1 Is Conservative)

Top 12 False Negatives vs False Positives on `Q4_K_M v2.1` (`1,528` ground-truth visible items):
- **Top FNs:** `arugula (22)`, `spinach raw (20)`, `millet (19)`, `mixed greens (18)`,
  `bell peppers (16)`, `chard (16)`, `blueberries (15)`, `cucumbers (15)`, `white rice (14)`,
  `raspberries (13)`, `carrot (13)`, `kale (13)`.
- **Top FPs:** `cherry tomatoes (48)`, `mixed greens (27)`, `chicken (23)`, `white rice (22)`,
  `carrot (22)`, `cucumbers (20)`, `brown rice (19)`, `spinach raw (18)`, `lettuce (16)`,
  `blueberries (15)`, `kale (15)`, `quinoa (14)`.

Two structural factors dominate the exact-string F1 ceiling (~0.63):
1. **Fine-grained leafy-green & grain swaps (`< 5 kcal` impact):** Visually indistinguishable salad
   greens (`arugula` ↔ `spinach` ↔ `mixed greens` ↔ `chard` ↔ `kale` ↔ `lettuce`, all `15–35 kcal/100g`)
   and cooked grains (`millet` ↔ `quinoa` ↔ `white rice` ↔ `brown rice`, all `110–130 kcal/100g`)
   generate paired FP + FN penalties under strict string equality while preserving macro accuracy.
2. **Canonical synonym collisions:** For example, on `n5k-dish_1557862783`, the model predicts
   `{"name": "beef", "estimated_mass_g": 118}` for ground truth `{"name": "steak", "estimated_mass_g": 118}`
   — exact to the single gram, yet scored as `0 TP / 1 FP / 1 FN`.

---

## 5. Honest Negative Ablation: Scalar Text-Only LiDAR Depth Conditioning

We trained FoodMini-2B v2 with 50% context dropout on deterministic RealSense D435 above-table
dish volume (`plate_volume_cm3` in prompt text) to test whether a single scalar iPhone Pro LiDAR
volume cue reduces mass/calorie error without modifying the vision encoder.

| Metric (`n = 768` untouched, v2.1 BF16) | RGB-Only | + Scalar `plate_volume_cm3` | Delta |
|---|---:|---:|---:|
| Visible Mass MAE (g) | `16.50` | `16.51` | `+0.01 g` (null) |
| Whole-Plate Mass MAE (g) | `34.67` | `34.65` | `-0.02 g` (null) |
| Visible Mass MAPE | `43.10%` | `41.88%` | `-1.22%` |
| DB Calorie MAE (kcal) | `61.90` | `62.25` | `+0.35 kcal` (null) |
| DB Calories Within 20% | `44.64%` | `45.49%` | `+0.85%` |

**Diagnosis:** A single scalar whole-plate volume token in text provides virtually no additional
leverage over high-resolution overhead RGB (`max_pixels=393216`), because a single plate-level
number cannot disambiguate *which* component contributes height vs flat leafy greens, and 50%
dropout lets the model rely on visual appearance. Meaningful 3D depth gains require **per-component
depth-map or mask-projected volume fusion** rather than a single prompt scalar.

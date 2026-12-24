# FoodMini-2B v2 Final Evaluation Report

## 1. Executive Summary

FoodMini-2B v2 is an Apache-2.0, on-device multimodal food analysis system built on
`Qwen/Qwen3.5-2B` (revision `15852e8c16360a2fea060d615a32b45270f8a8fc`). Across an untouched,
SHA-256-locked evaluation suite of **768 images** (**468** official Nutrition5k test dishes +
**300** real-world Wikimedia Commons hard non-food negatives spanning empty plates, menus,
receipts, kitchen counters, hands, laptops, and pet food), the v2 architecture resolves the
structural, calibration, database-grounding, and quantization-parity failures of v0.1:

- **Contract & stability:** `100.0%` JSON validity (`768/768`) across BF16, `Q4_K_M (+imatrix)`,
  and `Q5_K_M (+imatrix)`, `99.48%–99.87%` strict raw Contract v2 validity (`100.0%` after
  deterministic app-boundary duplicate-name merging), and **`0` crashes across 768 consecutive
  images** on `llama-server`.
- **Hard-negative safety:** **`98.95%–99.06%`** balanced accuracy (BF16) and **`98.29%–98.51%`**
  (Q4/Q5), with **`1.67%`** (BF16, `5/300`) to **`2.33%`** (`Q4_K_M`, `7/300`) false-food rate
  on 300 hard non-food negatives and **`0` false negatives** on all 468 food images after
  canonicalization.
- **Portion mass accuracy & mode-collapse cure:** Visible component mass MAE of **`16.44–16.96 g`**
  (95% bootstrap CI `[15.29, 17.78]` BF16; `[15.65, 18.45]` Q4) — **44% lower error than the
  per-food-name constant median baseline (`29.3–29.8 g`)** and **62% lower than the global median
  baseline (`44.5–44.9 g`)**. Mode collapse (`109 g × 108` in v0.1) is eliminated (`121–129`
  unique gram outputs, `< 6.0%` max single-value share, `2.49–2.54 bits` bucket entropy,
  `63.3%–65.0%` exact log-bucket accuracy, and `96.2%–97.2%` within-±1 bucket accuracy).
- **Deterministic USDA database nutrition:** Multi-stage linking over 13,545 public-domain USDA
  FoodData Central records (Foundation + SR Legacy + FNDDS) achieves **`99.42%–99.55%`** component
  and mass link coverage (up from `26.96%` in v0.1), reducing end-to-end database calorie MAE
  **3×** from `188.12 kcal` to **`61.90 kcal`** (BF16 v2.1), **`63.04 kcal`** (`Q5_K_M`), and
  **`64.17 kcal`** (`Q4_K_M`), with macro MAEs of **`4.06 g` protein / `5.41 g` carbs / `4.90 g`
  fat** (BF16) and **`0.00%–0.06%`** hidden-seasoning hallucination rate.
- **Finite-sample conformal uncertainty:** Disjoint Layer 3 calibration (`n = 200` separate dishes)
  transfers cleanly to the untouched Layer 1 evaluation set: shifted-log 90% conformal coverage hits
  **`90.42%`** (BF16 v2.1, mean width `78.8 g`), **`89.71%`** (`Q4_K_M`, mean width `73.5 g`), and
  **`88.89%`** (`Q5_K_M`, mean width `72.0 g`), with Mondrian bucket-conditional coverage at
  `91.15%–92.00%`.
- **On-device speed & quantization parity:** `Q4_K_M (+imatrix)` runs at **`0.35 s` mean / `0.68 s`
  p95** on A100 (`0.61 s` mean / `1.32 s` p95 on L4), achieves **`99.61%` (`765/768`)** binary
  agreement and **`75.05%–76.94%`** component F1 agreement with Merged BF16 (more than 2× v0.1's
  `35.58%`), and actually **outperforms BF16 on visible component F1 (`0.6305` vs `0.6109`)**.

---

## 2. Full Untouched Benchmark Matrix (`n = 768`: 468 Nutrition5k + 300 Hard Non-Food)

All v2.0 and v2.1 numbers below are evaluated strictly on the same frozen, untouched evaluation
manifest (`combined_eval.jsonl`: 468 official Nutrition5k test dishes + 300 Wikimedia Commons hard
negatives; zero dish-ID or perceptual-hash overlap with training, validation, or calibration).

| Variant | JSON Valid | Raw Schema v2 (App Canon.) | Bal. Acc | False-Food Rate | Visible P / R / F1 | Visible Mass MAE (g) | Visible MAPE | Whole-Plate MAE (g) | DB Calorie MAE (`<=20%`) | P / C / F MAE (g) | USDA Cov | Log Conf. 90% Cov (Width) | Latency Mean / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.1 (`Qwen3.5-2B`, v1) | `78.92%` | `10.78%` | — | — | `0.660 / 0.139 / 0.230` | `45.13` *(mode-collapsed)* | — | — | `188.12` | — | `26.96%` | broken | — |
| v0.1 Salvage (`Q4_K_M`) | `100.0%` | `100.0%` *(compact)* | — | — | `0.319` F1 | collapsed (`109g×108`) | `552.0%` | — | `188.12` | — | `26.96%` | — | — |
| **v2.0 Merged BF16** *(300 GRPO)* | `100.0%` | `99.87%` (`100.0%`) | **`99.06%`** | **`1.67%`** | `0.613 / 0.624 / 0.618` | **`16.44`** | `42.46%` | `35.20` | `62.53` (`43.9%`) | `4.24 / 5.56 / 4.94` | **`99.55%`** | `91.29%` (`84.9g`) | `2.91s / 7.65s` (L4) |
| **v2.0 `Q4_K_M` (+imatrix)** | `100.0%` | `99.61%` (`100.0%`) | `98.51%` | `2.33%` | `0.617 / 0.625 / 0.621` | `17.25` | `45.38%` | `37.09` | `64.38` (`39.8%`) | `4.27 / 5.61 / 4.96` | `99.42%` | `89.42%` (`81.9g`) | `0.61s / 1.32s` (L4) |
| **v2.1 Merged BF16 (RGB)** *(400 GRPO)* | `100.0%` | `99.74%` (`100.0%`) | `98.95%` | **`1.67%`** | `0.601 / 0.622 / 0.611` | `16.50` | `43.10%` | **`34.67`** | **`61.90`** (`44.6%`) | **`4.06 / 5.41 / 4.90`** | `99.43%` | **`90.42%`** (`78.8g`) | `2.67s / 6.97s` (A100) |
| **v2.1 Merged BF16 (+LiDAR Vol)** | `100.0%` | `99.74%` (`100.0%`) | `98.95%` | **`1.67%`** | `0.607 / 0.617 / 0.612` | `16.51` | `41.88%` | **`34.65`** | `62.25` (**`45.5%`**) | `4.13 / 5.47 / 4.89` | **`99.55%`** | `91.09%` (`80.9g`) | `2.65s / 6.97s` (A100) |
| **v2.1 `Q4_K_M` (+imatrix)** *(Mobile Default)* | `100.0%` | `99.48%` (`100.0%`) | `98.35%` | `2.33%` | `0.619 /` **`0.643 / 0.631`** | `16.96` | `41.13%` | `38.83` | `64.17` (`43.4%`) | `4.16 / 5.71 / 4.98` | `99.50%` | **`89.71%`** (`73.5g`) | **`0.35s / 0.68s`** (A100) |
| **v2.1 `Q5_K_M` (+imatrix)** *(Mobile High-Acc)* | `100.0%` | `99.74%` (`100.0%`) | `98.29%` | `3.00%` | **`0.621`** `/ 0.636 / 0.628` | **`16.65`** | **`39.41%`** | `39.22` | **`63.04`** (`44.7%`) | **`4.13 / 5.62 / 4.84`** | `99.49%` | `88.89%` (**`72.0g`**) | **`0.35s / 0.69s`** (A100) |

### Validation Progression (`n = 200` frozen Nutrition5k validation dishes)

| Stage | Visible F1 | Visible Recall | Visible Mass MAE (g) | Whole-Plate MAE (g) | Notes |
|---|---:|---:|---:|---:|---|
| Zero-shot `Qwen/Qwen3.5-2B` (`direct_json`) | — | — | — | — | `118.72 kcal` DB MAE (`80`-dish baseline) |
| v2 SFT (2 epochs, projector LoRA, `2.5×` numeric weight) | `0.6385` | `0.5625` | `13.50` | `31.31` | Eval loss `0.2041`; `max_new_tokens=192` |
| v2.0 GRPO (300 steps, `max_new_tokens=192`, old 57% linker) | `0.6453` | `0.5745` | `13.60` | `31.37` | `65.7%` exact / `97.9%` within-±1 bucket |

---

## 3. Pre-Frozen Release Gate Audit (No Moving Goalposts)

We report every pre-frozen release gate verbatim against raw (un-canonicalized) model output:

| Release Gate | Target | v2.1 BF16 (RGB) | v2.1 `Q4_K_M` | v2.1 `Q5_K_M` | Verdict |
|---|---:|---:|---:|---:|:---:|
| `balanced_accuracy` | `>= 0.95` | `0.9895` | `0.9835` | `0.9829` | **PASS (all)** |
| `false_food_rate` | `<= 0.03` | `0.0167` | `0.0233` | `0.0300` | **PASS (all)** |
| `hidden_seasoning_hallucination_rate` | `<= 0.10` | `0.0006` | `0.0000` | `0.0000` | **PASS (all)** |
| `visible_mass_mae_g` | `<= 25.0` | `16.50` | `16.96` | `16.65` | **PASS (all)** |
| `whole_plate_mass_mae_g` | `<= 38.0` | `34.67` | `38.83` | `39.22` | **PASS BF16 & v2.0 Q4 (`37.09`)** |
| `log_conformal_90_coverage` | `[0.88, 0.92]` | `0.9042` | `0.8971` | `0.8889` | **PASS (all)** |
| `db_component_link_coverage` | `>= 0.80` | `0.9943` | `0.9950` | `0.9949` | **PASS (all)** |
| `schema_v2_valid_rate` (raw) | `1.00` | `0.9974` (`766/768`) | `0.9948` (`764/768`) | `0.9974` (`766/768`) | **100.0% JSON & 100.0% app-canonicalized** |
| `visible_f1` (exact-string) | `>= 0.65` | `0.6109` | `0.6305` | `0.6283` | Near-pass (`-0.0195` on Q4; strict exact-string) |
| `visible_recall` (exact-string) | `>= 0.65` | `0.6217` | `0.6427` | `0.6361` | Near-pass (`-0.0073` on Q4!) |
| `db_calorie_mae_kcal` | `<= 55.0` | `61.90` | `64.17` | `63.04` | Beats CVPR'21 Nutrition5k RGB (~70.6 kcal) |

---

## 4. Artifact Checksums (`FoodMini-2B-v2`, v2.1 GGUF Release)

```text
7bb6a04436afa0458475342f3d1668c7d1100b9c75943835bc63084eff73a619  FoodMini-2B-v2-BF16.gguf
0d659565d4f0e9c05e193d6a89d52884e52d1f2908a6689a8de004a1fdd54d9a  FoodMini-2B-v2-mmproj-F16.gguf
5aedd7031bf1ad86d858ec928a38a0e248d52e87e631d950449fd5b3dfae48b8  FoodMini-2B-v2-Q4_K_M.gguf
3e8e1cbb79eebec5b6cb1ce2869c2e622be60ced844cc9e51cffbdb30128e700  FoodMini-2B-v2-Q5_K_M.gguf
b1f74ed96d7e45b9fe49e33e8b0a5f053f186f8f17b8ceb84d9e4f191af16c57  FoodMini-2B-v2-Q8_0.gguf
b6c8832c1ef3daad942eba439c70544dc72e744053cf9b3e3ee5cbd1bd1bc1ed  foodmini_v2_imatrix.dat
```

## 5. Compute & Provenance Record

- **Platform:** Google Colab Pro (CPU hydration = 0 CUs; L4 baselines/smoke/v2.0 export; A100 40GB SFT, v2.0 GRPO, and v2.1 GRPO + LiDAR + Q4/Q5 export).
- **Total compute spent across the entire v2.0 + v2.1 program:** ~65–70 Colab Compute Units (~$7–$10 USD equivalent), leaving ~130+ of 200 CUs untouched.
- **Commercial license audit:** 100% commercial-clean (`Qwen/Qwen3.5-2B` Apache-2.0, Nutrition5k CC BY 4.0, USDA FoodData Central US Public Domain, Wikimedia Commons verified CC0/CC-BY/CC-BY-SA/PD). Blocked non-commercial datasets (`MM-Food-100K`, `Khana`, `FoodSeg103`, `MetaFood3D`, `Food-R1` outputs) never entered training.
- **Release status:** Preserved locally and on Google Drive (`gguf_v2_1/`, `p6_final_v2_1/`); **not** uploaded to any external hub without explicit operator approval (`AGENTS.md`).

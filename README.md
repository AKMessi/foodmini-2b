# FoodMini-2B

**FoodMini-2B v2** is an Apache-2.0, on-device (~1.3–1.5 GB 4/5-bit GGUF) food vision-language
system built on [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B). It rejects hard
real-world non-food images, decomposes plates into visible food items with log-spaced portion buckets
and gram estimates, links items deterministically to **13,545 public-domain USDA FoodData Central
records**, and emits **finite-sample split conformal 90% mass intervals**.

> **Safety notice:** Visual nutrition estimation is inherently uncertain (hidden oils, sauces, and
> fillings cannot be seen in a single RGB photo). FoodMini-2B is **not a medical device** and must
> not be used for insulin dosing, allergen assurance, or clinical nutrition decisions.

---

## v2.1 Untouched Evaluation Highlights (`n = 768`: 468 Nutrition5k Test + 300 Hard Non-Food)

| Variant | JSON Valid | Raw Schema v2 (App Canon.) | Balanced Acc / False-Food | Visible F1 / Recall | Visible Mass MAE *(per-name med: ~29.5g)* | Whole-Plate MAE | DB Calorie MAE (`<=20%`) | Macros P / C / F MAE | USDA Cov | Log Conf. 90% Cov (Width) | Latency Mean / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.1 (`Qwen3.5-2B`, v1) | `78.9%` | `10.8%` | — | `0.230 / 0.139` | `45.1 g` *(mode-collapsed)* | — | `188.1 kcal` | — | `27.0%` | broken | — |
| v0.1 Salvage (`Q4_K_M`) | `100%` | `100%` *(compact)* | — | `0.319` F1 | `552% MAPE` | — | `188.1 kcal` | — | `27.0%` | — | — |
| **v2.1 Merged BF16** | **`100%`** | `99.74%` (`100%`) | **`98.95%` / `1.67%`** | `0.611 / 0.622` | **`16.50 g`** | **`34.67 g`** | **`61.90 kcal`** (`44.6%`) | **`4.06 / 5.41 / 4.90 g`** | `99.43%` | **`90.42%`** (`78.8g`) | `2.67s / 6.97s` (A100) |
| **v2.1 `Q4_K_M` (+imatrix)** | **`100%`** | `99.48%` (`100%`) | `98.35%` / `2.33%` | **`0.631 / 0.643`** | `16.96 g` | `38.83 g` | `64.17 kcal` (`43.4%`) | `4.16 / 5.71 / 4.98 g` | **`99.50%`** | **`89.71%`** (`73.5g`) | **`0.35s / 0.68s`** (A100) |
| **v2.1 `Q5_K_M` (+imatrix)** | **`100%`** | `99.74%` (`100%`) | `98.29%` / `3.00%` | `0.628 / 0.636` | **`16.65 g`** (`39.4% MAPE`) | `39.22 g` | **`63.04 kcal`** (`44.7%`) | `4.13 / 5.62 / 4.84 g` | `99.49%` | `88.89%` (`72.0g`) | **`0.35s / 0.69s`** (A100) |

Key takeaways:
- **Zero crashes across 768 consecutive images** on `llama-server` (`Q4_K_M` and `Q5_K_M`), with
  **`99.61%` binary parity** and **`75.1%–76.9%` component F1 parity** vs Merged BF16.
- **44% lower portion mass error** than the per-food-name constant median baseline (`16.5 g` vs
  `29.8 g`), with mode collapse completely eliminated (`121–129` unique gram values, `< 5.8%` max
  share, `0.00%` hidden-seasoning hallucinations).
- **100% commercial-license-clean** (`Qwen3.5-2B` Apache-2.0, Nutrition5k CC BY 4.0, USDA FoodData
  Central US Public Domain, Wikimedia Commons CC/PD) — trained end-to-end for **~65–70 Colab CUs
  (~$7–$10 USD equivalent)**.

---

## Architecture: Contract v2 Decoupling

1. **On-device 2B VLM (`schemas/food_analysis_v2.schema.json`):** Emits compact canonical JSON in
   coarse-to-fine cognitive order: `is_food -> ambiguity -> foods[name -> mass_bucket ->
   estimated_mass_g]`. Trained with vision-projector (`visual.merger`) LoRA, `2.5×` numeric/bucket
   loss weighting, and 400-step GRPO/DAPO RLVR against live USDA database rewards.
2. **Deterministic App Layer (`src/foodmini/nutrition/linker.py` + `src/foodmini/evaluation/conformal.py`):**
   Merges any duplicate component names (`canonicalize_v2_prediction`), links each item to an exact
   public-domain USDA `fdc_id` (`99.5%` coverage, zero fabricated nutrition), computes macro totals,
   and attaches finite-sample shifted-log & Mondrian 90% mass intervals (`schemas/food_analysis_app_v2.schema.json`).

---

## Quickstart

### Local CPU validation & tests
```powershell
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_linker.py tests/test_v2_pipeline.py tests/test_contract_v2.py tests/test_calibration.py
```

### Run on-device GGUF via `llama.cpp`
```bash
llama-server \
  -m FoodMini-2B-v2-Q4_K_M.gguf \
  --mmproj FoodMini-2B-v2-mmproj-F16.gguf \
  --host 127.0.0.1 --port 8091 --jinja -ngl 99 -c 4096 --parallel 1
```

### Reproduce end-to-end on Google Colab (`notebooks/colab/`)
1. `00_hydrate_data.ipynb` (CPU, 0 CUs): Download Nutrition5k RGB+depth, 300+ Wikimedia hard
   negatives, full 13,545-entry USDA FDC reference, build frozen SHA-256 manifests.
2. `02_smoke_20_v2.ipynb` (L4, <1 CU): Mandatory 20-example smoke gate.
3. `03_sft_vision_ablation.ipynb` (A100, ~8 CUs): 2-epoch BF16 SFT with `visual.merger` LoRA +
   `2.5×` numeric loss weighting.
4. `06_v2_1_grpo_lidar_final.ipynb` (A100, ~25 CUs, auto-disconnects): 400-step GRPO/DAPO RLVR,
   BF16 merge, `llama.cpp` CUDA `imatrix` export (`Q4_K_M`, `Q5_K_M`, `Q8_0`, `BF16`, `mmproj-F16`),
   untouched 768-image RGB & LiDAR evaluations, and Q4/Q5 soak & parity benchmarks.

---

## Key Documentation

- **Paper (alphaXiv, DOI [`10.83249/pydw-1j71`](https://doi.org/10.83249/pydw-1j71)):** [`alphaxiv.org/abs/2612.foodmini`](https://www.alphaxiv.org/abs/2612.foodmini) ([PDF](paper/FoodMini-2B-v2.pdf) | [LaTeX](paper/foodmini_2b_v2.tex))
- **Open Weights (Hugging Face GGUFs):** [`AKMESSI/FoodMini-2B-v2-GGUF`](https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF)
- **Model Card & Checksums:** [MODEL_CARD.md](MODEL_CARD.md)
- **Final v2 Evaluation Report:** [reports/v2/EVALUATION_REPORT_V2.md](reports/v2/EVALUATION_REPORT_V2.md)
- **Error Analysis, Quantization Parity & LiDAR Negative Result:** [reports/v2/ERROR_ANALYSIS_AND_PARITY_V2.md](reports/v2/ERROR_ANALYSIS_AND_PARITY_V2.md)
- **Operating Rules:** [AGENTS.md](AGENTS.md)
- **Historical v0.1 & Salvage Audits:** [reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md), [reports/salvage/FINAL_SALVAGE_STATUS.md](reports/salvage/FINAL_SALVAGE_STATUS.md)

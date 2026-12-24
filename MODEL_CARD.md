---
language: en
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - food
  - nutrition
  - vision-language
  - multimodal
  - grpo
  - rlvr
  - gguf
  - conformal-prediction
  - on-device
  - qwen3.5
---

# FoodMini-2B v2 (`FoodMini-Qwen3.5-2B-v2`)

**FoodMini-2B v2** is an Apache-2.0, on-device (~1.3–1.5 GB quantized) vision-language system built
on `Qwen/Qwen3.5-2B` for **food/non-food gating, visible food decomposition, and calibrated
portion-mass estimation**, paired with a **deterministic 13,545-entry USDA FoodData Central entity
linker** and **finite-sample split conformal uncertainty intervals**.

Rather than asking a 2B model to hallucinate nutrition numbers directly, FoodMini-2B v2 decouples
the contract: the 2B VLM outputs a strict, compact **Contract v2 JSON** (`is_food -> ambiguity ->
foods[name -> mass_bucket -> estimated_mass_g]`), while the deterministic application layer computes
auditable USDA calories/macros and distribution-free 90% mass intervals.

---

## Headline Untouched Results (`n = 768`: 468 Nutrition5k Test + 300 Hard Real-World Non-Food)

| Variant | JSON Valid | Raw Schema v2 (App Canon.) | Bal. Acc / False-Food | Visible F1 / Recall | Visible Mass MAE *(per-name med: ~29.5g)* | Whole-Plate MAE | DB Calorie MAE (`<=20%`) | P / C / F MAE | USDA Cov | Log Conformal 90% Cov (Width) | Latency Mean / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.1 (`Qwen3.5-2B`, v1) | `78.9%` | `10.8%` | — | `0.230 / 0.139` | `45.1 g` *(collapsed)* | — | `188.1 kcal` | — | `27.0%` | broken | — |
| v0.1 Salvage (`Q4_K_M`) | `100%` | `100%` *(compact)* | — | `0.319` F1 | `552% MAPE` | — | `188.1 kcal` | — | `27.0%` | — | — |
| **v2.1 Merged BF16 (RGB)** | **`100%`** | `99.74%` (`100%`) | **`98.95%` / `1.67%`** | `0.611 / 0.622` | **`16.50 g`** | **`34.67 g`** | **`61.90 kcal`** (`44.6%`) | **`4.06 / 5.41 / 4.90 g`** | `99.43%` | **`90.42%`** (`78.8 g`) | `2.67s / 6.97s` (A100) |
| **v2.1 `Q4_K_M` (+imatrix)** | **`100%`** | `99.48%` (`100%`) | `98.35%` / `2.33%` | **`0.631 / 0.643`** | `16.96 g` | `38.83 g` | `64.17 kcal` (`43.4%`) | `4.16 / 5.71 / 4.98 g` | **`99.50%`** | **`89.71%`** (`73.5 g`) | **`0.35s / 0.68s`** (A100) |
| **v2.1 `Q5_K_M` (+imatrix)** | **`100%`** | `99.74%` (`100%`) | `98.29%` / `3.00%` | `0.628 / 0.636` | **`16.65 g`** (`39.4% MAPE`) | `39.22 g` | **`63.04 kcal`** (`44.7%`) | `4.13 / 5.62 / 4.84 g` | `99.49%` | `88.89%` (`72.0 g`) | **`0.35s / 0.69s`** (A100) |

- **Zero crashes across 768 consecutive images** on `llama-server` (`Q4_K_M` and `Q5_K_M`), with
  **`99.61%` (`765/768`)** binary parity and **`75.1%–76.9%`** component F1 agreement vs BF16.
- **Hidden-seasoning hallucination rate:** **`0.00%`** (`Q4_K_M`, `Q5_K_M`) / `0.06%` (BF16).
- **Mode collapse completely cured:** `121–129` unique gram values, `< 5.8%` max single-value share,
  `63.3%–65.0%` exact log-bucket accuracy, and `96.2%–97.2%` within-±1 bucket accuracy.
- **v2.0 vs v2.1 & LiDAR depth ablation:** See [EVALUATION_REPORT_V2.md](reports/v2/EVALUATION_REPORT_V2.md)
  and [ERROR_ANALYSIS_AND_PARITY_V2.md](reports/v2/ERROR_ANALYSIS_AND_PARITY_V2.md).

---

## Model & Training Details

- **Base model:** `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc` (Apache-2.0).
- **Stage 1 — Contract v2 SFT:** 2 epochs full-BF16 LoRA (`load_in_4bit=false`, `r=32, alpha=64, dropout=0.05`) targeting language attention/Gated-DeltaNet/MLP projections, **the multimodal projector (`visual.merger`)**, and **the top 4 vision encoder blocks (`vision_top_k_blocks=4`)** at `max_pixels=393216` (`lr=1.2e-4`, cosine, 922 steps, eff. batch 8), with **2.5× token-level loss weighting on `mass_bucket` and numeric gram tokens**, dense-plate recall boost (`>=4` items), ~18% hard non-food negatives, and coarse-to-fine key order.
- **Stage 2 — Verifiable RLVR (GRPO/DAPO):** 400 steps (`8` rollouts/prompt, `max_new_tokens=384`,
  `lr=2e-6`, asymmetric clipping `[0.20, 0.28]`, dynamic zero-variance group skipping) optimizing
  directly against strict v2 schema validity, `2×`-weighted hard-negative rejection, recall-aware
  visible component F1 (minus count-spam and hidden-seasoning penalties), shifted-log portion mass,
  and a **smooth live USDA FoodData Central calorie reward**.
- **Quantization:** Domain-calibrated `imatrix` (`foodmini_v2_imatrix.dat`) exported via `llama.cpp`
  with F16 multimodal projector (`FoodMini-2B-v2-mmproj-F16.gguf`).
- **Total training + evaluation compute:** ~65–70 Colab Compute Units (~$7–$10 USD equivalent).

---

## Released GGUF Artifacts & SHA-256 Checksums

| File | Recommended Role | SHA-256 |
|---|---|---|
| `FoodMini-2B-v2-Q4_K_M.gguf` | **Default on-device mobile** (~1.3 GB, best F1/recall `0.631/0.643`) | `5aedd7031bf1ad86d858ec928a38a0e248d52e87e631d950449fd5b3dfae48b8` |
| `FoodMini-2B-v2-Q5_K_M.gguf` | **High-accuracy mobile** (~1.5 GB, best quantized calorie MAE `63.0 kcal`) | `3e8e1cbb79eebec5b6cb1ce2869c2e622be60ced844cc9e51cffbdb30128e700` |
| `FoodMini-2B-v2-mmproj-F16.gguf` | **Required vision projector** (~0.67 GB, F16) | `0d659565d4f0e9c05e193d6a89d52884e52d1f2908a6689a8de004a1fdd54d9a` |
| `FoodMini-2B-v2-Q8_0.gguf` | Desktop / reference quantized (~2.1 GB) | `b1f74ed96d7e45b9fe49e33e8b0a5f053f186f8f17b8ceb84d9e4f191af16c57` |
| `FoodMini-2B-v2-BF16.gguf` | Full-precision GGUF reference (~4.0 GB) | `7bb6a04436afa0458475342f3d1668c7d1100b9c75943835bc63084eff73a619` |
| `foodmini_v2_imatrix.dat` | Domain importance matrix | `b6c8832c1ef3daad942eba439c70544dc72e744053cf9b3e3ee5cbd1bd1bc1ed` |

---

## Quickstart (`llama.cpp` `llama-server`)

```bash
llama-server \
  -m FoodMini-2B-v2-Q4_K_M.gguf \
  --mmproj FoodMini-2B-v2-mmproj-F16.gguf \
  --host 127.0.0.1 --port 8091 --jinja -ngl 99 -c 4096 --parallel 1
```

Always pass `chat_template_kwargs: {"enable_thinking": false}`, `temperature: 0`, `max_tokens: 384`,
the Contract v2 system/user prompts from `src/foodmini/training/formatting.py`, and enrich the
JSON output through `UsdaEntityLinker` + `enrich_v2_prediction()` in
`src/foodmini/nutrition/linker.py`.

---

## Data, Licenses & Commercial Firewall

Every training, validation, calibration, and evaluation source is verified commercial-safe:
- **Base weights:** `Qwen/Qwen3.5-2B` — **Apache-2.0**.
- **Food imagery & ground-truth mass/nutrition:** Google **Nutrition5k** — **CC BY 4.0** (attribution
  retained; dirty `deprecated` / `plate only` records and CSV outliers quarantined; hard dish-ID and
  perceptual-hash firewall across splits).
- **Hard non-food negatives:** **Wikimedia Commons** (individually verified CC0 / CC BY / CC BY-SA /
  Public Domain).
- **Nutrition grounding:** **USDA FoodData Central** (Foundation Foods + SR Legacy + FNDDS — **United
  States Public Domain**, attribution retained).
- **Strictly excluded:** Non-commercial or license-unclear datasets (`MM-Food-100K`, `Khana`,
  `FoodSeg103`, `MetaFood3D`, `Recipe1M`, and `Food-R1` teacher outputs) are blocked by an automated
  license firewall and never entered training.

---

## Intended Use, Safety & Limitations

- **Intended use:** On-device meal logging prototypes, food-image research, and interactive nutrition
  assistants where users review and edit proposed items and portion intervals.
- **Prohibited use:** **NOT a medical device.** Do not use for insulin dosing, clinical nutrition
  therapy, eating-disorder intervention, allergen safety, or autonomous medical decisions.
- **Known limitations:**
  1. **Domain scope:** Trained and benchmarked primarily on overhead Nutrition5k cafeteria dishes and
     Western/cafeteria foods. Generalization to multi-layer mixed curries, Indian thalis, bowls, and
     dim restaurant lighting has not yet been benchmarked at scale.
  2. **Invisible cooking fats/sauces:** By design, FoodMini-2B v2 predicts only *visible* items
     (`0.00%` hidden-seasoning hallucination); deterministic USDA totals therefore reflect visible
     components and can underestimate dishes cooked in unseen oil/butter.
  3. **Scalar LiDAR depth:** A single text scalar `plate_volume_cm3` yielded negligible lift over
     RGB-only (`34.65 g` vs `34.67 g` plate MAE); true 3D gains require per-component depth fusion.
  4. **Duplicate names on crowded trays:** On `0.26%–0.52%` of crowded 6–12 item trays, raw decoding
     can list the same item twice; deterministic app-boundary merging (`canonicalize_v2_prediction`)
     resolves this to `100.0%` valid output.

---

## Citation

```bibtex
@misc{kakad2026foodmini2bv2,
  title     = {FoodMini-2B v2: Decoupled Contract Post-Training, Verifiable USDA-in-the-Loop RLVR, and Conformal Calibration for On-Device Food Vision-Language Models},
  author    = {Aaryan Kakad},
  year      = {2026},
  publisher = {alphaXiv},
  doi       = {10.83249/pydw-1j71},
  url       = {https://www.alphaxiv.org/abs/2612.foodmini},
  note      = {Code: https://github.com/AKMessi/foodmini-2b | Weights: https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF}
}
```

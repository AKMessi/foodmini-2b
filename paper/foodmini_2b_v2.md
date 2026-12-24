# FoodMini-2B v2: Decoupled Contract Post-Training, Verifiable USDA-in-the-Loop RLVR, and Conformal Calibration for On-Device Food Vision-Language Models

**Aaryan Kakad**  
GitHub: `https://github.com/AKMessi/foodmini-2b` · alphaXiv: `https://alphaxiv.com/aaryan-kakad`  
December 2026 · Apache-2.0 Open Weights & Code

---

## Abstract

Deploying compact (~2B-parameter) vision-language models (VLMs) for on-device meal logging is
notoriously brittle: naive fine-tuning suffers from schema collapse, numeric mode collapse onto
default gram values, uncalibrated calorie hallucination, false detections on tableware/menus, and
severe accuracy loss under 4-bit quantization. We present **FoodMini-2B v2**, an Apache-2.0,
1.3–1.5 GB quantized multimodal food analysis system built on `Qwen/Qwen3.5-2B` for **~$7–$10 in
total cloud compute (~65–70 Colab Compute Units)** via five synergistic techniques:
1. **Contract v2 decoupling** between the 2B VLM (visible decomposition + coarse-to-fine log-spaced
   portion estimation) and a deterministic 13,545-entry USDA FoodData Central entity linker;
2. **Vision-projector (`visual.merger`) LoRA + 2.5× numeric/bucket token loss weighting**,
   completely eliminating numeric mode collapse;
3. **Verifiable RLVR (GRPO/DAPO)** optimizing against strict schema validity, 2×-weighted hard
   non-food rejection, recall-aware visible F1, shifted-log portion mass, and a smooth live USDA
   database calorie reward;
4. **Finite-sample shifted-log & Mondrian split conformal calibration** on a disjoint calibration
   split; and
5. **Domain-calibrated `imatrix` quantization** solving hybrid Gated-DeltaNet parity in `llama.cpp`.

Across **768 completely untouched evaluation images** (468 official Nutrition5k test dishes + 300
real-world Wikimedia Commons hard non-food negatives), FoodMini-2B v2 cuts end-to-end database
calorie MAE **3×** (`188.1 → 61.90 kcal` BF16; `63.04–64.17 kcal` Q5/Q4) — beating Google's original
Nutrition5k CVPR 2021 single-RGB baseline (~70.6 kcal) without directly regressing a single calorie —
while achieving **98.3%–99.0% balanced accuracy**, **1.67%–2.33% false-food rate**, **16.5–17.0 g
visible mass MAE** (44% lower than the per-name constant median baseline), **99.5% USDA coverage**,
**89.7%–90.4% empirical 90% conformal coverage**, **0/768 soak crashes**, and **0.35 s mean / 0.68 s
p95 latency** (A100; 0.61 s / 1.32 s on L4). We also document a clean negative ablation: adding a
single scalar LiDAR dish-volume cue in text yields negligible gain over overhead RGB (`34.65 g` vs
`34.67 g` plate MAE), motivating per-component 3D depth fusion for future work.

---

*(Full publication-ready LaTeX source with bibliography and formatted tables is in [foodmini_2b_v2.tex](foodmini_2b_v2.tex); complete benchmark artifacts and error audits are in [EVALUATION_REPORT_V2.md](../reports/v2/EVALUATION_REPORT_V2.md) and [ERROR_ANALYSIS_AND_PARITY_V2.md](../reports/v2/ERROR_ANALYSIS_AND_PARITY_V2.md).)*

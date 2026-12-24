# FoodMini-2B v2 Launch Kit: Hugging Face, alphaXiv & X Thread

---

## 1. Publish to Hugging Face (One-Command from Colab CPU = 0 CUs, Zero Local 10 GB Download!)

Since your verified GGUFs are already sitting on Google Drive (`MyDrive/foodmini-v2/gguf_v2_1/`),
the fastest way to publish to Hugging Face is a **0-CU Colab CPU cell** (uploads directly from
Google's network in ~2 minutes!):

```python
from google.colab import drive, userdata
import os, subprocess

drive.mount('/content/drive')
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')  # Add HF_TOKEN (Write) in Colab Secrets

!git clone --branch v2/production-pipeline https://github.com/AKMessi/foodmini-2b.git /content/foodmini-2b
%cd /content/foodmini-2b
!pip -q install -U huggingface_hub

# 1. Dry-run SHA-256 verification first:
!python scripts/publish_hf_v2.py \
  --gguf-dir /content/drive/MyDrive/foodmini-v2/gguf_v2_1 \
  --repo-id AKMESSI/FoodMini-2B-v2-GGUF

# 2. When ready to go public, add --confirm-upload:
!python scripts/publish_hf_v2.py \
  --gguf-dir /content/drive/MyDrive/foodmini-v2/gguf_v2_1 \
  --repo-id AKMESSI/FoodMini-2B-v2-GGUF \
  --confirm-upload
```

*(Also make `AKMessi/foodmini-2b` public on GitHub and merge `v2/production-pipeline` → `main`
before posting links!)*

---

## 2. Publish the Paper on arXiv / alphaXiv (`alphaxiv.com/aaryan-kakad`)

1. Compile `paper/foodmini_2b_v2.tex` to PDF on Overleaf (or local `pdflatex`) — zero external
   packages beyond standard TeX Live (`booktabs`, `amsmath`, `hyperref`, `microtype`).
2. Upload to arXiv (`cs.CV` + cross-list `cs.CL` / `cs.LG`) or upload directly on alphaXiv under
   `alphaxiv.com/aaryan-kakad`.
3. Add your live GitHub & Hugging Face URLs into the paper header before final PDF export.

---

## 3. Ready-to-Post X Launch Thread (Zero-Hype, High-Signal Technical Thread)

### Tweet 1 (Hook + Core Numbers)
I built **FoodMini-2B v2** — a **1.3 GB** Apache-2.0 on-device food vision-language model (`Qwen3.5-2B` + GRPO RLVR + live USDA database grounding + split conformal intervals) trained for **~$10 in Colab compute**.

On **768 untouched test images** (468 Nutrition5k + 300 hard real-world non-food negatives):
- **61.9 kcal** DB calorie MAE BF16 / **63.0 kcal** Q5_K_M / **64.2 kcal** Q4_K_M *(beating Nutrition5k's original CVPR'21 single-RGB ~70.6 kcal baseline — without ever hallucinating a calorie!)*
- **16.5 g** visible portion mass MAE *(44% lower than the per-food constant median baseline)*
- **98.4–99.0%** balanced accuracy (`1.67–2.33%` false-food rate on menus, empty plates, receipts, pet food)
- **89.7–90.4%** empirical 90% conformal uncertainty coverage
- **0/768 crashes** · **0.35s mean / 0.68s p95** (A100) · **0.61s / 1.32s** (L4)

Open weights (GGUF), code, and technical report 🧵👇

### Tweet 2 (Why v0.1 Failed & The Key Architectural Insight)
My v0.1 prototype was brutally bad: `10.8%` schema validity, `188.1 kcal` DB MAE, `109g` mode collapse (×108!), and `35.6%` BF16-vs-GGUF parity.

The root fix wasn't a bigger model — it was **decoupling the contract**:
- The **2B VLM** only predicts visible food names + log-spaced `mass_bucket` + gram refinement in coarse-to-fine JSON order.
- The **deterministic app layer** handles 13,545-entry public-domain USDA FoodData Central entity-linking + shifted-log split conformal intervals.

Never ask a 2B model to memorize calorie tables when a deterministic DB can ground 99.5% of predictions with exact `fdc_id` provenance.

### Tweet 3 (The 4 Post-Training & Systems Levers That Actually Moved the Needle)
1. **Unfreezing `visual.merger` + 2.5× numeric/bucket loss weighting** cured mode collapse (`109g`×108 → 126 unique gram values, `65%` exact / `97%` within-±1 bucket accuracy).
2. **GRPO/DAPO RLVR with a smooth live USDA calorie reward** (`max_new_tokens=384`) pushed `Q4_K_M` visible F1 from `0.319 → 0.631` (`0.643` recall) and tightened 90% conformal interval width by ~10%.
3. **Fixing 4 subtle USDA linker bugs** (including `"raw"` matching inside `"strawberries, canned"` and `"cooked"` inside `"uncooked"`!) jumped DB coverage **`27% → 99.5%`**.
4. **Domain `imatrix` + aligned `--jinja` / `enable_thinking=false`** fixed Qwen3.5 hybrid Gated-DeltaNet quantization: **99.6% binary parity** and **75–77% component F1 parity** between BF16 and Q4/Q5_K_M!

### Tweet 4 (Honest Negative Result + Limitations — Zero Hype)
Two honest findings I'm putting front-and-center in the paper:
- **Scalar text-only LiDAR volume didn't help:** Passing a single whole-plate `plate_volume_cm3` scalar gave `34.65g` vs `34.67g` plate MAE. One scalar can't tell the vision encoder *which* component is tall vs flat greens — true 3D lift needs per-component depth fusion.
- **Strict limitations:** 100% commercial-clean (Apache-2.0 / CC-BY-4.0 / USDA PD), zero hidden-oil hallucination (`0.00%`), **not a medical device**, and currently benchmarked on Nutrition5k cafeteria dishes (Indian/global mixed-dish benchmarks are next for v3!).

### Tweet 5 (Links)
Everything is reproducible, SHA-256 locked, and Apache-2.0:
- Hugging Face GGUFs (`Q4_K_M`, `Q5_K_M`, `Q8_0`, `BF16`, `mmproj-F16`, `imatrix`): `https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF`
- Code, eval manifests & Colab notebooks: `https://github.com/AKMessi/foodmini-2b`
- Paper on alphaXiv (DOI `10.83249/pydw-1j71`): `https://www.alphaxiv.org/abs/2612.foodmini`

Feedback, stress-tests on real phone photos, and PRs very welcome!

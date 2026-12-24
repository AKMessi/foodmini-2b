#!/usr/bin/env python3
"""Render a publication-grade arXiv/alphaXiv-ready PDF for FoodMini-2B v2."""

from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
HTML_PATH = PAPER_DIR / "foodmini_2b_v2.html"
PDF_PATH = PAPER_DIR / "FoodMini-2B-v2.pdf"


def _svg_data_uri(name: str) -> str:
    data = (FIG_DIR / name).read_bytes()
    return f"data:image/svg+xml;base64,{base64.b64encode(data).decode('ascii')}"


def build_html() -> str:
    fig1_uri = _svg_data_uri("fig1_accuracy_progression.svg")
    fig2_uri = _svg_data_uri("fig2_calibration_and_buckets.svg")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>FoodMini-2B v2: Decoupled Contract Post-Training, Verifiable USDA-in-the-Loop RLVR, and Conformal Calibration for On-Device Food Vision-Language Models</title>
<style>
  @page {{
    size: A4;
    margin: 20mm 18mm 20mm 18mm;
    @top-center {{
      content: "FoodMini-2B v2: Decoupled Contract Post-Training, Verifiable RLVR & Conformal Calibration";
      font-family: "Times New Roman", "Georgia", serif;
      font-size: 8pt;
      color: #555;
    }}
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", "Georgia", serif;
      font-size: 9pt;
      color: #333;
    }}
  }}
  @page :first {{
    @top-center {{ content: ""; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", "Liberation Serif", "Georgia", serif;
    font-size: 10.2pt;
    line-height: 1.44;
    color: #111;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  header.paper-header {{
    text-align: center;
    border-top: 2.2pt solid #111;
    border-bottom: 1pt solid #111;
    padding: 13pt 8pt 11pt 8pt;
    margin-bottom: 12pt;
  }}
  header.paper-header h1 {{
    font-size: 15.8pt;
    line-height: 1.24;
    margin: 0 0 8pt 0;
    font-weight: 700;
    color: #000;
  }}
  .author {{
    font-size: 11pt;
    font-weight: 700;
    margin: 0 0 3pt 0;
  }}
  .affil {{
    font-size: 8.6pt;
    color: #222;
    margin: 0;
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    line-height: 1.45;
  }}
  .affil a {{ color: #1b4f72; text-decoration: none; }}
  .date-line {{
    font-size: 8.8pt;
    color: #444;
    margin-top: 4pt;
    font-style: italic;
  }}
  .abstract-box {{
    margin: 0 18pt 12pt 18pt;
    padding: 8pt 12pt;
    background: #fafafa;
    border-left: 2.5pt solid #1f4e79;
    font-size: 9.4pt;
    line-height: 1.40;
  }}
  .abstract-box .abs-title {{
    text-align: center;
    font-weight: 700;
    font-size: 10pt;
    margin-bottom: 4pt;
    letter-spacing: 0.4pt;
    text-transform: uppercase;
  }}
  h2 {{
    font-size: 11.8pt;
    font-weight: 700;
    margin: 13pt 0 5pt 0;
    border-bottom: 0.5pt solid #bbb;
    padding-bottom: 2pt;
    color: #0b2545;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.4pt;
    font-weight: 700;
    margin: 9pt 0 3.5pt 0;
    color: #16324f;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 6pt 0; }}
  ul, ol {{ margin: 3pt 0 7pt 16pt; padding: 0; }}
  li {{ margin-bottom: 3pt; }}
  code {{
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 8.6pt;
    background: #f2f4f7;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
  }}
  .eq {{
    text-align: center;
    margin: 6pt 0 7pt 0;
    font-style: italic;
    font-size: 9.8pt;
  }}
  figure {{
    margin: 9pt 0 11pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    width: 100%;
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figcaption {{
    font-size: 8.7pt;
    line-height: 1.35;
    color: #222;
    text-align: justify;
    margin-top: 4pt;
    padding: 0 4pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7pt 0 10pt 0;
    font-size: 8.1pt;
    line-height: 1.28;
    page-break-inside: avoid;
  }}
  caption {{
    font-size: 8.8pt;
    line-height: 1.32;
    text-align: justify;
    margin-bottom: 4pt;
    color: #111;
  }}
  th, td {{
    padding: 3.4pt 3.2pt;
    text-align: right;
    border: none;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead tr {{
    border-top: 1.3pt solid #111;
    border-bottom: 0.8pt solid #111;
    background: #f5f7fa;
  }}
  tbody tr.sep td {{ border-top: 0.6pt solid #888; }}
  tbody tr.highlight {{ background: #eef6fc; }}
  tbody tr:last-child {{ border-bottom: 1.3pt solid #111; }}
  .num-bold {{ font-weight: 700; color: #0b2545; }}
  .callout {{
    border: 0.8pt solid #b8c9d9;
    background: #f7fafd;
    padding: 7pt 10pt;
    margin: 8pt 0;
    font-size: 9.3pt;
    page-break-inside: avoid;
  }}
  .spec-table th, .spec-table td {{
    text-align: left;
    vertical-align: top;
    padding: 3.5pt 4.5pt;
  }}
  .sha-table td {{
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 7.2pt;
    text-align: left;
    padding: 2.5pt 4pt;
    white-space: nowrap;
  }}
  .sha-table td:nth-child(2) {{
    white-space: normal;
  }}
  .sha-table th {{ text-align: left; font-size: 8pt; }}
  .refs {{
    font-size: 8.9pt;
    line-height: 1.36;
  }}
  .refs p {{
    padding-left: 18pt;
    text-indent: -18pt;
    margin-bottom: 4pt;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<header class="paper-header">
  <h1>FoodMini-2B v2: Decoupled Contract Post-Training, Verifiable USDA-in-the-Loop RLVR, and Conformal Calibration for On-Device Food Vision-Language Models</h1>
  <div class="author">Aaryan Kakad</div>
  <div class="affil">
    Code: <a href="https://github.com/AKMessi/foodmini-2b">github.com/AKMessi/foodmini-2b</a> &middot;
    Weights: <a href="https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF">huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF</a><br/>
    Author Profile: <a href="https://alphaxiv.com/aaryan-kakad">alphaxiv.com/aaryan-kakad</a>
  </div>
  <div class="date-line">Technical Report &middot; December 2026 &middot; Apache-2.0 Open Weights &amp; Reproducible Pipeline</div>
</header>

<div class="abstract-box">
  <div class="abs-title">Abstract</div>
  Deploying compact (~2B-parameter) vision-language models (VLMs) for on-device meal logging is notoriously brittle: naive end-to-end fine-tuning suffers from schema collapse, numeric mode collapse onto default gram values, uncalibrated calorie hallucination, false detections on tableware and menus, and severe accuracy degradation under 4-bit quantization. We present <strong>FoodMini-2B v2</strong>, an Apache-2.0, 1.3&ndash;1.5&nbsp;GB quantized multimodal food analysis system built on <code>Qwen/Qwen3.5-2B</code> for under $10 in total cloud compute (~65&ndash;70 Colab Compute Units) via five synergistic mechanisms:
  (1)&nbsp;<strong>Contract v2 decoupling</strong>, separating visible component decomposition and coarse-to-fine log-spaced portion estimation (owned by the 2B VLM) from deterministic 13,545-entry USDA FoodData Central entity-linking and uncertainty quantification (owned by the application layer);
  (2)&nbsp;<strong>full-BF16 multimodal LoRA on the vision-language projector (<code>visual.merger</code>) and top-4 ViT blocks with 2.5&times; numeric/bucket loss weighting</strong>, curing numeric mode collapse;
  (3)&nbsp;<strong>verifiable RLVR (GRPO/DAPO)</strong> optimizing directly against strict schema validity, 2&times;-weighted hard non-food rejection, recall-aware visible F1, shifted-log portion mass, and a smooth live USDA database calorie reward;
  (4)&nbsp;<strong>finite-sample shifted-log and Mondrian split conformal prediction</strong> on a disjoint calibration split; and
  (5)&nbsp;<strong>domain-calibrated <code>imatrix</code> quantization</strong> resolving hybrid Gated-DeltaNet parity in <code>llama.cpp</code>.
  Across an untouched 768-image evaluation suite (468 official Nutrition5k test dishes + 300 real-world Wikimedia Commons hard non-food negatives), FoodMini-2B v2 cuts end-to-end database calorie MAE <strong>3&times;</strong> from 188.1 to <strong>61.90&nbsp;kcal</strong> (BF16) and <strong>63.04&ndash;64.17&nbsp;kcal</strong> (<code>Q5_K_M</code>/<code>Q4_K_M</code>)&mdash;outperforming Google&rsquo;s original Nutrition5k CVPR&nbsp;2021 single-RGB baseline (~70.6&nbsp;kcal) without directly regressing a single calorie&mdash;while achieving <strong>98.3&ndash;99.0%</strong> balanced accuracy, <strong>1.67&ndash;2.33%</strong> false-food rate, <strong>16.5&ndash;17.0&nbsp;g</strong> visible mass MAE (44% lower than the per-name constant median baseline), <strong>99.5%</strong> USDA link coverage, <strong>89.7&ndash;90.4%</strong> empirical 90% conformal coverage, <strong>0/768</strong> soak crashes, and <strong>0.35&nbsp;s mean / 0.68&nbsp;s p95</strong> latency (A100; 0.61&nbsp;s / 1.32&nbsp;s on L4). We also document a clean negative result: injecting a single scalar LiDAR dish-volume cue in text yields negligible lift over overhead RGB (34.65&nbsp;g vs.&nbsp;34.67&nbsp;g plate MAE), motivating per-component 3D depth fusion for future work.
</div>

<h2>1. Introduction &amp; Autopsy of v0.1 Failures</h2>
<p>
  On-device meal logging demands properties that generic multimodal chatbots rarely satisfy simultaneously: offline sub-second inference under a ~1.5&nbsp;GB memory budget, strict machine-parseable JSON output, near-zero false triggers on menus, receipts, and empty tableware, auditable nutritional provenance, and honest uncertainty intervals. Our prior controlled baseline, <strong>FoodMini-2B v0.1</strong> (<code>Qwen/Qwen3.5-2B</code> fine-tuned with language-only QLoRA on a monolithic production schema), exposed five compounding systems failures:
</p>
<ol>
  <li><strong>Training/inference contract collapse:</strong> Only 10.78% strict production-schema validity and 89.71% catastrophic output rate because training supervised partial JSON subsets while inference demanded ungrounded nutrition and range fields.</li>
  <li><strong>Severe numeric mode collapse:</strong> Under grammar-constrained salvage decoding, <code>Q4_K_M</code> reached 100% JSON validity but collapsed onto <code>109&nbsp;g</code> (&times;108) and <code>100&nbsp;g</code> (&times;38), yielding 552% component MAPE and 0.319 component F1.</li>
  <li><strong>Broken deterministic grounding:</strong> Exact <code>(name, state)</code> lookup matched only 26.96% of predicted components in USDA FoodData Central, leaving 73% of predicted mass unpriced (188.12&nbsp;kcal database calorie MAE).</li>
  <li><strong>Unexplained Transformers-vs-GGUF parity gap:</strong> Merged Transformers and BF16 GGUF agreed on only 35.58% component F1 under <code>llama.cpp</code>, making mobile deployment untrustworthy.</li>
  <li><strong>Uncalibrated uncertainty:</strong> Symmetric additive split conformal intervals failed on heavy-tailed gram distributions (median 6.6&nbsp;g) and contained a silent parameter bug that dropped minimum-width guards.</li>
</ol>
<p>
  Rather than scaling to a cloud model or scraping license-unclear datasets, we redesign the post-training, entity-linking, calibration, and quantization pipeline under a strict <strong>commercial-license firewall</strong> (Apache-2.0 base weights, CC BY&nbsp;4.0 Nutrition5k [1], US Public Domain USDA FoodData Central, and verified CC/PD Wikimedia Commons hard negatives; blocking non-commercial sources such as MM-Food-100K, Khana, FoodSeg103, MetaFood3D, and noisy teacher outputs) and a strict <strong>SHA-256 zero-leakage split firewall</strong>.
</p>

<h2>2. System Architecture: Contract v2 Decoupling</h2>
<p>
  Our core architectural principle is a strict separation between <em>visual perception</em> (the 2B VLM) and <em>deterministic nutrition &amp; uncertainty computation</em> (the application layer):
</p>
<ul>
  <li><strong>Model Boundary (Contract v2, <code>food_analysis_v2.schema.json</code>):</strong> The VLM emits compact canonical JSON in coarse-to-fine cognitive key order: <code>is_food</code> &rarr; <code>ambiguity</code> &rarr; <code>foods[name</code> &rarr; <code>mass_bucket</code> &rarr; <code>estimated_mass_g]</code>. Eight log-spaced buckets (<code>1-5g</code>, <code>6-15g</code>, <code>16-30g</code>, <code>31-60g</code>, <code>61-120g</code>, <code>121-250g</code>, <code>251-500g</code>, <code>gt_500g</code>) force the decoder to commit to an order of magnitude before refining integer grams. Invisible seasonings (salt, olive oil, pepper, vinegar) and dirty dataset artifacts (<code>plate only</code>, <code>deprecated</code>, physical CSV outliers) are excluded from visible supervision so the model never hallucinates unseen ingredients.</li>
  <li><strong>Application Boundary (<code>src/foodmini/nutrition/linker.py</code>):</strong> Raw model outputs pass through deterministic duplicate-name canonicalization (summing grams and recomputing <code>mass_bucket</code> when a crowded tray lists two piles of the same food), multi-stage USDA FoodData Central entity linking over 13,545 official public-domain records (Foundation Foods + SR Legacy + FNDDS), and finite-sample split conformal interval enrichment.</li>
</ul>

<h3>2.1 Diagnosing &amp; Fixing Deterministic USDA Entity Linking (27.0% &rarr; 99.6% Coverage)</h3>
<p>
  Scaling our entity linker from ~300 USDA Foundation records to all 13,545 unified public-domain USDA records initially yielded only <strong>57.31%</strong> component coverage (<strong>47.57%</strong> mass coverage; <strong>55.49&nbsp;kcal</strong> oracle train MAE) because four subtle failure modes caused everyday high-calorie staples (<em>chicken, egg whites, scrambled eggs, salmon, beef, pork, potatoes, white rice, strawberries, grapes, carrot</em>) to abstain and score 0&nbsp;kcal:
</p>
<ol>
  <li><strong>Substring state collisions:</strong> Naive substring checks tagged <em>&ldquo;Strawberries, canned&rdquo;</em> as <code>raw</code> (<code>"raw"</code> inside <code>"strawberries"</code>) and <em>&ldquo;Rice, white, uncooked&rdquo;</em> as <code>cooked</code> (<code>"cooked"</code> inside <code>"uncooked"</code>). Word-boundary matching (<code>\\bstate\\b</code>) with explicit preservation priority eliminates both bugs automatically on cached USDA tables.</li>
  <li><strong>Comma-inverted USDA heads:</strong> Entries like <em>&ldquo;Cabbage, bok choy, raw&rdquo;</em> and <em>&ldquo;Rice, white, long-grain, cooked&rdquo;</em> place key descriptors after the first comma; indexing the first two non-state comma segments restores head recall.</li>
  <li><strong>Composite dish noise:</strong> Unrequested tokens (<code>salad</code>, <code>topping</code>, <code>omelet</code>, <code>beans</code>, <code>dried</code>, <code>rendered</code>) allowed <em>&ldquo;Beans and white rice&rdquo;</em> and <em>&ldquo;Carrots, raw, salad&rdquo;</em> to tie plain staples; penalizing unrequested composite tokens restores clean ranking.</li>
  <li><strong>Cross-tier ambiguity vetoes:</strong> Requiring strict density agreement across all top-5 candidates let noisy FNDDS restaurant/fat-added variants veto exact Foundation/SR Legacy entries. Protecting exact canonical non-state matches and restricting density-conflict abstention to equal-or-higher priority tiers lifted training-vocabulary coverage from <strong>57.31% &rarr; 99.60%</strong> (mass coverage <strong>47.57% &rarr; 99.63%</strong>) and cut oracle calorie MAE <strong>3.6&times;</strong> (<strong>55.49 &rarr; 15.35&nbsp;kcal</strong>) with zero fabricated nutrition.</li>
</ol>

<h2>3. End-to-End Training Pipeline, Post-Training &amp; Calibration</h2>
<p>
  Every stage from raw data ingestion to mobile GGUF verification is deterministic, SHA-256-locked, and reproducible across seven ordered pipeline stages:
</p>
<ol>
  <li><strong>Stage 0 &mdash; Data Hydration &amp; License/Leakage Firewalls (CPU, 0&nbsp;CUs):</strong> We download official Nutrition5k overhead RGB + 16-bit RealSense D435 <code>depth_raw.png</code> (revision <code>c1f80d7227568cd2e3e8dd6ea214f6b08d5cccf1</code>, CC BY&nbsp;4.0), quarantining corrupt CSV outliers (calories &gt; 10,000, protein/carbs &gt; 750&nbsp;g, fat &gt; 500&nbsp;g, per-item mass &gt; 3,000&nbsp;g, empty names, <code>plate only</code>, <code>deprecated</code>); real-world Wikimedia Commons hard non-food negatives (verified CC0/CC-BY/CC-BY-SA/PD across empty plates, menus, receipts, utensils, hands, pet food, laptops, kitchen counters); and 13,545 public-domain USDA FoodData Central records (Foundation Foods 2026-04-30 + SR Legacy 2018-04 + FNDDS 2024-10-31). Hard dish-ID and perceptual dHash firewalls enforce zero overlap across <code>train</code>, <code>validation</code>, disjoint <code>calibration</code> (<em>n</em>&nbsp;=&nbsp;200), and untouched <code>evaluation</code> (468 food + 300 hard non-food).</li>
  <li><strong>Stage 1 &mdash; Visibility-Filtered, Recall-Balanced Mixture Construction (CPU):</strong> A 4-class visibility taxonomy (<code>visible</code>, <code>partially_visible</code>, <code>not_visible</code>, <code>quarantine</code>) removes invisible seasonings from model supervision. Visible components are sorted in descending mass order (&le;12 items/plate). To combat multi-item under-listing, dense plates (&ge;4 visible items) are oversampled once without depth context (<code>dense_recall_boost_v2</code>), hard non-food negatives are targeted at ~18% of training rows, deterministic D435 above-table plate volume (<code>plate_volume_cm3</code>) is applied with <strong>50% context dropout</strong>, and 100% of targets pass strict Contract v2 round-trip validation prior to touching any GPU.</li>
  <li><strong>Stage 2 &mdash; Zero-Shot Baselines &amp; Mandatory 20-Example Smoke Gate (L4 GPU, &lt;2&nbsp;CUs):</strong> Zero-shot <code>Qwen/Qwen3.5-2B</code> under <code>direct_json</code> establishes the pre-training reference (118.72&nbsp;kcal DB MAE on 80 validation dishes). Before full training, a mandatory 20-example L4 smoke test (<code>max_pixels=262144</code>, 8 steps) verifies monotonic loss convergence (train 0.667&nbsp;&rarr;&nbsp;0.419, val 0.3888&nbsp;&rarr;&nbsp;0.3672), healthy gradient norms (5.70&nbsp;&rarr;&nbsp;1.75), 0&nbsp;NaNs, and 9.45&nbsp;GB peak VRAM in 189&nbsp;s.</li>
  <li><strong>Stage 3 &mdash; Full BF16 SFT with Multimodal Projector &amp; Top-4 ViT LoRA (A100 40GB, ~8&nbsp;CUs):</strong> Unlike v0.1 (which froze the vision stack and used NF4 QLoRA at <code>max_pixels=262144</code>), we load pinned <code>Qwen/Qwen3.5-2B</code> (<code>15852e8c16360a2fea060d615a32b45270f8a8fc</code>) in full <strong>BF16</strong> (<code>load_in_4bit=false</code>) and attach LoRA (<em>r</em>&nbsp;=&nbsp;32, &alpha;&nbsp;=&nbsp;64, dropout 0.05) to language attention/Gated-DeltaNet/MLP projections, the <strong>multimodal projector (<code>visual.merger</code>)</strong>, and the <strong>top 4 vision encoder blocks (<code>vision_top_k_blocks=4</code>)</strong>. We train for 2.0 epochs (922 optimizer steps, effective batch size 8 via micro-batch 2 &times; grad-accum 4, AdamW lr&nbsp;=&nbsp;1.2&times;10<sup>&minus;4</sup>, cosine decay, 4% warmup, weight decay 0.01, grad clip 1.0, <code>max_pixels=393216</code>, <code>max_length=2048</code>, <code>enable_thinking=False</code>, seed <code>20261224</code>) with custom multimodal collation padding <code>mm_token_type_ids</code> and concatenating 2D <code>image_grid_thw</code>. Assistant-target-only cross-entropy applies a <strong>2.5&times; token weight</strong> to all tokens matching <code>^\\s*(?:\\d+|\\d+-\\d+g|gt_500g)\\s*$</code> so numeric and bucket supervision is never drowned out by JSON boilerplate. SFT converged cleanly to <code>eval_loss = 0.2041</code> (step 600), lifting validation visible F1 from 0.319 (salvage) to <strong>0.6385</strong> and cutting visible mass MAE to <strong>13.50&nbsp;g</strong> (whole-plate MAE 31.31&nbsp;g).</li>
  <li><strong>Stage 4 &mdash; Verifiable RLVR via GRPO/DAPO (A100 40GB, ~12&ndash;20&nbsp;CUs):</strong> Starting from the SFT adapter, we run on-policy GRPO [2] with DAPO asymmetric clipping [3] (&epsilon;<sub>low</sub>&nbsp;=&nbsp;0.20, &epsilon;<sub>high</sub>&nbsp;=&nbsp;0.28), dynamic zero-variance group skipping (&sigma;<sub><em>r</em></sub>&nbsp;&lt;&nbsp;10<sup>&minus;4</sup>), batched <em>G</em>&nbsp;=&nbsp;8 rollouts/prompt (temperature 0.7, top-<em>p</em> 0.95) with KV-cache enabled during generation and gradient checkpointing re-enabled for backward passes (extending <code>mm_token_type_ids</code> with zero completion tails), an L2 KL-proxy anchor toward SFT weights, and immutable append-only rollout logs. We compare <strong>v2.0</strong> (300 steps, lr&nbsp;=&nbsp;1&times;10<sup>&minus;6</sup>, &beta;&nbsp;=&nbsp;0.04, <code>max_new_tokens=192</code>, coarse step <code>r_energy</code> on the 57% linker; val F1 0.6385&nbsp;&rarr;&nbsp;0.6453, recall 0.5625&nbsp;&rarr;&nbsp;0.5745) against <strong>v2.1</strong> (400 steps, lr&nbsp;=&nbsp;2&times;10<sup>&minus;6</sup>, &beta;&nbsp;=&nbsp;0.03, <code>max_new_tokens=384</code> eliminating busy-tray truncation penalties, fixed 99.6%-coverage USDA linker, smooth continuous calorie reward, and recall-aware set F1).</li>
  <li><strong>Stage 5 &mdash; Merge, Domain <code>imatrix</code> GGUF Quantization &amp; Split Conformal Fit:</strong> The winning LoRA adapter is merged into BF16 safetensors and converted via CUDA-compiled <code>llama.cpp</code> into BF16 GGUF and F16 multimodal projector (<code>--mmproj</code>). We compute a domain importance matrix (<code>llama-imatrix --chunks 96</code>) exclusively on held-out Contract v2 validation JSON completions, quantize to <code>Q8_0</code>, <code>Q5_K_M (+imatrix)</code>, and <code>Q4_K_M (+imatrix)</code> with SHA-256 verification, and fit disjoint Layer&nbsp;3 shifted-log and Mondrian split conformal quantiles (&alpha;&nbsp;=&nbsp;0.10, &delta;&nbsp;=&nbsp;5&nbsp;g).</li>
  <li><strong>Stage 6 &mdash; Untouched 768-Image Multi-Runtime &amp; Zero-Crash Soak Evaluation:</strong> We score Merged BF16 (RGB-only and LiDAR depth-volume modes) and <code>llama-server</code> (<code>--jinja -ngl 99 -c 4096 --parallel 1</code>, <code>enable_thinking=False</code>, <code>temperature=0</code>, <code>top_k=1</code>, <code>seed=42</code>, <code>max_tokens=384</code>, <code>cache_prompt=False</code>, strict JSON schema grammar, RGB normalized &le;1024&nbsp;px) across all 768 untouched images for both <code>Q4_K_M</code> and <code>Q5_K_M</code>.</li>
</ol>

<table class="spec-table">
  <caption><strong>Table 1.</strong> Complete training, RLVR, conformal calibration, and on-device quantization specification for FoodMini-2B v2.1.</caption>
  <thead>
    <tr>
      <th>Stage / Component</th>
      <th>Key Hyperparameters &amp; Configuration</th>
      <th>Compute / Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Base Backbone</td>
      <td><code>Qwen/Qwen3.5-2B</code> (rev. <code>15852e8c...f8a8fc</code>, Apache-2.0), full BF16 (<code>load_in_4bit=false</code>)</td>
      <td>Hybrid Attn + Gated-DeltaNet</td>
    </tr>
    <tr>
      <td>SFT LoRA Targets</td>
      <td><code>r=32, &alpha;=64, dropout=0.05</code> on LM Attn/GDN/MLP + <code>visual.merger</code> + top-4 ViT blocks</td>
      <td><code>max_pixels=393216</code></td>
    </tr>
    <tr>
      <td>SFT Optimization</td>
      <td>2.0 epochs (922 steps), eff. batch 8 (2&times;4), AdamW <code>lr=1.2e-4</code>, cosine, 4% warmup, <code>wd=0.01</code></td>
      <td>A100 (~8 CUs); <code>2.5&times;</code> num weight</td>
    </tr>
    <tr>
      <td>SFT Mixture</td>
      <td>Visible-only N5k + dense-plate (&ge;4 items) boost + ~18% Wikimedia hard neg + 50% LiDAR dropout</td>
      <td>100% pre-GPU schema valid</td>
    </tr>
    <tr class="sep">
      <td>GRPO v2.0 (Ablation)</td>
      <td>300 steps, <code>G=8</code>, <code>lr=1e-6</code>, <code>&beta;=0.04</code>, clip <code>[0.20, 0.28]</code>, <code>max_new_tokens=192</code>, seed <code>20261224</code></td>
      <td>A100 (~12 CUs); 57% linker</td>
    </tr>
    <tr class="highlight">
      <td><strong>GRPO v2.1 (Release)</strong></td>
      <td>400 steps, <code>G=8</code>, <code>lr=2e-6</code>, <code>&beta;=0.03</code>, clip <code>[0.20, 0.28]</code>, <code>max_new_tokens=384</code>, <code>T=0.7</code>, seed <code>20261225</code></td>
      <td>A100 (~18 CUs); 99.6% linker</td>
    </tr>
    <tr class="sep">
      <td>Conformal Calibration</td>
      <td>Disjoint Layer&nbsp;3 (<em>n</em>=200), shifted-log (<em>&delta;</em>=5&nbsp;g) &amp; Mondrian per bucket, finite-sample &alpha;=0.10</td>
      <td>0 CUs; target 90% coverage</td>
    </tr>
    <tr>
      <td>GGUF &amp; Inference</td>
      <td><code>llama-imatrix --chunks 96</code> on val v2 JSON; <code>Q4_K_M/Q5_K_M/Q8_0/BF16 + mmproj-F16</code>; <code>--jinja</code>, greedy</td>
      <td><code>max_tokens=384</code>, 0/768 crashes</td>
    </tr>
  </tbody>
</table>

<h3>3.1 Verifiable RLVR Reward &amp; Conformal Formulations</h3>
<p>
  Every GRPO rollout is scored deterministically with anti-hacking guards (any schema, duplicate-name, or bucket-consistency violation receives <em>R</em>&nbsp;=&nbsp;&minus;1.0; non-food safety is weighted 2&times; at +2.5 correct rejection, &minus;2.0 false-food hallucination, and &minus;1.5 rejecting real food):
</p>
<div class="eq">
  R = 0.25 + r<sub>set</sub> + r<sub>qty</sub> + r<sub>bucket</sub> + r<sub>energy</sub> &nbsp;&nbsp;(valid food rollouts; &nbsp;r<sub>bucket</sub> = 0.25 &middot; exact_bucket_acc)
</div>
<div class="eq">
  r<sub>set</sub> = max(0,&thinsp; 0.65&thinsp;F1 + 0.35&thinsp;Recall &minus; 0.12&thinsp;excess_count &minus; 0.15&thinsp;hidden_count)
</div>
<div class="eq">
  r<sub>qty</sub> = 0.7&thinsp;k&#772;<sub>comp</sub> + 0.3&thinsp;k<sub>plate</sub>, &nbsp;&nbsp;k(y&#770;, y) = 2e<sup>&minus;d</sup> / (1 + e<sup>&minus;d</sup>), &nbsp;&nbsp;d = |ln(y&#770; + &delta;) &minus; ln(y + &delta;)|
</div>
<div class="eq">
  r<sub>energy</sub> = 0.85&thinsp;exp(&minus;2&thinsp;rel_err<sub>USDA</sub>) + 0.15&thinsp;&Iota;[abs_err<sub>USDA</sub> &le; 45&nbsp;kcal]
</div>
<p>
  On the disjoint Layer&nbsp;3 calibration split, shifted-log nonconformity scores <em>s<sub>i</sub></em>&nbsp;=&nbsp;|ln(<em>y&#770;<sub>i</sub></em>&nbsp;+&nbsp;&delta;)&nbsp;&minus;&nbsp;ln(<em>y<sub>i</sub></em>&nbsp;+&nbsp;&delta;)| (&delta;&nbsp;=&nbsp;5&nbsp;g) yield the finite-sample quantile <em>q&#770;</em><sub>1&minus;&alpha;</sub> [4] (&alpha;&nbsp;=&nbsp;0.10) and multiplicative intervals [max(0, (<em>y&#770;</em>+&delta;)<em>e</em><sup>&minus;<em>q&#770;</em></sup>&minus;&delta;), (<em>y&#770;</em>+&delta;)<em>e</em><sup><em>q&#770;</em></sup>&minus;&delta;], plus Mondrian bucket-stratified quantiles per <code>mass_bucket</code>.
</p>

<figure>
  <img src="{fig1_uri}" alt="Figure 1: Database-grounded calorie MAE and visible component mass MAE progression" />
  <figcaption><strong>Figure 1.</strong> Untouched 768-image evaluation performance (468 official Nutrition5k test dishes + 300 Wikimedia hard non-food negatives). <strong>(a)</strong> Decoupling Contract v2 with our 99.5%-coverage USDA linker and live-DB RLVR cuts end-to-end calorie MAE 3&times; (188.1 &rarr; 61.9&ndash;64.2&nbsp;kcal), surpassing Google&rsquo;s original Nutrition5k CVPR&nbsp;2021 single-RGB baseline (~70.6&nbsp;kcal) without direct calorie regression. <strong>(b)</strong> Visible component mass MAE drops to 16.5&ndash;17.0&nbsp;g, beating the per-food-name constant median baseline (29.8&nbsp;g) by 44% and the global median (44.9&nbsp;g) by 62%.</figcaption>
</figure>

<h2>4. Experimental Results on the Untouched 768-Image Suite</h2>
<p>
  All final evaluations run on a frozen, untouched <strong>768-image</strong> test manifest (<strong>468</strong> official Nutrition5k test dishes spanning 1,528 visible ground-truth components + <strong>300</strong> hard Wikimedia Commons non-food negatives covering empty plates, menus, receipts, utensils, hands, pet food, laptops, and kitchen counters) with verified zero dish-ID and zero perceptual-hash overlap.
</p>

<table>
  <caption><strong>Table 2.</strong> Complete untouched evaluation matrix (<em>n</em>&nbsp;=&nbsp;768: 468 food + 300 hard negatives). App-canonicalized schema validity is <strong>100.0% (768/768)</strong> and food acceptance recall is <strong>100.0% (468/468)</strong> across every v2 run. Per-name constant median mass baseline is 28.6&ndash;30.0&nbsp;g; global median baseline is 44.3&ndash;45.0&nbsp;g.</caption>
  <thead>
    <tr>
      <th>Variant</th>
      <th>Bal. Acc</th>
      <th>FFR</th>
      <th>Vis. F1 / R</th>
      <th>Vis. MAE</th>
      <th>Plate MAE</th>
      <th>DB Cal. MAE (&le;20%)</th>
      <th>P / C / F MAE</th>
      <th>USDA Cov</th>
      <th>Log Conf. 90% (W)</th>
      <th>Mean / p95</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>v0.1 (<code>Qwen3.5-2B</code>, v1)</td><td>&mdash;</td><td>&mdash;</td><td>0.230 / 0.139</td><td>45.13 g</td><td>&mdash;</td><td>188.12 kcal</td><td>&mdash;</td><td>26.96%</td><td>broken</td><td>&mdash;</td>
    </tr>
    <tr>
      <td>v0.1 Salvage (<code>Q4_K_M</code>)</td><td>&mdash;</td><td>&mdash;</td><td>0.319 F1</td><td>collapsed</td><td>&mdash;</td><td>188.12 kcal</td><td>&mdash;</td><td>26.96%</td><td>&mdash;</td><td>&mdash;</td>
    </tr>
    <tr class="sep">
      <td>v2.0 Merged BF16 (300 GRPO)</td><td class="num-bold">99.06%</td><td class="num-bold">1.67%</td><td>0.618 / 0.624</td><td class="num-bold">16.44 g</td><td>35.20 g</td><td>62.53 (43.9%)</td><td>4.24 / 5.56 / 4.94</td><td class="num-bold">99.55%</td><td>91.29% (84.9g)</td><td>2.91s / 7.65s (L4)</td>
    </tr>
    <tr>
      <td>v2.0 <code>Q4_K_M</code> (+imatrix)</td><td>98.51%</td><td>2.33%</td><td>0.621 / 0.625</td><td>17.25 g</td><td>37.09 g</td><td>64.38 (39.8%)</td><td>4.27 / 5.61 / 4.96</td><td>99.42%</td><td>89.42% (81.9g)</td><td>0.61s / 1.32s (L4)</td>
    </tr>
    <tr class="sep">
      <td>v2.1 Merged BF16 (RGB)</td><td>98.95%</td><td class="num-bold">1.67%</td><td>0.611 / 0.622</td><td>16.50 g</td><td class="num-bold">34.67 g</td><td class="num-bold">61.90 (44.6%)</td><td class="num-bold">4.06 / 5.41 / 4.90</td><td>99.43%</td><td class="num-bold">90.42% (78.8g)</td><td>2.67s / 6.97s (A100)</td>
    </tr>
    <tr>
      <td>v2.1 Merged BF16 (+LiDAR)</td><td>98.95%</td><td class="num-bold">1.67%</td><td>0.612 / 0.617</td><td>16.51 g</td><td class="num-bold">34.65 g</td><td>62.25 (<span class="num-bold">45.5%</span>)</td><td>4.13 / 5.47 / 4.89</td><td class="num-bold">99.55%</td><td>91.09% (80.9g)</td><td>2.65s / 6.97s (A100)</td>
    </tr>
    <tr class="highlight">
      <td><strong>v2.1 <code>Q4_K_M</code> (+imatrix)</strong></td><td>98.35%</td><td>2.33%</td><td class="num-bold">0.631 / 0.643</td><td>16.96 g</td><td>38.83 g</td><td>64.17 (43.4%)</td><td>4.16 / 5.71 / 4.98</td><td>99.50%</td><td class="num-bold">89.71% (73.5g)</td><td class="num-bold">0.35s / 0.68s (A100)</td>
    </tr>
    <tr class="highlight">
      <td><strong>v2.1 <code>Q5_K_M</code> (+imatrix)</strong></td><td>98.29%</td><td>3.00%</td><td>0.628 / 0.636</td><td class="num-bold">16.65 g</td><td>39.22 g</td><td class="num-bold">63.04 (44.7%)</td><td>4.13 / 5.62 / 4.84</td><td>99.49%</td><td>88.89% (<span class="num-bold">72.0g</span>)</td><td class="num-bold">0.35s / 0.69s (A100)</td>
    </tr>
  </tbody>
</table>

<figure>
  <img src="{fig2_uri}" alt="Figure 2: Mode collapse cure and split conformal calibration" />
  <figcaption><strong>Figure 2.</strong> <strong>(a)</strong> Empirical log-bucket distribution of <code>FoodMini-2B v2.1 (Q4_K_M)</code> across 1,619 predicted components on the untouched test split: mode collapse is completely eliminated (126 unique gram values, 5.8% max single-value share, 2.50&nbsp;bits bucket entropy, 63.3&ndash;65.0% exact bucket accuracy, 96.2&ndash;97.2% within-&plusmn;1 bucket accuracy). <strong>(b)</strong> Disjoint Layer&nbsp;3 &rarr; Layer&nbsp;1 split conformal calibration hits the nominal 90.0% target across every BF16, Q4, and Q5 variant while v2.1 smooth live-USDA RLVR tightens mean interval widths by ~10% (84.9&nbsp;g &rarr; 78.8&nbsp;g BF16; 81.9&nbsp;g &rarr; 73.5&nbsp;g Q4; 72.0&nbsp;g Q5).</figcaption>
</figure>

<h3>4.1 Solving Hybrid Gated-DeltaNet Quantization Parity &amp; Soak Stability</h3>
<p>
  <code>Qwen3.5-2B</code> mixes standard attention layers with linear Gated-DeltaNet blocks, which are sensitive to naive 4-bit quantization. By calibrating a domain importance matrix (<code>foodmini_v2_imatrix.dat</code>) on held-out Contract v2 JSON completions, aligning <code>llama-server</code> with <code>--jinja</code> and <code>enable_thinking=false</code>, and enforcing JSON grammar decoding, we ran <strong>768 consecutive images</strong> through both <code>Q4_K_M</code> (~1.3&nbsp;GB) and <code>Q5_K_M</code> (~1.5&nbsp;GB) with <strong>0 crashes</strong> and <strong>100.0% JSON validity</strong>:
</p>
<ul>
  <li><strong>BF16 vs. <code>Q4_K_M (+imatrix)</code>:</strong> <strong>99.61%</strong> (765/768) binary food/non-food agreement, <strong>75.05%</strong> instance-level component F1 agreement (vs. 35.58% in v0.1), +0.46&nbsp;g mass MAE delta, +2.26&nbsp;kcal calorie delta, and <strong>+0.020 higher ground-truth visible F1</strong> (0.6305 vs.&nbsp;0.6109) at <strong>7.6&times; lower mean latency</strong> (0.35&nbsp;s vs.&nbsp;2.67&nbsp;s).</li>
  <li><strong>BF16 vs. <code>Q5_K_M (+imatrix)</code>:</strong> <strong>99.48%</strong> (764/768) binary agreement, <strong>76.94%</strong> component F1 agreement (82.15% between Q4 and Q5), +0.15&nbsp;g mass MAE delta, and only <strong>+1.14&nbsp;kcal</strong> calorie delta (63.04 vs.&nbsp;61.90&nbsp;kcal; 39.41% visible MAPE; 65.02% exact bucket accuracy).</li>
</ul>

<h2>5. Error Analysis, Honest Negative Ablation &amp; Limitations</h2>
<h3>5.1 Honest Negative Result: Scalar Text-Only LiDAR Depth Conditioning</h3>
<p>
  To test whether an iPhone Pro LiDAR depth cue improves portion regression without modifying the vision backbone, we trained with 50% dropout on deterministic RealSense D435 above-table plate volume (<code>plate_volume_cm3</code> in prompt text) and evaluated both modes on all 768 test images. Scalar volume produced essentially a <strong>null result</strong>: whole-plate mass MAE shifted from 34.67&nbsp;g to 34.65&nbsp;g (&minus;0.02&nbsp;g), visible mass MAE from 16.50&nbsp;g to 16.51&nbsp;g, and DB calorie MAE from 61.90 to 62.25&nbsp;kcal (with a modest +0.85% lift on within-20% calories, 44.64% &rarr; 45.49%). A single dish-level scalar cannot inform the model which individual component has height versus flat garnish; effective 3D conditioning requires <strong>per-component depth-map or mask-projected volume fusion</strong>.
</p>

<h3>5.2 Hard-Negative Failures, Duplicate Deduplication &amp; Exact-String F1 Conservatism</h3>
<ul>
  <li><strong>Hard non-food safety (<em>n</em>&nbsp;=&nbsp;300):</strong> BF16 produced only 5 false positives (3 <code>empty_plate</code>, 1 close-up <code>hands</code>, 1 <code>pet_food</code> bowl) and <strong>0 false positives</strong> on restaurant menus, receipts, laptops, kitchen counters, people, or documents. <code>Q4_K_M</code> had 7 raw-valid false positives (2.33% FFR).</li>
  <li><strong>Structural validity:</strong> JSON syntax and bucket consistency were <strong>100.0% (768/768)</strong> across every run. The only raw Contract v2 misses (2/768 BF16, 4/768 Q4, 2/768 Q5) were duplicate component names emitted on crowded 6&ndash;12 item cafeteria trays (e.g., two piles of <code>cherry tomatoes</code>), deterministically resolved to <strong>100.0%</strong> by <code>canonicalize_v2_prediction()</code> at the app boundary.</li>
  <li><strong>Exact-string F1 conservatism:</strong> Top component mismatches cluster in visually similar leafy greens (<code>arugula</code> &harr; <code>spinach</code> &harr; <code>mixed greens</code> &harr; <code>kale</code>, &lt;5&nbsp;kcal difference) and exact-string synonyms&mdash;for example, on dish <code>n5k-dish_1557862783</code>, the model predicted <code>beef: 118g</code> for ground truth <code>steak: 118g</code> (exact to the single gram), yet strict string matching scored 0&nbsp;TP / 1&nbsp;FP / 1&nbsp;FN.</li>
</ul>

<div class="callout">
  <strong>Safety Notice &amp; Scope Boundaries:</strong> FoodMini-2B v2 is <strong>not a medical device</strong> and must not be used for insulin dosing, allergen assurance, or clinical nutrition therapy. By design, it suppresses invisible-seasoning hallucination (0.00% hidden-seasoning rate); visible-component USDA totals may underestimate dishes cooked in unseen oil or butter. All training and testing data are commercial-clean (Apache-2.0 / CC BY&nbsp;4.0 / US Public Domain / CC-PD), but current food evaluation centers on Nutrition5k overhead cafeteria dishes; commercial-clean global and Indian multi-dish benchmarks are explicit v3 work.
</div>

<h2>6. Reproducibility, Released Artifacts &amp; Conclusion</h2>
<p>
  The entire v2.0 + v2.1 research program (data hydration, baselines, 20-example smoke, 2-epoch projector-LoRA SFT, 300-step + 400-step GRPO RLVR, <code>imatrix</code> GGUF export, and 768-image multi-runtime evaluations) required <strong>~65&ndash;70 Colab Compute Units (~$7&ndash;$10 USD)</strong>. All weights, SHA-256 manifests, and end-to-end Colab notebooks are openly released under Apache-2.0.
</p>

<table class="sha-table">
  <caption><strong>Table 3.</strong> Publicly released v2.1 GGUF artifacts on Hugging Face (<code>AKMESSI/FoodMini-2B-v2-GGUF</code>) with verified SHA-256 checksums.</caption>
  <thead>
    <tr><th>Artifact</th><th>Role</th><th>SHA-256</th></tr>
  </thead>
  <tbody>
    <tr><td>FoodMini-2B-v2-Q4_K_M.gguf</td><td>Default mobile (~1.3 GB, F1 0.631)</td><td>5aedd7031bf1ad86d858ec928a38a0e248d52e87e631d950449fd5b3dfae48b8</td></tr>
    <tr><td>FoodMini-2B-v2-Q5_K_M.gguf</td><td>High-acc mobile (~1.5 GB, 63.0 kcal)</td><td>3e8e1cbb79eebec5b6cb1ce2869c2e622be60ced844cc9e51cffbdb30128e700</td></tr>
    <tr><td>FoodMini-2B-v2-mmproj-F16.gguf</td><td>Required vision projector (~0.67 GB)</td><td>0d659565d4f0e9c05e193d6a89d52884e52d1f2908a6689a8de004a1fdd54d9a</td></tr>
    <tr><td>FoodMini-2B-v2-Q8_0.gguf</td><td>Desktop reference (~2.1 GB)</td><td>b1f74ed96d7e45b9fe49e33e8b0a5f053f186f8f17b8ceb84d9e4f191af16c57</td></tr>
    <tr><td>FoodMini-2B-v2-BF16.gguf</td><td>Full-precision GGUF (~4.0 GB)</td><td>7bb6a04436afa0458475342f3d1668c7d1100b9c75943835bc63084eff73a619</td></tr>
    <tr><td>foodmini_v2_imatrix.dat</td><td>Domain calibration imatrix</td><td>b6c8832c1ef3daad942eba439c70544dc72e744053cf9b3e3ee5cbd1bd1bc1ed</td></tr>
  </tbody>
</table>

<h2>References</h2>
<div class="refs">
  <p>[1] Q. Thames, A. Karpur, W. Norris, F. Xia, L. Panait, T. Weyand, and J. Sim. <em>Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food.</em> In Proc. IEEE/CVF CVPR, 2021.</p>
  <p>[2] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, M. Zhang, Y. K. Li, Y. Wu, and D. Guo. <em>DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.</em> arXiv:2402.03300, 2024.</p>
  <p>[3] Q. Yu et al. <em>DAPO: An Open-Source LLM Reinforcement Learning System at Scale.</em> arXiv:2503.14476, 2025.</p>
  <p>[4] A. N. Angelopoulos and S. Bates. <em>A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.</em> Foundations and Trends in Machine Learning, 2023.</p>
  <p>[5] Qwen Team. <em>Qwen3.5 Technical Report &amp; Open Multimodal Weights (Qwen/Qwen3.5-2B, Apache-2.0).</em> Hugging Face, 2026.</p>
  <p>[6] U.S. Department of Agriculture, Agricultural Research Service. <em>FoodData Central: Foundation Foods, SR Legacy, and FNDDS.</em> Public Domain Reference Tables, 2018&ndash;2026.</p>
</div>

</body>
</html>
"""


def main() -> int:
    html = build_html()
    HTML_PATH.write_text(html, encoding="utf-8")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(HTML_PATH.resolve().as_uri(), wait_until="networkidle")
        page.pdf(
            path=str(PDF_PATH),
            format="A4",
            print_background=True,
            display_header_footer=False,
            prefer_css_page_size=True,
        )
        browser.close()
    print(f"Built {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

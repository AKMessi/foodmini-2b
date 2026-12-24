#!/usr/bin/env python3
"""Render a 1080p 30fps Apple/Linear-grade launch video for FoodMini-2B v2 with procedural audio."""

from __future__ import annotations

import base64
import math
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "launch_video"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HTML_PATH = OUT_DIR / "scene.html"
AUDIO_PATH = OUT_DIR / "audio.wav"
MP4_PATH = OUT_DIR / "FoodMini-2B-v2-Launch.mp4"

FPS = 30
DURATION = 38.0
TOTAL_FRAMES = int(FPS * DURATION)


def _img_data_uri(path: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def build_audio(path: Path, duration: float, sr: int = 48000) -> None:
    """Synthesize a clean, minimal hardware-lab ambient pad + soft scene transition chimes."""
    n = int(duration * sr)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float64)

    # Warm minimal harmonic pad (D2, A2, F3, A3, E4 -> calm modern scientific aesthetic)
    freqs = [73.42, 110.0, 146.83, 174.61, 220.0, 329.63]
    amps = [0.22, 0.14, 0.11, 0.08, 0.06, 0.035]
    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    for idx, (f, a) in enumerate(zip(freqs, amps, strict=True)):
        lfo = 0.82 + 0.18 * np.sin(2 * np.pi * (0.11 + 0.03 * idx) * t + idx)
        detune = 0.25 if idx % 2 == 0 else -0.25
        pad_l += a * lfo * np.sin(2 * np.pi * f * t + idx * 0.7)
        pad_r += a * lfo * np.sin(2 * np.pi * (f + detune) * t + idx * 1.1)

    # Gentle low-pass-like warmth via subtle pulse envelope at 120 BPM (0.5s eighth-note feel)
    pulse = 0.90 + 0.10 * np.sin(2 * np.pi * 1.0 * t - np.pi / 2)
    pad_l *= pulse
    pad_r *= pulse

    # Soft crystalline transition chimes on each scene cut
    chime_times = [
        (0.2, 587.33, 0.12),   # D5 cold open
        (3.1, 880.00, 0.11),   # A5 title reveal
        (5.6, 293.66, 0.13),   # D4 v0.1 autopsy
        (11.6, 523.25, 0.12),  # C5 live demo
        (14.8, 659.25, 0.09),  # E5 USDA lock
        (19.6, 587.33, 0.12),  # D5 benchmarks
        (27.6, 659.25, 0.12),  # E5 speed & parity
        (33.6, 880.00, 0.13),  # A5 outro
    ]
    for ct, cf, ca in chime_times:
        i0 = int(ct * sr)
        dur_c = int(1.6 * sr)
        i1 = min(n, i0 + dur_c)
        if i1 <= i0:
            continue
        tc = np.arange(i1 - i0, dtype=np.float64) / sr
        env = np.minimum(1.0, tc / 0.015) * np.exp(-3.4 * tc)
        sig = ca * env * (0.75 * np.sin(2 * np.pi * cf * tc) + 0.25 * np.sin(2 * np.pi * 2.0 * cf * tc))
        pad_l[i0:i1] += sig * 0.95
        pad_r[i0:i1] += sig * 1.05

    # Soft tactile ticks when metrics land
    for tt in [6.3, 6.8, 7.3, 7.8, 20.5, 21.3, 22.1, 22.9, 28.4, 29.0]:
        i0 = int(tt * sr)
        dur_t = int(0.06 * sr)
        i1 = min(n, i0 + dur_t)
        if i1 <= i0:
            continue
        tc = np.arange(i1 - i0, dtype=np.float64) / sr
        tick = 0.055 * np.exp(-95.0 * tc) * np.sin(2 * np.pi * 1400.0 * tc)
        pad_l[i0:i1] += tick
        pad_r[i0:i1] += tick

    # Master fade in/out + gentle normalization
    fade_in = np.minimum(1.0, t / 0.9)
    fade_out = np.minimum(1.0, np.maximum(0.0, (duration - t) / 1.8))
    env_master = fade_in * fade_out
    stereo = np.stack([pad_l * env_master, pad_r * env_master], axis=1)
    peak = np.max(np.abs(stereo))
    if peak > 0:
        stereo = stereo / peak * 0.42  # Clean, never harsh on X/LinkedIn
    pcm = np.int16(np.clip(stereo, -1.0, 1.0) * 32767)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def build_html() -> str:
    dish_uri = _img_data_uri(ROOT / "data/smoke/images/food_n5k_1557853429.png")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1920px;
    height: 1080px;
    overflow: hidden;
    background: #07090E;
    color: #F8FAFC;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .stage {{
    position: relative;
    width: 1920px;
    height: 1080px;
    overflow: hidden;
    background:
      radial-gradient(900px 600px at 18% 15%, rgba(16, 185, 129, 0.09), transparent 70%),
      radial-gradient(950px 650px at 85% 85%, rgba(56, 189, 248, 0.08), transparent 70%),
      #07090E;
  }}
  .grid-bg {{
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(rgba(255,255,255,0.028) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,0.028) 1px, transparent 1px);
    background-size: 64px 64px;
    pointer-events: none;
  }}
  .topbar {{
    position: absolute;
    top: 38px;
    left: 72px;
    right: 72px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "Consolas", "SFMono-Regular", monospace;
    font-size: 19px;
    color: #94A3B8;
    letter-spacing: 0.04em;
    z-index: 20;
  }}
  .topbar .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #10B981;
    margin-right: 10px;
    box-shadow: 0 0 12px #10B981;
  }}
  .progress-track {{
    position: absolute;
    bottom: 0;
    left: 0;
    right: 0;
    height: 5px;
    background: rgba(255,255,255,0.08);
    z-index: 30;
  }}
  .progress-fill {{
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #10B981, #38BDF8);
  }}
  .scene {{
    position: absolute;
    inset: 0;
    padding: 112px 84px 72px 84px;
    opacity: 0;
    pointer-events: none;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .mono {{ font-family: "Consolas", "SFMono-Regular", "Menlo", monospace; }}
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 9px 20px;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.14);
    background: rgba(255,255,255,0.04);
    font-size: 20px;
    color: #CBD5E1;
    font-weight: 600;
  }}
  .pill.green {{
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.10);
    color: #6EE7B7;
  }}
  .pill.red {{
    border-color: rgba(239, 68, 68, 0.45);
    background: rgba(239, 68, 68, 0.10);
    color: #FCA5A5;
  }}
  .pill.amber {{
    border-color: rgba(245, 158, 11, 0.45);
    background: rgba(245, 158, 11, 0.10);
    color: #FCD34D;
  }}
  .pill.blue {{
    border-color: rgba(56, 189, 248, 0.45);
    background: rgba(56, 189, 248, 0.10);
    color: #7DD3FC;
  }}

  /* Scene 1 */
  #s1 {{ align-items: center; text-align: center; }}
  .hook-old {{
    font-size: 54px;
    font-weight: 600;
    color: #94A3B8;
    position: relative;
    display: inline-block;
    margin-bottom: 24px;
  }}
  .strike-line {{
    position: absolute;
    left: -12px;
    top: 52%;
    height: 5px;
    width: 0%;
    background: #EF4444;
    border-radius: 3px;
  }}
  .hook-new {{
    font-size: 56px;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 54px;
    letter-spacing: -0.02em;
  }}
  .hero-title {{
    font-size: 122px;
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.02;
    background: linear-gradient(180deg, #FFFFFF 20%, #94A3B8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 26px;
  }}
  .hero-sub {{
    font-size: 32px;
    color: #CBD5E1;
    max-width: 1220px;
    line-height: 1.4;
    margin-bottom: 36px;
  }}
  .badge-row {{ display: flex; gap: 16px; justify-content: center; flex-wrap: wrap; }}

  /* Scene 2 */
  .section-kicker {{
    font-size: 20px;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    font-weight: 700;
    margin-bottom: 14px;
  }}
  .section-h {{
    font-size: 62px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.1;
    margin-bottom: 42px;
  }}
  .card-grid-4 {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 26px;
  }}
  .fail-card {{
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(239, 68, 68, 0.30);
    border-radius: 22px;
    padding: 36px 30px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .fail-num {{
    font-size: 64px;
    font-weight: 800;
    color: #F87171;
    letter-spacing: -0.03em;
    line-height: 1;
  }}
  .fail-label {{ font-size: 24px; font-weight: 700; color: #F1F5F9; }}
  .fail-desc {{ font-size: 20px; color: #94A3B8; line-height: 1.4; }}

  /* Scene 3: Live Pipeline */
  .demo-grid {{
    display: grid;
    grid-template-columns: 440px 1fr 520px;
    gap: 28px;
    align-items: stretch;
  }}
  .panel {{
    background: rgba(15, 23, 42, 0.76);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 22px;
    padding: 26px;
    display: flex;
    flex-direction: column;
  }}
  .panel-title {{
    font-size: 18px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    color: #94A3B8;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .dish-wrap {{
    position: relative;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.12);
    height: 360px;
    background: #000;
  }}
  .dish-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
  }}
  .scan-bar {{
    position: absolute;
    left: 0;
    right: 0;
    height: 4px;
    background: #10B981;
    box-shadow: 0 0 24px 6px rgba(16, 185, 129, 0.65);
    top: 0%;
  }}
  .code-box {{
    background: #05070B;
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 14px;
    padding: 22px;
    font-size: 21px;
    line-height: 1.52;
    color: #E2E8F0;
    white-space: pre;
    flex: 1;
    overflow: hidden;
  }}
  .usda-row {{
    background: rgba(16, 185, 129, 0.08);
    border: 1px solid rgba(16, 185, 129, 0.28);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
  }}
  .usda-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
  }}
  .usda-name {{ font-size: 23px; font-weight: 700; color: #F8FAFC; }}
  .usda-fdc {{ font-size: 16px; color: #34D399; font-weight: 700; }}
  .usda-sub {{ font-size: 18px; color: #CBD5E1; display: flex; justify-content: space-between; }}
  .totals-card {{
    margin-top: auto;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(56, 189, 248, 0.14));
    border: 1px solid rgba(16, 185, 129, 0.45);
    border-radius: 16px;
    padding: 20px 22px;
  }}
  .totals-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 10px;
  }}
  .tot-v {{ font-size: 28px; font-weight: 800; color: #FFFFFF; }}
  .tot-k {{ font-size: 15px; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; }}

  /* Scene 4: Benchmarks */
  .bench-grid {{
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 32px;
  }}
  .bar-group {{ margin-bottom: 22px; }}
  .bar-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 22px;
    margin-bottom: 8px;
    font-weight: 600;
  }}
  .bar-track {{
    height: 36px;
    border-radius: 10px;
    background: rgba(255,255,255,0.06);
    position: relative;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 10px;
    width: 0%;
  }}
  .ref-line {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 3px;
    background: #F59E0B;
    z-index: 5;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
  }}
  .kpi-box {{
    background: rgba(15, 23, 42, 0.80);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 20px;
    padding: 28px 26px;
  }}
  .kpi-big {{
    font-size: 56px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.05;
    margin-bottom: 8px;
  }}
  .kpi-title {{ font-size: 22px; font-weight: 700; color: #E2E8F0; margin-bottom: 6px; }}
  .kpi-sub {{ font-size: 18px; color: #94A3B8; line-height: 1.35; }}

  /* Scene 5: Parity & Honest Science */
  .parity-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 24px;
    margin-bottom: 34px;
  }}
  .parity-card {{
    background: rgba(15, 23, 42, 0.82);
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 22px;
    padding: 32px 28px;
  }}
  .honest-banner {{
    background: rgba(245, 158, 11, 0.09);
    border: 1px solid rgba(245, 158, 11, 0.38);
    border-radius: 20px;
    padding: 28px 34px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 32px;
  }}

  /* Scene 6: Outro */
  #s6 {{ align-items: center; text-align: center; }}
  .link-stack {{
    display: flex;
    flex-direction: column;
    gap: 18px;
    margin-top: 34px;
    width: 1120px;
  }}
  .link-card {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: rgba(15, 23, 42, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.26);
    border-radius: 16px;
    padding: 20px 32px;
    font-size: 25px;
  }}
  .link-tag {{ font-weight: 700; color: #6EE7B7; text-transform: uppercase; letter-spacing: 0.08em; font-size: 18px; }}
  .link-url {{ color: #F8FAFC; font-weight: 600; }}
</style>
</head>
<body>
<div class="stage">
  <div class="grid-bg"></div>
  <div class="topbar">
    <div><span class="dot"></span>FOODMINI-2B v2 &middot; ON-DEVICE MULTIMODAL SYSTEM</div>
    <div id="scene-badge">01 / OVERVIEW</div>
  </div>

  <!-- SCENE 1: HOOK (0.0 - 5.5s) -->
  <section id="s1" class="scene">
    <div id="s1-old" class="hook-old">
      Most 2B food models hallucinate calories.
      <div id="s1-strike" class="strike-line"></div>
    </div>
    <div id="s1-new" class="hook-new">So we stopped asking the model to predict them.</div>
    <div id="s1-hero" class="hero-title">FoodMini-2B v2</div>
    <div id="s1-sub" class="hero-sub">Decoupled Contract Post-Training, Verifiable USDA-in-the-Loop RLVR, and Split Conformal Calibration on <code>Qwen3.5-2B</code>.</div>
    <div id="s1-badges" class="badge-row">
      <span class="pill green">1.3 GB Q4_K_M GGUF</span>
      <span class="pill blue">Apache-2.0 Open Weights</span>
      <span class="pill amber">Trained for ~$10 Total</span>
      <span class="pill">DOI: 10.83249/pydw-1j71</span>
    </div>
  </section>

  <!-- SCENE 2: v0.1 AUTOPSY (5.5 - 11.5s) -->
  <section id="s2" class="scene">
    <div class="section-kicker" style="color:#F87171;">01 &middot; The Problem We Had To Solve</div>
    <div class="section-h">Our v0.1 prototype failed in four brutal ways.</div>
    <div class="card-grid-4">
      <div class="fail-card" id="fc1">
        <div class="fail-num mono">10.8%</div>
        <div class="fail-label">Strict Schema Validity</div>
        <div class="fail-desc">89.7% catastrophic output rate from training/inference contract mismatch.</div>
      </div>
      <div class="fail-card" id="fc2">
        <div class="fail-num mono">109g&times;108</div>
        <div class="fail-label">Numeric Mode Collapse</div>
        <div class="fail-desc">Model guessed 109g or 100g repeatedly &mdash; 552% portion MAPE.</div>
      </div>
      <div class="fail-card" id="fc3">
        <div class="fail-num mono">188.1 kcal</div>
        <div class="fail-label">Broken DB Grounding</div>
        <div class="fail-desc">Exact name matching linked only 27.0% of items to USDA FDC.</div>
      </div>
      <div class="fail-card" id="fc4">
        <div class="fail-num mono">35.6%</div>
        <div class="fail-label">GGUF Parity Collapse</div>
        <div class="fail-desc">Unexplained BF16 vs GGUF drift made mobile deployment untrustworthy.</div>
      </div>
    </div>
  </section>

  <!-- SCENE 3: LIVE ARCHITECTURE DEMO (11.5 - 19.5s) -->
  <section id="s3" class="scene">
    <div class="section-kicker" style="color:#34D399;">02 &middot; Architecture: Contract v2 Decoupling</div>
    <div class="section-h" style="font-size:50px; margin-bottom:26px;">The 2B VLM handles vision. The deterministic DB handles nutrition.</div>
    <div class="demo-grid">
      <div class="panel">
        <div class="panel-title"><span>Input Plate</span><span class="mono" style="color:#6EE7B7;">Nutrition5k RGB</span></div>
        <div class="dish-wrap">
          <img src="{dish_uri}" alt="Nutrition5k overhead dish" />
          <div id="scan-bar" class="scan-bar"></div>
        </div>
        <div style="margin-top:18px; font-size:19px; color:#CBD5E1; line-height:1.45;">
          <strong>Full-BF16 LoRA</strong> on LM + <code>visual.merger</code> + top-4 ViT blocks.<br/>
          <strong>2.5&times; numeric loss</strong> + 400-step <strong>GRPO/DAPO</strong> with live USDA rewards.
        </div>
      </div>

      <div class="panel">
        <div class="panel-title"><span>2B VLM &rarr; Contract v2 JSON</span><span class="mono" style="color:#7DD3FC;">Q4_K_M &middot; 0.35s</span></div>
        <div id="json-stream" class="code-box mono"></div>
      </div>

      <div class="panel">
        <div class="panel-title"><span>Deterministic App Layer</span><span class="mono" style="color:#FCD34D;">13,545 USDA FDC</span></div>
        <div id="u1" class="usda-row">
          <div class="usda-top"><span class="usda-name">eggs (126g)</span><span class="usda-fdc mono">FDC #172186</span></div>
          <div class="usda-sub"><span>180.2 kcal &middot; 15.8g P</span><span class="mono" style="color:#7DD3FC;">90% CI [88, 164g]</span></div>
        </div>
        <div id="u2" class="usda-row">
          <div class="usda-top"><span class="usda-name">yam (93g)</span><span class="usda-fdc mono">FDC #2709697</span></div>
          <div class="usda-sub"><span>107.0 kcal &middot; 15.9g C</span><span class="mono" style="color:#7DD3FC;">90% CI [65, 121g]</span></div>
        </div>
        <div id="u3" class="usda-row">
          <div class="usda-top"><span class="usda-name">strawberries (57g)</span><span class="usda-fdc mono">FDC #2346409</span></div>
          <div class="usda-sub"><span>20.7 kcal &middot; 4.5g C</span><span class="mono" style="color:#7DD3FC;">90% CI [40, 74g]</span></div>
        </div>
        <div id="u-tot" class="totals-card">
          <div style="display:flex; justify-content:space-between; font-size:17px; color:#6EE7B7; font-weight:700;">
            <span>AUDITED USDA TOTALS (100% LINKED)</span>
            <span class="mono">GT: 330 kcal / 17.6g P</span>
          </div>
          <div class="totals-row mono">
            <div><div class="tot-v">308</div><div class="tot-k">kcal</div></div>
            <div><div class="tot-v">17.6g</div><div class="tot-k">protein</div></div>
            <div><div class="tot-v">21.3g</div><div class="tot-k">carbs</div></div>
            <div><div class="tot-v">16.3g</div><div class="tot-k">fat</div></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- SCENE 4: UNTOUCHED 768-IMAGE BENCHMARKS (19.5 - 27.5s) -->
  <section id="s4" class="scene">
    <div class="section-kicker" style="color:#38BDF8;">03 &middot; Untouched Benchmark Results (n = 768: 468 Food + 300 Hard Non-Food)</div>
    <div class="section-h" style="font-size:52px; margin-bottom:28px;">3&times; lower calorie error. 44% better than constant mass baselines.</div>
    <div class="bench-grid">
      <div class="panel">
        <div class="panel-title"><span>End-to-End DB Calorie MAE (kcal &darr;)</span><span class="mono" style="color:#FCD34D;">Yellow line: Nutrition5k CVPR'21 RGB (~70.6)</span></div>
        <div class="bar-group">
          <div class="bar-meta"><span>FoodMini v0.1 (v1 schema)</span><span class="mono" style="color:#F87171;">188.1 kcal</span></div>
          <div class="bar-track"><div id="b1" class="bar-fill" style="background:#EF4444;"></div><div class="ref-line" style="left:35.3%;"></div></div>
        </div>
        <div class="bar-group">
          <div class="bar-meta"><span>FoodMini v2.1 Merged BF16</span><span class="mono" style="color:#34D399;">61.9 kcal</span></div>
          <div class="bar-track"><div id="b2" class="bar-fill" style="background:#10B981;"></div><div class="ref-line" style="left:35.3%;"></div></div>
        </div>
        <div class="bar-group">
          <div class="bar-meta"><span>FoodMini v2.1 Q5_K_M (+imatrix, 1.5 GB)</span><span class="mono" style="color:#38BDF8;">63.0 kcal</span></div>
          <div class="bar-track"><div id="b3" class="bar-fill" style="background:#0EA5E9;"></div><div class="ref-line" style="left:35.3%;"></div></div>
        </div>
        <div class="bar-group" style="margin-bottom:0;">
          <div class="bar-meta"><span>FoodMini v2.1 Q4_K_M (+imatrix, 1.3 GB)</span><span class="mono" style="color:#2DD4BF;">64.2 kcal</span></div>
          <div class="bar-track"><div id="b4" class="bar-fill" style="background:#14B8A6;"></div><div class="ref-line" style="left:35.3%;"></div></div>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-box" id="k1">
          <div class="kpi-big mono" style="color:#34D399;">16.5g</div>
          <div class="kpi-title">Visible Mass MAE</div>
          <div class="kpi-sub">vs 29.8g per-name median &amp; 44.9g global median. Mode collapse cured (126 unique vals).</div>
        </div>
        <div class="kpi-box" id="k2">
          <div class="kpi-big mono" style="color:#38BDF8;">99.0%</div>
          <div class="kpi-title">Balanced Accuracy</div>
          <div class="kpi-sub">1.67% false-food rate on 300 hard negatives. 0% FPs on menus, receipts &amp; laptops.</div>
        </div>
        <div class="kpi-box" id="k3">
          <div class="kpi-big mono" style="color:#FCD34D;">99.5%</div>
          <div class="kpi-title">USDA DB Coverage</div>
          <div class="kpi-sub">Up from 27.0% after fixing 4 subtle linker bugs (including <code>"raw"</code> in <code>"strawberries"</code>).</div>
        </div>
        <div class="kpi-box" id="k4">
          <div class="kpi-big mono" style="color:#A7F3D0;">90.4%</div>
          <div class="kpi-title">Conformal 90% Coverage</div>
          <div class="kpi-sub">Disjoint Layer 3 calibration hits nominal 90% on BF16 (90.4%) &amp; Q4_K_M (89.7%).</div>
        </div>
      </div>
    </div>
  </section>

  <!-- SCENE 5: QUANT PARITY & HONEST SCIENCE (27.5 - 33.5s) -->
  <section id="s5" class="scene">
    <div class="section-kicker" style="color:#34D399;">04 &middot; On-Device Quantization Parity &amp; Honest Science</div>
    <div class="section-h" style="font-size:52px; margin-bottom:32px;">1.3 GB Q4_K_M matches BF16 &mdash; and runs 7.6&times; faster.</div>
    <div class="parity-row">
      <div class="parity-card" id="p1">
        <div class="kpi-big mono" style="color:#34D399;">0.35s</div>
        <div class="kpi-title">Mean Latency (0.68s p95)</div>
        <div class="kpi-sub">A100 CUDA (0.61s / 1.32s on L4) via <code>llama-server</code>.</div>
      </div>
      <div class="parity-card" id="p2">
        <div class="kpi-big mono" style="color:#38BDF8;">0 / 768</div>
        <div class="kpi-title">Soak Test Crashes</div>
        <div class="kpi-sub">100.0% JSON validity across 768 consecutive images.</div>
      </div>
      <div class="parity-card" id="p3">
        <div class="kpi-big mono" style="color:#6EE7B7;">99.6%</div>
        <div class="kpi-title">BF16 &harr; Q4 Binary Parity</div>
        <div class="kpi-sub">76.9% Q5 component parity (2&times; v0.1); Q4 beats BF16 on F1 (0.631).</div>
      </div>
      <div class="parity-card" id="p4">
        <div class="kpi-big mono" style="color:#FCD34D;">~$10</div>
        <div class="kpi-title">Total Compute Cost</div>
        <div class="kpi-sub">~65&ndash;70 Colab CUs end-to-end. 100% commercial-clean licenses.</div>
      </div>
    </div>
    <div class="honest-banner" id="honest">
      <div>
        <div style="font-size:21px; font-weight:800; color:#FCD34D; letter-spacing:0.06em; text-transform:uppercase; margin-bottom:6px;">Honest Negative Result Published In The Paper</div>
        <div style="font-size:24px; color:#F8FAFC; line-height:1.38;">Passing a single scalar LiDAR dish volume in text gave <strong>34.65g vs 34.67g</strong> plate MAE &mdash; virtually zero lift over RGB. True 3D gains need per-component depth fusion.</div>
      </div>
      <div class="pill amber mono" style="white-space:nowrap;">Zero Hype &middot; Not A Medical Device</div>
    </div>
  </section>

  <!-- SCENE 6: OUTRO (33.5 - 38.0s) -->
  <section id="s6" class="scene">
    <div class="hero-title" style="font-size:108px; margin-bottom:14px;">FoodMini-2B v2</div>
    <div style="font-size:30px; color:#94A3B8; margin-bottom:8px;">Open Weights &middot; Reproducible Pipeline &middot; Peer-Ready Technical Report</div>
    <div class="link-stack">
      <div class="link-card" id="l1"><span class="link-tag">Hugging Face (GGUF)</span><span class="link-url mono">huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF</span></div>
      <div class="link-card" id="l2"><span class="link-tag">alphaXiv Paper &middot; DOI</span><span class="link-url mono">alphaxiv.org/abs/2612.foodmini &middot; 10.83249/pydw-1j71</span></div>
      <div class="link-card" id="l3"><span class="link-tag">GitHub (Apache-2.0)</span><span class="link-url mono">github.com/AKMessi/foodmini-2b</span></div>
    </div>
    <div style="margin-top:34px; font-size:22px; color:#64748B; letter-spacing:0.08em; text-transform:uppercase;">Aaryan Kakad &middot; December 2026</div>
  </section>

  <div class="progress-track"><div id="prog" class="progress-fill"></div></div>
</div>

<script>
const JSON_FULL = `{{
  "is_food": true,
  "ambiguity": "clear",
  "foods": [
    {{
      "name": "eggs",
      "mass_bucket": "121-250g",
      "estimated_mass_g": 126
    }},
    {{
      "name": "yam",
      "mass_bucket": "61-120g",
      "estimated_mass_g": 93
    }},
    {{
      "name": "strawberries",
      "mass_bucket": "31-60g",
      "estimated_mass_g": 57
    }}
  ]
}}`;

function clamp(v, a, b) {{ return Math.max(a, Math.min(b, v)); }}
function easeOutCubic(x) {{ return 1 - Math.pow(1 - clamp(x, 0, 1), 3); }}
function easeInOut(x) {{ x = clamp(x, 0, 1); return x < 0.5 ? 2*x*x : 1 - Math.pow(-2*x+2, 2)/2; }}

function sceneAlpha(t, t0, t1, fade=0.42) {{
  if (t < t0 || t > t1) return 0;
  const aIn = easeOutCubic((t - t0) / fade);
  const aOut = (t1 >= 37.9) ? 1.0 : easeOutCubic((t1 - t) / fade);
  return Math.min(aIn, aOut);
}}

function reveal(el, p, dy=26) {{
  const e = easeOutCubic(p);
  el.style.opacity = e;
  el.style.transform = `translateY(${{(1 - e) * dy}}px)`;
}}

window.renderAt = function(t) {{
  document.getElementById('prog').style.width = `${{clamp(t / {DURATION}, 0, 1) * 100}}%`;

  const scenes = [
    ['s1', 0.0, 5.5, '01 / LAUNCH'],
    ['s2', 5.5, 11.5, '02 / v0.1 AUTOPSY'],
    ['s3', 11.5, 19.5, '03 / CONTRACT v2 PIPELINE'],
    ['s4', 19.5, 27.5, '04 / UNTOUCHED BENCHMARKS (n=768)'],
    ['s5', 27.5, 33.5, '05 / PARITY & HONEST SCIENCE'],
    ['s6', 33.5, 38.0, '06 / OPEN RELEASE'],
  ];

  for (const [id, a, b, label] of scenes) {{
    const el = document.getElementById(id);
    const al = sceneAlpha(t, a, b);
    el.style.opacity = al;
    if (t >= a && t < b) document.getElementById('scene-badge').textContent = label;
  }}

  // Scene 1 choreography
  reveal(document.getElementById('s1-old'), (t - 0.15) / 0.55, 18);
  document.getElementById('s1-strike').style.width = `${{easeInOut((t - 1.05) / 0.55) * 104}}%`;
  reveal(document.getElementById('s1-new'), (t - 1.55) / 0.65, 22);
  reveal(document.getElementById('s1-hero'), (t - 2.45) / 0.75, 28);
  reveal(document.getElementById('s1-sub'), (t - 3.05) / 0.65, 18);
  reveal(document.getElementById('s1-badges'), (t - 3.55) / 0.65, 16);

  // Scene 2 choreography
  reveal(document.getElementById('fc1'), (t - 6.0) / 0.55, 28);
  reveal(document.getElementById('fc2'), (t - 6.45) / 0.55, 28);
  reveal(document.getElementById('fc3'), (t - 6.9) / 0.55, 28);
  reveal(document.getElementById('fc4'), (t - 7.35) / 0.55, 28);

  // Scene 3 choreography: scanner + live JSON typing + USDA cards
  const scanP = clamp((t - 11.9) / 2.2, 0, 1);
  document.getElementById('scan-bar').style.top = `${{((scanP * 1.4) % 1) * 100}}%`;
  document.getElementById('scan-bar').style.opacity = (t >= 11.9 && t <= 15.2) ? 0.95 : 0;
  const charCount = Math.floor(easeOutCubic((t - 12.2) / 3.0) * JSON_FULL.length);
  document.getElementById('json-stream').textContent = JSON_FULL.slice(0, charCount);
  reveal(document.getElementById('u1'), (t - 14.3) / 0.5, 20);
  reveal(document.getElementById('u2'), (t - 14.8) / 0.5, 20);
  reveal(document.getElementById('u3'), (t - 15.3) / 0.5, 20);
  reveal(document.getElementById('u-tot'), (t - 15.9) / 0.55, 20);

  // Scene 4 choreography: animated bars + KPI cards
  document.getElementById('b1').style.width = `${{easeOutCubic((t - 20.1) / 0.9) * 94.0}}%`;
  document.getElementById('b2').style.width = `${{easeOutCubic((t - 20.5) / 0.9) * 30.95}}%`;
  document.getElementById('b3').style.width = `${{easeOutCubic((t - 20.9) / 0.9) * 31.5}}%`;
  document.getElementById('b4').style.width = `${{easeOutCubic((t - 21.3) / 0.9) * 32.1}}%`;
  reveal(document.getElementById('k1'), (t - 20.3) / 0.55, 24);
  reveal(document.getElementById('k2'), (t - 20.9) / 0.55, 24);
  reveal(document.getElementById('k3'), (t - 21.5) / 0.55, 24);
  reveal(document.getElementById('k4'), (t - 22.1) / 0.55, 24);

  // Scene 5 choreography
  reveal(document.getElementById('p1'), (t - 28.0) / 0.5, 24);
  reveal(document.getElementById('p2'), (t - 28.4) / 0.5, 24);
  reveal(document.getElementById('p3'), (t - 28.8) / 0.5, 24);
  reveal(document.getElementById('p4'), (t - 29.2) / 0.5, 24);
  reveal(document.getElementById('honest'), (t - 29.9) / 0.65, 22);

  // Scene 6 choreography
  reveal(document.getElementById('l1'), (t - 34.0) / 0.55, 20);
  reveal(document.getElementById('l2'), (t - 34.4) / 0.55, 20);
  reveal(document.getElementById('l3'), (t - 34.8) / 0.55, 20);
}};
window.renderAt(0);
</script>
</body>
</html>
"""


def main() -> int:
    started = time.perf_counter()
    print("[1/3] Synthesizing stereo ambient audio track...", flush=True)
    build_audio(AUDIO_PATH, DURATION)

    print("[2/3] Writing deterministic HTML5 motion timeline...", flush=True)
    HTML_PATH.write_text(build_html(), encoding="utf-8")

    print(f"[3/3] Rendering {TOTAL_FRAMES} frames (1920x1080 @ {FPS}fps) directly into ffmpeg...", flush=True)
    from playwright.sync_api import sync_playwright

    keyframe_times = {
        int(4.4 * FPS): "keyframe_1_hook.png",
        int(9.0 * FPS): "keyframe_2_autopsy.png",
        int(17.5 * FPS): "keyframe_3_demo.png",
        int(24.5 * FPS): "keyframe_4_benchmarks.png",
        int(31.5 * FPS): "keyframe_5_parity.png",
        int(36.2 * FPS): "keyframe_6_outro.png",
    }

    ff_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(AUDIO_PATH),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(MP4_PATH),
    ]
    ff_log = (OUT_DIR / "ffmpeg.log").open("wb")
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=ff_log)
    assert ff.stdin is not None

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(HTML_PATH.resolve().as_uri(), wait_until="networkidle")
        for f_idx in range(TOTAL_FRAMES):
            t = f_idx / FPS
            page.evaluate(f"window.renderAt({t:.4f})")
            jpg = page.screenshot(type="jpeg", quality=94)
            ff.stdin.write(jpg)
            if f_idx in keyframe_times:
                page.screenshot(path=str(OUT_DIR / keyframe_times[f_idx]), type="png")
            if (f_idx + 1) % 100 == 0:
                print(f"  Rendered {f_idx + 1}/{TOTAL_FRAMES} frames ({time.perf_counter() - started:.1f}s)", flush=True)
        browser.close()

    ff.stdin.close()
    rc = ff.wait()
    ff_log.close()
    if rc != 0:
        err = (OUT_DIR / "ffmpeg.log").read_text(encoding="utf-8", errors="ignore")
        raise RuntimeError(f"ffmpeg failed (exit {rc}):\n{err[-1500:]}")
    elapsed = time.perf_counter() - started
    size_mb = MP4_PATH.stat().st_size / (1024 * 1024)
    print(f"DONE! {MP4_PATH} ({size_mb:.2f} MB) rendered in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

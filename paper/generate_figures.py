#!/usr/bin/env python3
"""Generate publication-grade figures for the FoodMini-2B v2 technical report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)


def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    # Panel A: DB Calorie MAE progression vs Nutrition5k CVPR'21 single-RGB reference
    labels = ["v0.1\n(v1 schema)", "v2.0\nBF16", "v2.1\nBF16", "v2.1\nQ5_K_M", "v2.1\nQ4_K_M"]
    cal_mae = [188.12, 62.53, 61.90, 63.04, 64.17]
    colors = ["#b0bec5", "#4c78a8", "#1f4e79", "#2a9d8f", "#38a3a5"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, cal_mae, width=0.58, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.axhline(70.6, color="#c0392b", linestyle="--", linewidth=1.25, label="Nutrition5k CVPR'21 RGB (~70.6 kcal)")
    ax1.axhline(55.0, color="#2e7d32", linestyle=":", linewidth=1.25, label="Stretch Release Target (55.0 kcal)")
    for b, val in zip(bars, cal_mae, strict=True):
        if val < 85:
            ax1.text(b.get_x() + b.get_width() / 2, val - 10.5, f"{val:.1f}", ha="center", va="top", fontsize=8.5, fontweight="bold", color="white")
        else:
            ax1.text(b.get_x() + b.get_width() / 2, val + 3.2, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111111")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("End-to-End DB Calorie MAE (kcal)  ↓")
    ax1.set_title("(a) Database-Grounded Calorie Error (3× Reduction)")
    ax1.set_ylim(0, 212)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Visible Component Mass MAE vs Constant Baselines & Latency/F1
    models = ["Global\nMedian", "Per-Name\nMedian", "v0.1\n(v1)", "v2.1\nBF16", "v2.1\nQ5_K_M", "v2.1\nQ4_K_M"]
    mass_mae = [44.90, 29.78, 45.13, 16.50, 16.65, 16.96]
    m_colors = ["#cfd8dc", "#90a4ae", "#b0bec5", "#1f4e79", "#2a9d8f", "#38a3a5"]
    x2 = np.arange(len(models))
    bars2 = ax2.bar(x2, mass_mae, width=0.58, color=m_colors, edgecolor="#222222", linewidth=0.6)
    ax2.axhline(25.0, color="#2e7d32", linestyle=":", linewidth=1.25, label="Production Gate (<= 25.0 g)")
    for b, val in zip(bars2, mass_mae, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}g", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models, fontsize=8.3)
    ax2.set_ylabel("Visible Component Mass MAE (g)  ↓")
    ax2.set_title("(b) Portion Mass MAE vs. Constant Baselines (-44%)")
    ax2.set_ylim(0, 52)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout(pad=1.3)
    fig.savefig(OUT_DIR / "fig1_accuracy_progression.png", dpi=300)
    fig.savefig(OUT_DIR / "fig1_accuracy_progression.svg")
    plt.close(fig)


def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    # Panel A: Real empirical mass bucket distribution from v2.1 Q4_K_M (n=1,619 predicted items)
    q4_summary = json.loads(
        (ROOT / "artifacts/v2/p6_final_v2_1/q4_imatrix_summary.json").read_text(encoding="utf-8")
    )
    bucket_order = ["1-5g", "6-15g", "16-30g", "31-60g", "61-120g", "121-250g", "251-500g"]
    bcounts = q4_summary["aggregate"]["mode_collapse"]["bucket_counts"]
    vals = [bcounts.get(k, 0) for k in bucket_order]
    pcts = [100.0 * v / sum(vals) for v in vals]
    xb = np.arange(len(bucket_order))
    bars = ax1.bar(xb, pcts, width=0.62, color="#2b6cb0", edgecolor="#222222", linewidth=0.6, label="v2.1 Q4_K_M (126 unique vals, H=2.50 bits)")
    for b, p in zip(bars, pcts, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, p + 0.7, f"{p:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(bucket_order, fontsize=8.0, rotation=18)
    ax1.set_ylabel("Share of Predicted Components (%)")
    ax1.set_title("(a) Cured Mode Collapse: Log-Bucket Distribution (n=1,619)")
    ax1.set_ylim(0, 33)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Conformal 90% Empirical Coverage & Mean Interval Width (v2.0 vs v2.1)
    variants = ["v2.0\nBF16", "v2.0\nQ4_K_M", "v2.1\nBF16", "v2.1\nQ4_K_M", "v2.1\nQ5_K_M"]
    log_cov = [91.29, 89.42, 90.42, 89.71, 88.89]
    mon_cov = [91.71, 90.89, 92.00, 91.75, 91.15]
    widths = [84.9, 81.9, 78.8, 73.5, 72.0]

    xc = np.arange(len(variants))
    ax2.axhspan(88.0, 92.0, color="#c8e6c9", alpha=0.45, label="Target Gate Band [88%, 92%]")
    ax2.axhline(90.0, color="#2e7d32", linestyle="--", linewidth=1.1, label="Nominal 90.0% Target")
    ax2.plot(xc, log_cov, marker="o", linewidth=2.0, markersize=6.5, color="#1f4e79", label="Shifted-Log Conformal")
    ax2.plot(xc, mon_cov, marker="s", linewidth=1.8, markersize=5.8, color="#e67e22", linestyle="-.", label="Mondrian Conformal")
    for idx, (xi, lc, w) in enumerate(zip(xc, log_cov, widths, strict=True)):
        dy = -27 if idx == 0 else -24
        ax2.annotate(f"{lc:.1f}%\n({w:.0f}g)", (xi, lc), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.4, color="#1f4e79", fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72))
    ax2.set_xticks(xc)
    ax2.set_xticklabels(variants, fontsize=8.3)
    ax2.set_ylabel("Empirical 90% Coverage (%)")
    ax2.set_title("(b) Disjoint Split Conformal Calibration & Width Tightening")
    ax2.set_ylim(83.5, 94.5)
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    fig.tight_layout(pad=1.3)
    fig.savefig(OUT_DIR / "fig2_calibration_and_buckets.png", dpi=300)
    fig.savefig(OUT_DIR / "fig2_calibration_and_buckets.svg")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated figures in", OUT_DIR)

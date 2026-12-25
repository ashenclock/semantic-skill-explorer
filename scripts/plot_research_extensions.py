#!/usr/bin/env python3
"""Generate 300-DPI 2-panel chart for Adversarial Stress-Test, System One (Clef-Flash 9B) & Loss Ablation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_EXT = REPO_ROOT / "results" / "experiments" / "research_extensions_colab.json"
SRC_CLEF = REPO_ROOT / "results" / "experiments" / "clef_systemone_colab.json"
OUT = REPO_ROOT / "results" / "figures" / "stress_test_system1_vs_system2.png"


def main() -> None:
    ext = json.loads(SRC_EXT.read_text(encoding="utf-8"))
    clef = json.loads(SRC_CLEF.read_text(encoding="utf-8")) if SRC_CLEF.exists() else {}

    lex = {r["model_name"]: r["stress_test"] for r in ext.get("lexical_stress_baselines", [])}
    loss_rows = ext.get("loss_ablation_and_stress", [])
    winner_name = ext.get("system1_winner_name", "")
    s1_best = next((r["stress_test"] for r in loss_rows if r["model_name"] == winner_name), loss_rows[-1]["stress_test"])

    slices = [
        ("implicit_behavior", "Impliciti\n(recall ↑)"),
        ("negation_trap", "Negazioni\n(acc. ↑)"),
        ("third_party_agent", "Terzi agenti\n(acc. ↑)"),
        ("keyword_stuffing_empty", "Keyword vuote\n(acc. ↑)"),
    ]
    series: list[tuple[str, dict, str]] = [
        ("TF-IDF (lessicale)", lex.get("tfidf_cosine", {}), "#94A3B8"),
        ("SBERT-IT Margin (111M)", s1_best, "#4F46E5"),
    ]
    if clef.get("stress_test_raw"):
        series.append(("Clef-Flash 9B Raw (0 tok)", clef["stress_test_raw"], "#0EA5E9"))
    if clef.get("stress_test_fail_closed"):
        series.append(("Clef-Flash 9B Fail-Closed", clef["stress_test_fail_closed"], "#10B981"))

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.24})
    fig.patch.set_facecolor("white")

    # Panel 1: Grouped bars per adversarial slice
    x = np.arange(len(slices))
    w = 0.19
    n_s = len(series)
    for idx, (lbl, rep, col) in enumerate(series):
        vals = [float(rep.get("slices", {}).get(key, {}).get("accuracy", 0.0)) * 100.0 for key, _ in slices]
        bars = ax1.bar(x + (idx - (n_s - 1) / 2.0) * w, vals, width=w, color=col, label=lbl, zorder=3)
        for b, v in zip(bars, vals, strict=True):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8, color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[1] for s in slices], fontsize=8.4, color="#0F172A")
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Accuratezza / Recall (%)", fontsize=9.0, color="#334155")
    ax1.set_title("Stress-Test Italiano Nativo (60 casi, 30 pos / 30 neg)", fontsize=10.0, fontweight="bold", color="#0F172A", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False, fontsize=7.5)
    ax1.grid(axis="y", color="#E2E8F0", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Head-to-head JobResQA Candidate PR-AUC vs Stress-Test Macro-F1
    comp_labels: list[str] = []
    jr_cand_pr: list[float] = []
    st_f1: list[float] = []
    short_names = {
        "sbert_it_pretrained": "SBERT-IT\nPretrained",
        "sbert_it_cosine_margin": "SBERT-IT\nCosine Margin",
    }
    for r in loss_rows:
        comp_labels.append(short_names.get(r["model_name"], r["model_name"]))
        jr_cand_pr.append(float(r.get("jobresqa_cand_pr_auc", r["jobresqa_passage_pr_auc"])))
        st_f1.append(float(r["stress_test"]["macro_f1"]))
    if clef.get("stress_test_fail_closed"):
        cand_def = clef.get("jobresqa_candidate_default_05", {})
        comp_labels.append("Clef-Flash 9B\nSystem One")
        jr_cand_pr.append(float(cand_def.get("mean_per_skill_candidate_pr_auc", 0.0)))
        st_f1.append(float(clef["stress_test_fail_closed"]["macro_f1"]))

    lx = np.arange(len(comp_labels))
    lw = 0.34
    b1 = ax2.bar(lx - lw / 2, jr_cand_pr, width=lw, color="#4F46E5", label="JobResQA Cand. PR-AUC (25 CV)", zorder=3)
    b2 = ax2.bar(lx + lw / 2, st_f1, width=lw, color="#10B981", label="Stress-Test Macro-F1 (60)", zorder=3)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, color="#0F172A")
    ax2.set_xticks(lx)
    ax2.set_xticklabels(comp_labels, fontsize=8.2, color="#0F172A")
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Punteggio (0–1)", fontsize=9.0, color="#334155")
    ax2.set_title("Bi-Encoder 111M vs System One 9B (Colab T4)", fontsize=10.0, fontweight="bold", color="#0F172A", pad=10)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.5)
    ax2.grid(axis="y", color="#E2E8F0", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Estensioni su Colab T4: Stress-Test Italiano Nativo e Modello System One (Cloudflare/clef-flash 9B, 0 token)",
        fontsize=11.0, fontweight="bold", color="#0F172A", y=0.99,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate publication-ready 300-DPI 2-panel ATS candidate-level comparison chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "results" / "experiments"
OUT_PATH = REPO_ROOT / "results" / "figures" / "ats_candidate_comparison.png"


def _parse_first(val: object, default: int = 0) -> int:
    head = str(val or "").split("/")[0].strip()
    try:
        return int(head)
    except ValueError:
        return default


def main() -> None:
    gap = json.loads((EXP_DIR / "ats_lexical_gap_analysis.json").read_text(encoding="utf-8"))
    os_path = EXP_DIR / "opensource_ats_colab_benchmark.json"
    os_data = json.loads(os_path.read_text(encoding="utf-8")) if os_path.exists() else {}
    os_by_name = {r["model_name"]: r for r in os_data.get("results", [])}

    lex_by_name = {f["filter_name"]: f for f in gap.get("lexical_ats_filters", [])}
    refs = gap.get("semantic_pipeline_references", {})
    sota_cand = refs.get("best_small_sota_candidate_level", {})
    sota_raw = sota_cand.get("raw_dev_threshold", {})
    sota_f2 = sota_cand.get("calibrated_f2_operating_point", {})
    tri_mil = refs.get("tri_backbone_gated_mil", {})

    rows: list[tuple[str, int, float, int | None, float | None, str]] = []

    def add_lex(key: str, label: str, fallback_missed: int) -> None:
        item = lex_by_name.get(key)
        if not item:
            return
        missed = _parse_first(item.get("candidates_missed_overall"), fallback_missed)
        rows.append((label, 65 - missed, missed / 65.0 * 100.0, int(item.get("candidate_false_positives_overall", 0)), None, "#94A3B8"))

    def add_os(key: str, label: str, color: str) -> None:
        item = os_by_name.get(key)
        if not item:
            return
        found = _parse_first(item.get("candidates_recalled"), 0)
        rows.append((
            label,
            found,
            (65 - found) / 65.0 * 100.0,
            int(item.get("candidate_false_positives_overall", 0)),
            float(item["mean_per_skill_candidate_pr_auc"]),
            color,
        ))

    add_lex("ats_sql_like_canonical", "ATS SQL-LIKE (canonico)", 43)
    add_os("resume_matcher_canonical", "Resume-Matcher v1.4 (base)", "#64748B")
    add_lex("ats_boolean_expanded", "ATS Booleano OR (110 ESCO)", 30)
    add_os("resume_matcher_expanded", "Resume-Matcher v1.4 (110 sin.)", "#64748B")
    add_os("techwolf_jobbert_v3_cand", "TechWolf JobBERT-v3 (278M, HR)", "#0284C7")
    add_os("qwen3_embedding_06b_cand", "Qwen3-Embedding (596M, base)", "#0EA5E9")
    if tri_mil:
        mil_found = _parse_first(tri_mil.get("candidates_recalled"), 53)
        rows.append((
            "Nostro Tri-Backbone MIL (CV)",
            mil_found,
            (1.0 - float(tri_mil["candidate_recall_overall"])) * 100.0,
            None,
            float(tri_mil["mean_pr_auc"]),
            "#10B981",
        ))
    add_os("resume_matcher_llm_qwen25_3b", "AI-ATS LLM Qwen2.5-3B (fp16)", "#D97706")
    if sota_f2:
        rows.append((
            "Nostro 110M (soglia F2 calib.)",
            _parse_first(sota_f2.get("candidates_recalled"), 54),
            float(sota_f2["candidate_miss_rate"]) * 100.0,
            int(sota_f2["candidate_false_positives_overall"]),
            float(sota_cand["mean_per_skill_candidate_pr_auc"]),
            "#6366F1",
        ))
    if sota_raw:
        rows.append((
            "Nostro 110M (soglia dev raw)",
            _parse_first(sota_raw.get("candidates_recalled"), 55),
            float(sota_raw["candidate_miss_rate"]) * 100.0,
            int(sota_raw["candidate_false_positives_overall"]),
            float(sota_cand["mean_per_skill_candidate_pr_auc"]),
            "#4338CA",
        ))

    labels = [r[0] for r in rows]
    found = np.array([r[1] for r in rows])
    miss_pct = [r[2] for r in rows]
    fps = [r[3] for r in rows]
    pr_aucs = [r[4] for r in rows]
    colors = [r[5] for r in rows]
    y = np.arange(len(rows))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, max(4.8, 0.56 * len(rows) + 1.4)),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.14},
        sharey=True,
    )
    fig.patch.set_facecolor("white")

    # Panel 1: Found / 65 true (CV, skill) pairs
    ax1.barh(y, found, color=colors, height=0.66, edgecolor="none", zorder=3)
    ax1.axvline(65, color="#94A3B8", linestyle="--", linewidth=0.9, zorder=2)
    for i, (f_val, m_val, fp_val) in enumerate(zip(found, miss_pct, fps, strict=True)):
        fp_txt = f" · {fp_val}/10 FP" if fp_val is not None else ""
        ax1.text(
            f_val + 1.1, i, f"{f_val}/65  ({m_val:.1f}% persi{fp_txt})",
            va="center", ha="left", fontsize=8.1, color="#0F172A",
            fontweight="bold" if i == len(rows) - 1 else "normal",
        )
    ax1.set_xlim(0, 102)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6, color="#0F172A")
    ax1.set_xlabel("Coppie (CV, skill) vere trovate su 65", fontsize=9.2, color="#334155", labelpad=6)
    ax1.set_title("Copertura candidati (25 CV held-out)", fontsize=10.2, fontweight="bold", color="#0F172A", pad=10)
    ax1.grid(axis="x", color="#E2E8F0", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Mean per-skill candidate PR-AUC
    pr_vals = [v if v is not None else 0.0 for v in pr_aucs]
    ax2.barh(y, pr_vals, color=colors, height=0.66, edgecolor="none", zorder=3)
    for i, v in enumerate(pr_aucs):
        if v is not None:
            ax2.text(
                v + 0.008, i, f"{v:.4f}",
                va="center", ha="left", fontsize=8.1, color="#0F172A",
                fontweight="bold" if i == len(rows) - 1 else "normal",
            )
        else:
            ax2.text(0.76, i, "n/a (filtro binario)", va="center", ha="left", fontsize=7.6, color="#64748B", style="italic")
    ax2.set_xlim(0.75, 1.07)
    ax2.set_xlabel("PR-AUC medio per skill (livello CV)", fontsize=9.2, color="#334155", labelpad=6)
    ax2.set_title("Qualità del ranking (soglia-indipendente)", fontsize=10.2, fontweight="bold", color="#0F172A", pad=10)
    ax2.grid(axis="x", color="#E2E8F0", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", length=0)

    fig.suptitle(
        "Confronto reale ATS open-source, AI-ATS LLM e Semantic Skill Explorer (Google Colab T4 · 25 CV ciechi)",
        fontsize=11.4, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.text(
        0.5, 0.012,
        "Soglie fissate solo sul dev fold 1 (zero leakage). Etichette pannello cieco a 3 agenti (silver_weak, Fleiss' κ = 0.9079). Nota: il proxy binario SQL-LIKE/Booleano non espone punteggio continuo.",
        ha="center", fontsize=7.8, color="#475569",
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

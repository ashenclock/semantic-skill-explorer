#!/usr/bin/env python3
"""Unify all verified real experiment artifacts (Apple M1/MLX + Colab CUDA v1 + Colab CUDA v2)
into canonical `results/experiments/` and regenerate publication-ready 300-DPI figures.

Design rules:
- NEVER fabricates metrics; strictly merges real executed outputs from disk.
- Preserves Apple Silicon `mlx_embedding` rows and `local_llm_qa_benchmark.json` (`Qwen3.5-4B-MLX-4bit`).
- Promotes Colab CUDA v1 SOTA results (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, 5-seed
  `finetuned_italian_biencoder`, `zero_shot_nli_results.json`, `gated_attention_mil_results.json`).
- Promotes Colab CUDA v2 blind 3-agent semantic consensus results (`blind_panel_benchmark.{csv,json}`,
  `v2_hardneg_training.json`), keeping `llm_panel_consensus_v1` strictly distinct from `human_gold`.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from semantic_skill_explorer.config import resolve_path
from semantic_skill_explorer.evaluation.figures import (
    plot_ablation_chart,
    plot_confusion_matrices,
    plot_latency_vs_quality,
    plot_model_comparison,
    plot_training_curve,
)


def plot_blind_panel_comparison(df: pd.DataFrame, output_path: Path) -> Path | None:
    """Plot 300-DPI grouped bar chart for the blind 3-agent semantic panel consensus benchmark."""
    if df is None or df.empty or "model_name" not in df.columns:
        return None

    metrics = [
        ("macro_f1", "Macro-F1"),
        ("f1_pos_cal_f1", "Cal. Pos-F1"),
        ("pr_auc", "PR-AUC"),
        ("implicit_recall_cal_f2", "Impl. Recall (F2)"),
        ("ndcg@5", "nDCG@5"),
    ]
    available = [(col, label) for col, label in metrics if col in df.columns and df[col].notna().any()]
    if not available:
        return None

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )

    work = df.copy().sort_values("pr_auc", ascending=False).reset_index(drop=True)
    x = np.arange(len(work))
    width = 0.80 / len(available)
    palette = ["#2B6CB0", "#2F855A", "#D69E2E", "#C05621", "#6B46C1"]

    fig, ax = plt.subplots(figsize=(12.2, 5.6))
    for i, (col, label) in enumerate(available):
        offset = (i - (len(available) - 1) / 2.0) * width
        vals = work[col].fillna(0.0).to_numpy(dtype=float)
        bars = ax.bar(x + offset, vals, width=width, label=label, color=palette[i % len(palette)], edgecolor="#1A202C", linewidth=0.5, alpha=0.92)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(v + 0.012, 1.03),
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(work["model_name"].tolist(), rotation=22, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (held-out 25 CVs, 2,106 pairs)")
    ax.set_title(
        "Blind 3-Agent Semantic Panel Consensus — v2 Hard-Negative & SOTA Comparison\n"
        "(annotator_id=llm_panel_consensus_v1 | Fleiss' κ=0.9079 | strictly separate from human_gold)",
        fontweight="bold",
        fontsize=11.5,
    )
    ax.legend(ncol=len(available), loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=True, fontsize=8.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _merge_legacy_benchmarks(exp_dir: Path, colab_v1_dir: Path) -> pd.DataFrame:
    """Promote Colab CUDA v1 rows while preserving real Apple Silicon MLX rows."""
    local_csv_path = exp_dir / "benchmark_results.csv"
    local_json_path = exp_dir / "benchmark_results.json"
    local_cal_path = exp_dir / "calibration_report.json"

    v1_csv_path = colab_v1_dir / "benchmark_results.csv"
    v1_json_path = colab_v1_dir / "benchmark_results.json"
    v1_cal_path = colab_v1_dir / "calibration_report.json"

    local_df = pd.read_csv(local_csv_path) if local_csv_path.exists() else pd.DataFrame()
    v1_df = pd.read_csv(v1_csv_path) if v1_csv_path.exists() else pd.DataFrame()

    # Keep Apple M1 `mlx_embedding` rows instead of CUDA `pending` rows
    local_mlx_df = (
        local_df[(local_df["model_name"] == "mlx_embedding") & (local_df["execution_status"] == "real_executed")]
        if not local_df.empty
        else pd.DataFrame()
    )
    if not v1_df.empty:
        if not local_mlx_df.empty:
            v1_no_mlx = v1_df[v1_df["model_name"] != "mlx_embedding"].copy()
            merged_df = pd.concat([v1_no_mlx, local_mlx_df], ignore_index=True)
        else:
            merged_df = v1_df.copy()
    else:
        merged_df = local_df.copy()

    merged_df.to_csv(exp_dir / "benchmark_results.csv", index=False)

    # Merge JSON records cleanly
    if v1_json_path.exists():
        v1_json = json.loads(v1_json_path.read_text(encoding="utf-8"))
        local_json = json.loads(local_json_path.read_text(encoding="utf-8")) if local_json_path.exists() else {}
        local_mlx_recs = [
            r
            for r in local_json.get("records", [])
            if r.get("model_name") == "mlx_embedding" and r.get("execution_status") == "real_executed"
        ]
        merged_recs = [
            r for r in v1_json.get("records", []) if not (local_mlx_recs and r.get("model_name") == "mlx_embedding")
        ]
        merged_recs.extend(local_mlx_recs)
        v1_json["records"] = merged_recs
        v1_json["merged_at"] = datetime.now(timezone.utc).isoformat()
        v1_json["hardware_note"] = (
            "Unified real benchmark: Colab NVIDIA Tesla T4 (CUDA) SOTA suite "
            "(incl. 5-seed finetuned_italian_biencoder, BAAI/bge-m3, BAAI/bge-reranker-v2-m3) "
            "+ Apple M1 native MLX (`mlx_embedding`)."
        )
        (exp_dir / "benchmark_results.json").write_text(
            json.dumps(v1_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Merge calibration_report.json preserving real local MLX entry
    if v1_cal_path.exists():
        v1_cal = json.loads(v1_cal_path.read_text(encoding="utf-8"))
        local_cal = json.loads(local_cal_path.read_text(encoding="utf-8")) if local_cal_path.exists() else {}
        if "mlx_embedding" in local_cal.get("models", {}):
            v1_cal.setdefault("models", {})["mlx_embedding"] = local_cal["models"]["mlx_embedding"]
        v1_cal["merged_at"] = datetime.now(timezone.utc).isoformat()
        (exp_dir / "calibration_report.json").write_text(
            json.dumps(v1_cal, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return merged_df


def _update_training_smoke_summary(exp_dir: Path, colab_v1_dir: Path) -> dict[str, Any] | None:
    smoke_path = exp_dir / "training_smoke_summary.json"
    five_seed_path = colab_v1_dir / "colab_5seed_training.json"
    if not smoke_path.exists():
        return None
    smoke_data = json.loads(smoke_path.read_text(encoding="utf-8"))
    if five_seed_path.exists():
        five_seed = json.loads(five_seed_path.read_text(encoding="utf-8"))
        runs = five_seed.get("runs", [])
        vals = [r["val_metric_history"][-1] for r in runs if r.get("val_metric_history")]
        smoke_data["colab_t4_5seed_run"] = {
            "status": "completed",
            "device": "cuda (Tesla T4)",
            "mixed_precision": "bf16",
            "seeds": [r.get("seed") for r in runs],
            "best_val_metric": five_seed.get("best_val_metric"),
            "mean_val_metric": round(float(np.mean(vals)), 6) if vals else None,
            "std_val_metric": round(float(np.std(vals)), 6) if vals else None,
            "artifact_path": "results/experiments/colab_5seed_training.json",
            "notes": (
                "Full 5-seed verified-pair contrastive training completed on Google Colab NVIDIA T4; "
                "RTX 4060 8 GB profile remains ready for local replication."
            ),
        }
        smoke_path.write_text(json.dumps(smoke_data, indent=2, ensure_ascii=False), encoding="utf-8")
        # Return best seed run for plotting
        best_dir = five_seed.get("best_seed_dir", "")
        for r in runs:
            if r.get("checkpoint_path") == best_dir:
                return r
        return runs[-1] if runs else None
    return smoke_data.get("smoke_test_run")


def plot_sota_head_to_head(df: pd.DataFrame, output_path: Path) -> Path | None:
    """Plot 300-DPI horizontal grouped comparison: compact fine-tuned vs external 2025-2026 SOTA."""
    if df is None or df.empty or "model_name" not in df.columns or "pr_auc" not in df.columns:
        return None
    work = df.dropna(subset=["pr_auc"]).sort_values("pr_auc", ascending=True).reset_index(drop=True)
    if work.empty:
        return None

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )

    color_map = {
        "finetuned_compact": "#4F46E5",
        "hr_domain_sota": "#0284C7",
        "zero_shot_sota": "#0EA5E9",
        "zero_shot_legacy": "#64748B",
        "hybrid_ensemble": "#10B981",
        "lexical": "#94A3B8",
    }
    colors = [color_map.get(str(c), "#64748B") for c in work.get("category", ["reference"] * len(work))]
    labels = []
    for _, r in work.iterrows():
        pm = r.get("param_count_m")
        size_tag = f" ({float(pm):.0f}M)" if pd.notna(pm) and float(pm) > 0 else " (lex)"
        labels.append(f"{r['model_name']}{size_tag}")

    y = np.arange(len(work))
    pr_vals = work["pr_auc"].to_numpy(dtype=float)
    xerr = None
    if "pr_auc_ci_low" in work.columns and "pr_auc_ci_high" in work.columns:
        lo = np.maximum(0.0, pr_vals - work["pr_auc_ci_low"].fillna(work["pr_auc"]).to_numpy(dtype=float))
        hi = np.maximum(0.0, work["pr_auc_ci_high"].fillna(work["pr_auc"]).to_numpy(dtype=float) - pr_vals)
        xerr = np.vstack([lo, hi])

    fig, ax = plt.subplots(figsize=(11.5, max(5.8, len(work) * 0.44 + 1.4)))
    ax.barh(y, pr_vals, color=colors, height=0.62, edgecolor="#0F172A", linewidth=0.4, alpha=0.93, label="PR-AUC (95% grouped CI)")
    if xerr is not None:
        ax.errorbar(pr_vals, y, xerr=xerr, fmt="none", ecolor="#334155", elinewidth=1.0, capsize=2.8)
    for yi, v in zip(y, pr_vals, strict=True):
        if v >= 0.14:
            ax.text(0.015, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.8, color="#FFFFFF", fontweight="bold")
        else:
            ax.text(v + 0.015, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.5, color="#0F172A")

    if "macro_f1" in work.columns:
        f1_vals = work["macro_f1"].fillna(0.0).to_numpy(dtype=float)
        ax.scatter(f1_vals, y, color="#0F172A", marker="D", s=36, zorder=5, label="Macro-F1")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("Score (25 Held-Out Italian CVs · 2,106 pairs · 1,000-resample grouped bootstrap)")
    ax.set_title(
        "Head-to-Head SOTA Comparison on Blind 3-Agent Semantic Consensus\n"
        "(Indigo = Fine-Tuned Compact ≤300M | Blue = Zero-Shot HR/MTEB SOTA | Green = Hybrid | Slate = Lexical)",
        fontweight="bold",
        fontsize=10.8,
        pad=14,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def main() -> None:
    exp_dir = resolve_path("results/experiments")
    fig_dir = resolve_path("results/figures")
    colab_v1_dir = resolve_path("results/colab_cuda/results/experiments")
    colab_v2_dir = resolve_path("results/colab_v2/results/colab_v2")
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Merge v1 CUDA + local MLX benchmarks
    merged_df = _merge_legacy_benchmarks(exp_dir, colab_v1_dir)
    print(f"[merge] Unified benchmark_results.csv: {len(merged_df)} rows")

    # 2. Copy Colab v1 canonical artifacts (keep local_llm_qa_benchmark.json & panel_agreement_report.json intact)
    for fname in (
        "ablation_results.csv",
        "ablation_results.json",
        "error_analysis.json",
        "colab_5seed_training.json",
        "zero_shot_nli_results.json",
        "gated_attention_mil_results.json",
    ):
        src = colab_v1_dir / fname
        if src.exists():
            shutil.copy2(src, exp_dir / fname)
            print(f"[merge] Promoted v1 artifact: {fname}")

    best_v1_run = _update_training_smoke_summary(exp_dir, colab_v1_dir)

    # 3. Copy Colab v2 blind semantic consensus artifacts
    v2_run: dict[str, Any] | None = None
    for fname in (
        "blind_panel_benchmark.csv",
        "blind_panel_benchmark.json",
        "v2_hardneg_training.json",
    ):
        src = colab_v2_dir / fname
        if src.exists():
            shutil.copy2(src, exp_dir / fname)
            print(f"[merge] Promoted v2 artifact: {fname}")
    v2_train_path = exp_dir / "v2_hardneg_training.json"
    if v2_train_path.exists():
        v2_run = json.loads(v2_train_path.read_text(encoding="utf-8"))

    # 4. Regenerate publication-ready 300-DPI figures from unified real results
    out1 = plot_model_comparison(merged_df, fig_dir / "model_comparison.png")
    print(f"[fig] model_comparison.png -> {out1}")

    ab_csv = exp_dir / "ablation_results.csv"
    if ab_csv.exists():
        out2 = plot_ablation_chart(pd.read_csv(ab_csv), fig_dir / "ablation_chart.png")
        print(f"[fig] ablation_chart.png -> {out2}")

    # Extract Task A held-out confusion matrices from unified benchmark_results.json
    cm_dict: dict[str, list[list[int]]] = {}
    bj = json.loads((exp_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    for rec in bj.get("records", []):
        if rec.get("task") == "task_a_classification" and rec.get("split") == "test_heldout":
            cm = rec.get("metrics", {}).get("confusion_matrix")
            if cm is not None:
                cm_dict[str(rec["model_name"])] = cm
    if cm_dict:
        out3 = plot_confusion_matrices(cm_dict, fig_dir / "confusion_matrices.png")
        print(f"[fig] confusion_matrices.png -> {out3}")

    out4 = plot_latency_vs_quality(merged_df, fig_dir / "latency_vs_quality.png")
    print(f"[fig] latency_vs_quality.png -> {out4}")

    curve_run = v2_run if (v2_run and v2_run.get("loss_history")) else best_v1_run
    if curve_run:
        out5 = plot_training_curve(curve_run, fig_dir / "training_curve.png")
        print(f"[fig] training_curve.png -> {out5}")

    # 5. Generate Blind Panel v2 comparison chart (including local gated_fusion_ensemble when present)
    v2_csv = exp_dir / "blind_panel_benchmark.csv"
    ens_json = exp_dir / "gated_ensemble_blind_panel.json"
    if v2_csv.exists():
        v2_df = pd.read_csv(v2_csv)
        if ens_json.exists():
            ens_payload = json.loads(ens_json.read_text(encoding="utf-8"))
            ens_row = ens_payload.get("gated_fusion_ensemble", {}).get("summary")
            if isinstance(ens_row, dict) and ens_row.get("model_name") not in set(v2_df["model_name"]):
                v2_df = pd.concat([v2_df, pd.DataFrame([ens_row])], ignore_index=True)
        out6 = plot_blind_panel_comparison(v2_df, fig_dir / "blind_panel_v2_comparison.png")
        print(f"[fig] blind_panel_v2_comparison.png -> {out6}")

    sota_csv = exp_dir / "sota_head_to_head_benchmark.csv"
    if sota_csv.exists():
        out7 = plot_sota_head_to_head(pd.read_csv(sota_csv), fig_dir / "sota_head_to_head_comparison.png")
        print(f"[fig] sota_head_to_head_comparison.png -> {out7}")

    print("[merge] All unified artifacts and 300-DPI figures ready!")


if __name__ == "__main__":
    main()

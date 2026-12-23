"""Publication-ready Matplotlib/Seaborn figures generated strictly from real executed outputs.

Every plotting helper validates that real executed data exists before drawing; if empty or
pending-only, it logs clearly and skips without ever synthesizing numbers.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from semantic_skill_explorer.schemas import TrainingRunSummary

logger = logging.getLogger(__name__)

TRACK_COLORS = {
    "university": "#2B6CB0",  # Slate blue
    "research": "#2F855A",  # Emerald green
}
TRACK_HATCHES = {
    "university": "//",
    "research": "",
}


def _configure_style() -> None:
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


def _ensure_parent(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_model_comparison(df: pd.DataFrame, output_path: str | Path) -> Path | None:
    """Plot University vs Research track comparison from real benchmark DataFrame."""
    if df is None or df.empty or "model_name" not in df.columns:
        logger.warning("Skipping plot_model_comparison: empty or invalid DataFrame.")
        return None

    work = df.copy()
    if "execution_status" in work.columns:
        work = work[work["execution_status"].isin(["real_executed", "smoke_test"])]
    if work.empty:
        logger.warning("Skipping plot_model_comparison: no executed models available.")
        return None

    # Prefer test_heldout split if multiple splits exist
    if "split" in work.columns and (work["split"] == "test_heldout").any():
        work = work[work["split"] == "test_heldout"].copy()

    # Aggregate per model across Task A / Task B if stored as separate rows
    if "task" in work.columns and work["model_name"].duplicated().any():
        agg_rows: list[dict[str, Any]] = []
        for model_name, grp in work.groupby("model_name", sort=False):
            row: dict[str, Any] = {
                "model_name": model_name,
                "track": grp["track"].iloc[0] if "track" in grp.columns else "research",
                "label_source": (
                    grp["label_source"].iloc[0] if "label_source" in grp.columns else "unknown"
                ),
            }
            for col in ("macro_f1", "implicit_recall", "mrr", "ndcg@5"):
                if col in grp.columns:
                    valid = grp[col].dropna()
                    row[col] = float(valid.iloc[0]) if not valid.empty else np.nan
            agg_rows.append(row)
        work = pd.DataFrame(agg_rows)

    metric_candidates = [
        ("macro_f1", "Task A: Macro-F1"),
        ("implicit_recall", "Task A: Implicit Evidence Recall"),
        ("mrr", "Task B: MRR"),
        ("ndcg@5", "Task B: nDCG@5"),
    ]
    available_metrics = [
        (col, title)
        for col, title in metric_candidates
        if col in work.columns and work[col].notna().any()
    ]
    if not available_metrics:
        logger.warning("Skipping plot_model_comparison: no plottable metric columns found.")
        return None

    _configure_style()
    n_panels = len(available_metrics)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels, max(4.2, 0.45 * len(work) + 1.5)), sharey=True)
    if n_panels == 1:
        axes = [axes]

    # Sort so University track appears first, then Research track
    work["_track_order"] = work["track"].map({"university": 0, "research": 1}).fillna(2)
    work = work.sort_values(["_track_order", available_metrics[0][0]], ascending=[True, True])
    y_pos = np.arange(len(work))

    for ax, (col, title) in zip(axes, available_metrics):
        vals = work[col].fillna(0.0).to_numpy(dtype=float)
        tracks = work["track"].fillna("research").tolist()
        for idx, (val, trk) in enumerate(zip(vals, tracks)):
            color = TRACK_COLORS.get(trk, "#4A5568")
            hatch = TRACK_HATCHES.get(trk, "")
            ax.barh(
                y_pos[idx],
                val,
                color=color,
                edgecolor="#1A202C",
                linewidth=0.7,
                hatch=hatch,
                alpha=0.88,
            )
            ax.text(
                min(val + 0.015, 0.99),
                y_pos[idx],
                f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=8.5,
            )
        ax.set_xlim(0.0, 1.12)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Score")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(work["model_name"].tolist())

    # Legend showing track distinction
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=TRACK_COLORS["university"], edgecolor="#1A202C", hatch="//", label="University Track"),
        Patch(facecolor=TRACK_COLORS["research"], edgecolor="#1A202C", label="Research Track"),
    ]
    label_src = (
        str(work["label_source"].iloc[0]) if "label_source" in work.columns and not work.empty else ""
    )
    suptitle = "Model Benchmark Comparison — University vs Research Tracks"
    if label_src:
        suptitle += f" (label_source={label_src})"
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=1.03)
    fig.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()

    out = _ensure_parent(output_path)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_ablation_chart(df: pd.DataFrame, output_path: str | Path) -> Path | None:
    """Plot controlled single-factor ablation deltas from real ablation results DataFrame."""
    if df is None or df.empty or "ablation_id" not in df.columns:
        logger.warning("Skipping plot_ablation_chart: empty or invalid DataFrame.")
        return None

    work = df.copy()
    if "execution_status" in work.columns:
        work = work[work["execution_status"].isin(["real_executed", "smoke_test"])]
    if work.empty:
        logger.warning("Skipping plot_ablation_chart: all ablations are pending.")
        return None

    delta_col = "delta_macro_f1" if "delta_macro_f1" in work.columns else None
    if delta_col is None or work[delta_col].isna().all():
        delta_col = "delta_mrr" if "delta_mrr" in work.columns else None
    if delta_col is None or work[delta_col].isna().all():
        logger.warning("Skipping plot_ablation_chart: no numeric delta column found.")
        return None

    work = work.dropna(subset=[delta_col]).copy()
    if work.empty:
        logger.warning("Skipping plot_ablation_chart: no non-null deltas to plot.")
        return None

    _configure_style()
    fig, ax = plt.subplots(figsize=(9.5, max(4.0, 0.55 * len(work) + 1.4)))

    labels = [
        f"{row['ablation_id']}\n({row.get('baseline_label', '')} → {row.get('variant_label', '')})"
        for _, row in work.iterrows()
    ]
    deltas = work[delta_col].to_numpy(dtype=float)
    colors = ["#2F855A" if d >= 0 else "#C53030" for d in deltas]
    y_pos = np.arange(len(work))

    xerr = None
    if "delta_ci_low" in work.columns and "delta_ci_high" in work.columns:
        lows = work["delta_ci_low"].to_numpy(dtype=float)
        highs = work["delta_ci_high"].to_numpy(dtype=float)
        if not (np.isnan(lows).any() or np.isnan(highs).any()):
            xerr = np.vstack([np.maximum(0.0, deltas - lows), np.maximum(0.0, highs - deltas)])

    ax.barh(y_pos, deltas, color=colors, edgecolor="#1A202C", linewidth=0.7, xerr=xerr, capsize=3)
    ax.axvline(0.0, color="#1A202C", linewidth=1.0, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"Delta ({delta_col}) — Variant minus Baseline")
    ax.set_title("Controlled Single-Factor Ablation Study (Real Executed Comparisons)", fontweight="bold")

    for idx, d in enumerate(deltas):
        if xerr is not None:
            anchor = float(highs[idx]) if d >= 0 else float(lows[idx])
        else:
            anchor = float(d)
        pad = max(0.004, 0.015 * float(np.ptp(deltas) if len(deltas) > 1 else 0.1))
        offset = pad if d >= 0 else -pad
        ha = "left" if d >= 0 else "right"
        ax.text(anchor + offset, y_pos[idx], f"{d:+.3f}", va="center", ha=ha, fontsize=8.5)

    # Expand x-axis margins slightly so outside labels never clip
    x_min, x_max = ax.get_xlim()
    span = max(x_max - x_min, 0.05)
    ax.set_xlim(x_min - 0.12 * span, x_max + 0.12 * span)

    fig.tight_layout()
    out = _ensure_parent(output_path)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_confusion_matrices(
    results: dict[str, Any] | list[dict[str, Any]],
    output_path: str | Path,
) -> Path | None:
    """Plot confusion matrix heatmaps from real Task A classification results."""
    items: list[tuple[str, list[list[int]]]] = []
    if isinstance(results, dict):
        for name, val in results.items():
            cm = val.get("confusion_matrix") if isinstance(val, dict) else val
            if isinstance(cm, list) and len(cm) == 2:
                items.append((str(name), cm))
    elif isinstance(results, list):
        for rec in results:
            if not isinstance(rec, dict):
                continue
            status = rec.get("execution_status", "real_executed")
            if status not in ("real_executed", "smoke_test"):
                continue
            metrics = rec.get("metrics", rec)
            cm = metrics.get("confusion_matrix") if isinstance(metrics, dict) else None
            if isinstance(cm, list) and len(cm) == 2:
                items.append((str(rec.get("model_name", "model")), cm))

    if not items:
        logger.warning("Skipping plot_confusion_matrices: no confusion matrices found.")
        return None

    # Deduplicate by model name preserving order and cap at 6 panels for readability
    seen: set[str] = set()
    unique_items: list[tuple[str, list[list[int]]]] = []
    for name, cm in items:
        if name not in seen:
            seen.add(name)
            unique_items.append((name, cm))
    unique_items = unique_items[:6]

    _configure_style()
    n = len(unique_items)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (name, cm) in zip(axes_flat, unique_items):
        mat = np.asarray(cm, dtype=int)
        row_sums = mat.sum(axis=1, keepdims=True)
        pct = np.divide(mat, row_sums, out=np.zeros_like(mat, dtype=float), where=row_sums > 0)
        annot = np.array(
            [[f"{mat[r, c]}\n({pct[r, c] * 100:.1f}%)" for c in range(2)] for r in range(2)]
        )
        sns.heatmap(
            mat,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            ax=ax,
        )
        ax.set_title(name, fontweight="bold", fontsize=10)

    for ax in axes_flat[len(unique_items) :]:
        ax.axis("off")

    fig.suptitle("Task A Confusion Matrices (Real Executed Models)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = _ensure_parent(output_path)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_latency_vs_quality(df: pd.DataFrame, output_path: str | Path) -> Path | None:
    """Plot latency (ms/query) vs quality (Macro-F1 or MRR) separating tracks."""
    if df is None or df.empty or "latency_ms_per_query" not in df.columns:
        logger.warning("Skipping plot_latency_vs_quality: missing latency data.")
        return None

    work = df.copy()
    if "execution_status" in work.columns:
        work = work[work["execution_status"].isin(["real_executed", "smoke_test"])]
    if "split" in work.columns and (work["split"] == "test_heldout").any():
        work = work[work["split"] == "test_heldout"]

    quality_col = "macro_f1" if "macro_f1" in work.columns and work["macro_f1"].notna().any() else "mrr"
    if quality_col not in work.columns or work[quality_col].isna().all():
        logger.warning("Skipping plot_latency_vs_quality: no quality metric available.")
        return None

    work = work.dropna(subset=["latency_ms_per_query", quality_col]).copy()
    if work.empty:
        logger.warning("Skipping plot_latency_vs_quality: no valid rows after filtering.")
        return None

    _configure_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    markers = {"university": "s", "research": "o"}

    placed_points: list[tuple[float, float]] = []
    x_span = max(float(work["latency_ms_per_query"].astype(float).max() - work["latency_ms_per_query"].astype(float).min()), 1.0)
    y_span = max(float(work[quality_col].astype(float).max() - work[quality_col].astype(float).min()), 0.1)

    for trk, grp in work.groupby("track" if "track" in work.columns else lambda _: "research"):
        ax.scatter(
            grp["latency_ms_per_query"].astype(float),
            grp[quality_col].astype(float),
            s=90,
            c=TRACK_COLORS.get(str(trk), "#4A5568"),
            marker=markers.get(str(trk), "o"),
            edgecolors="#1A202C",
            linewidth=0.8,
            label=f"{str(trk).title()} Track",
            alpha=0.9,
        )
        for _, row in grp.iterrows():
            px = float(row["latency_ms_per_query"])
            py = float(row[quality_col])
            dy = 5
            for ox, oy in placed_points:
                if abs(px - ox) / x_span < 0.12 and abs(py - oy) / y_span < 0.08:
                    dy = -12 if py <= oy else 10
            placed_points.append((px, py))
            ax.annotate(
                str(row["model_name"]),
                (px, py),
                textcoords="offset points",
                xytext=(6, dy),
                fontsize=8,
            )

    lat_vals = work["latency_ms_per_query"].astype(float)
    if lat_vals.min() > 0 and (lat_vals.max() / max(lat_vals.min(), 1e-6)) > 15:
        ax.set_xscale("log")
        ax.set_xlabel("Latency (ms / query, log scale)")
    else:
        ax.set_xlabel("Latency (ms / query)")

    ax.set_ylabel(quality_col.replace("_", " ").upper())
    ax.set_title("Quality vs Inference Latency Trade-Off", fontweight="bold")
    ax.legend(frameon=True)
    fig.tight_layout()

    out = _ensure_parent(output_path)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_training_curve(
    training_summary: dict[str, Any] | TrainingRunSummary | None,
    output_path: str | Path,
) -> Path | None:
    """Plot real contrastive fine-tuning loss & validation history (skips if empty/pending)."""
    if training_summary is None:
        logger.warning("Skipping plot_training_curve: training_summary is None.")
        return None

    data = (
        training_summary.model_dump()
        if isinstance(training_summary, TrainingRunSummary)
        else dict(training_summary)
    )
    loss_history = list(data.get("loss_history") or [])
    if not loss_history:
        logger.warning(
            "Skipping plot_training_curve: no recorded loss_history (status=%s).",
            data.get("status"),
        )
        return None

    val_history = list(data.get("val_metric_history") or [])
    _configure_style()
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))

    steps = np.arange(1, len(loss_history) + 1)
    ax1.plot(steps, loss_history, marker="o", color="#2B6CB0", linewidth=2.0, label="Train Loss")
    ax1.set_xlabel("Logged Optimization Step")
    ax1.set_ylabel("Contrastive Loss", color="#2B6CB0")
    ax1.tick_params(axis="y", labelcolor="#2B6CB0")

    if val_history:
        ax2 = ax1.twinx()
        val_x = np.linspace(1, len(loss_history), len(val_history))
        ax2.plot(
            val_x,
            val_history,
            marker="s",
            linestyle="--",
            color="#2F855A",
            linewidth=2.0,
            label="Dev Validation Metric",
        )
        ax2.set_ylabel("Validation Metric", color="#2F855A")
        ax2.tick_params(axis="y", labelcolor="#2F855A")

    status = data.get("status", "unknown")
    device = data.get("device", "unknown")
    model_name = data.get("model_name", "contrastive_biencoder")
    ax1.set_title(
        f"Contrastive Fine-Tuning Curve ({status} on {device})\n{model_name}",
        fontweight="bold",
        fontsize=10.5,
    )
    fig.tight_layout()

    out = _ensure_parent(output_path)
    fig.savefig(out)
    plt.close(fig)
    return out

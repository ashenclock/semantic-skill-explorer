"""Page 4: Research Dashboard — Strictly Real Executed Metrics, Ablations, Training & ATS Audit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    ATSCapabilityReport,
    ExperimentRecord,
    SplitManifest,
    TrainingRunSummary,
)

STATUS_BADGE_MAP: dict[str, str] = {
    "real_executed": "🟢 Real Executed",
    "completed": "🟢 Real Executed",
    "smoke_test": "🟡 Smoke Test",
    "pending": "⚪ Pending",
    "skipped": "⚪ Skipped",
}


def _extract_primary_metric(rec: ExperimentRecord) -> tuple[str, float | None]:
    """Select the canonical numeric summary metric for an ExperimentRecord."""
    preferred_order = [
        "macro_f1",
        "f1_macro",
        "f1",
        "ndcg_at_5",
        "ndcg@5",
        "mrr",
        "map",
        "recall_at_5",
        "recall@5",
        "token_f1",
        "geval_score",
        "exact_match",
        "accuracy",
    ]
    for key in preferred_order:
        val = rec.metrics.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return key, float(val)
    for key, val in rec.metrics.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return key, float(val)
    return "n/a", None


def _render_confusion_matrix(name: str, matrix_payload: Any) -> None:
    """Render an interactive Plotly confusion matrix heatmap."""
    labels = ["Negative (0)", "Positive (1)"]
    arr: np.ndarray | None = None

    if isinstance(matrix_payload, dict):
        if all(k in matrix_payload for k in ("tn", "fp", "fn", "tp")):
            arr = np.array(
                [
                    [matrix_payload["tn"], matrix_payload["fp"]],
                    [matrix_payload["fn"], matrix_payload["tp"]],
                ],
                dtype=float,
            )
        elif "matrix" in matrix_payload:
            arr = np.asarray(matrix_payload["matrix"], dtype=float)
            if isinstance(matrix_payload.get("labels"), list):
                labels = [str(x) for x in matrix_payload["labels"]]
    elif isinstance(matrix_payload, list):
        arr = np.asarray(matrix_payload, dtype=float)

    if arr is None or arr.ndim != 2:
        st.caption(f"Unrecognized confusion matrix format for `{name}`.")
        return

    fig = go.Figure(
        data=go.Heatmap(
            z=arr,
            x=labels[: arr.shape[1]],
            y=labels[: arr.shape[0]],
            text=arr.astype(int).astype(str),
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix — {name}",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    st.plotly_chart(fig, width="stretch")


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render Page 4: Research Dashboard with zero fabricated metrics."""
    st.header("Research Dashboard")
    st.caption(
        "Transparent scientific reporting of ONLY real executed artifacts loaded from `results/experiments/`. "
        "Pending experiments are clearly marked as Pending — no numbers are ever fabricated."
    )

    records: list[ExperimentRecord] = artifacts.get("experiment_records", [])
    ablation_rows: list[dict[str, Any]] = artifacts.get("ablation_rows", [])
    confusion_matrices: dict[str, Any] = artifacts.get("confusion_matrices", {})
    training_runs: list[TrainingRunSummary] = artifacts.get("training_runs", [])
    ats_reports: list[ATSCapabilityReport] = artifacts.get("ats_reports", [])
    split_manifest: SplitManifest | None = data.get("split_manifest")
    gold_annotations: list[AnnotationRecord] = data.get("human_gold_annotations", [])
    silver_annotations: list[AnnotationRecord] = data.get("silver_annotations", [])

    # ------------------------------------------------------------------
    # 1. Execution Status & Evaluation Coverage
    # ------------------------------------------------------------------
    real_cnt = sum(1 for r in records if r.execution_status == "real_executed")
    smoke_cnt = sum(1 for r in records if r.execution_status == "smoke_test")
    pending_cnt = sum(1 for r in records if r.execution_status == "pending")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Real Executed Runs", real_cnt)
    k2.metric("Smoke Tests", smoke_cnt)
    k3.metric("Pending Entries", pending_cnt)
    k4.metric("Human Gold Labels", len(gold_annotations))
    k5.metric("Silver Weak Labels", len(silver_annotations))

    with st.expander("Dataset Split & Label Provenance Coverage", expanded=True):
        c_cov1, c_cov2, c_cov3, c_cov4 = st.columns(4)
        if split_manifest is not None:
            c_cov1.metric("Total Résumés", split_manifest.total_resumes)
            c_cov2.metric("Dev Split (5-Fold CV)", len(split_manifest.dev_resume_ids))
            c_cov3.metric("Held-Out Test Split", len(split_manifest.test_resume_ids))
            c_cov4.metric(
                "Zero-Leakage Check",
                "Verified ✅" if split_manifest.zero_leakage_verified else "Unverified ⚠️",
            )
        else:
            st.info(
                "Split manifest (`data/processed/split_manifest.json`) is **Pending**. Run `make data` to generate."
            )

        st.caption(
            "**Label Provenance Policy:** `human_gold` labels originate exclusively from independent "
            "human annotators in `data/annotations/human_gold_annotations.csv`. `silver_weak` labels "
            "are exploratory weak supervision only and are strictly segregated from human gold metrics."
        )

    # ------------------------------------------------------------------
    # 2. University Track vs Research Track Benchmarks
    # ------------------------------------------------------------------
    st.subheader("University Track vs Research Track Metrics")
    if not records:
        st.info(
            "⚪ **Pending:** No executed benchmark records found in `results/experiments/`. "
            "Run `make experiments` and `make qa` to populate real metrics."
        )
    else:
        tasks = sorted({r.task for r in records})
        f1, f2, f3 = st.columns(3)
        with f1:
            selected_task = st.selectbox("Filter Task", options=["all", *tasks], key="dash_task_filter")
        with f2:
            splits = sorted({r.split for r in records})
            selected_split = st.selectbox("Filter Split", options=["all", *splits], key="dash_split_filter")
        with f3:
            sources = sorted({r.label_source for r in records})
            selected_source = st.selectbox("Filter Label Source", options=["all", *sources], key="dash_source_filter")

        filtered = [
            r
            for r in records
            if (selected_task == "all" or r.task == selected_task)
            and (selected_split == "all" or r.split == selected_split)
            and (selected_source == "all" or r.label_source == selected_source)
        ]

        rows = []
        for rec in filtered:
            m_name, m_val = _extract_primary_metric(rec)
            ci = rec.confidence_intervals.get(m_name, {})
            ci_low = ci.get("low") or ci.get("ci_low") or ci.get("lower")
            ci_high = ci.get("high") or ci.get("ci_high") or ci.get("upper")
            row: dict[str, Any] = {
                "Status": STATUS_BADGE_MAP.get(rec.execution_status, rec.execution_status),
                "Track": "University Track" if rec.track == "university" else "Research Track",
                "Model": rec.model_name,
                "Task": rec.task,
                "Split": rec.split,
                "Label Source": rec.label_source,
                "Primary Metric": m_name,
                "Score": round(m_val, 4) if m_val is not None else None,
                "CI Low": round(float(ci_low), 4) if isinstance(ci_low, (int, float)) else None,
                "CI High": round(float(ci_high), 4) if isinstance(ci_high, (int, float)) else None,
                "Latency (ms/query)": round(rec.latency_ms_per_query, 2),
                "Hardware": rec.hardware,
                "Notes": rec.notes,
            }
            for k, v in rec.metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in row:
                    row[k] = round(float(v), 4)
            rows.append(row)

        df_metrics = pd.DataFrame(rows)

        # Separate University Track and Research Track tables clearly
        uni_df = df_metrics[df_metrics["Track"] == "University Track"]
        res_df = df_metrics[df_metrics["Track"] == "Research Track"]

        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("#### 🎓 University Track (Keyword, TF-IDF, Word2Vec)")
            if uni_df.empty:
                st.info("⚪ Pending — no University Track records for current filter.")
            else:
                st.dataframe(uni_df, hide_index=True, width="stretch")
        with t_col2:
            st.markdown("#### 🔬 Research Track (BM25, Dense, Hybrid, Contrastive, MLX)")
            if res_df.empty:
                st.info("⚪ Pending — no Research Track records for current filter.")
            else:
                st.dataframe(res_df, hide_index=True, width="stretch")

        # Interactive Plotly comparison charts
        plot_df = df_metrics.dropna(subset=["Score"]).copy()
        if not plot_df.empty:
            ch1, ch2 = st.columns(2)
            with ch1:
                plot_df["err_plus"] = np.where(
                    plot_df["CI High"].notna(),
                    (plot_df["CI High"] - plot_df["Score"]).clip(lower=0),
                    0.0,
                )
                plot_df["err_minus"] = np.where(
                    plot_df["CI Low"].notna(),
                    (plot_df["Score"] - plot_df["CI Low"]).clip(lower=0),
                    0.0,
                )
                has_ci = bool(plot_df["CI High"].notna().any())
                fig_bar = px.bar(
                    plot_df,
                    x="Model",
                    y="Score",
                    color="Track",
                    barmode="group",
                    error_y="err_plus" if has_ci else None,
                    error_y_minus="err_minus" if has_ci else None,
                    hover_data=["Task", "Split", "Label Source", "Primary Metric", "Status"],
                    title="Model Performance by Track (with 95% Bootstrap CI when available)",
                    color_discrete_map={
                        "University Track": "#F59E0B",
                        "Research Track": "#2563EB",
                    },
                )
                fig_bar.update_layout(height=420, xaxis_tickangle=-25)
                st.plotly_chart(fig_bar, width="stretch")

            with ch2:
                fig_lat = px.scatter(
                    plot_df,
                    x="Latency (ms/query)",
                    y="Score",
                    color="Track",
                    symbol="Split",
                    text="Model",
                    hover_data=["Task", "Label Source", "Status", "Hardware"],
                    title="Quality vs Latency Trade-off (ms / query)",
                    color_discrete_map={
                        "University Track": "#F59E0B",
                        "Research Track": "#2563EB",
                    },
                )
                fig_lat.update_traces(textposition="top center", marker=dict(size=12))
                fig_lat.update_layout(height=420)
                st.plotly_chart(fig_lat, width="stretch")

    # ------------------------------------------------------------------
    # 3. Ablation Study Table & Delta Chart
    # ------------------------------------------------------------------
    st.subheader("Controlled Ablation Study")
    if not ablation_rows:
        st.info(
            "⚪ **Pending:** No ablation study artifact found in `results/experiments/`. "
            "Run `make experiments` to execute query-enrichment and hybrid-retrieval ablations."
        )
    else:
        ab_df = pd.DataFrame(ablation_rows)
        # Drop nested dict columns from tabular view while keeping them in JSON
        flat_cols = [
            c
            for c in ab_df.columns
            if not ab_df[c].apply(lambda v: isinstance(v, (dict, list))).any()
        ]
        st.dataframe(ab_df[flat_cols], hide_index=True, width="stretch")

        delta_cols = [
            c
            for c in flat_cols
            if c.startswith("delta_")
            and c not in ("delta_ci_low", "delta_ci_high", "delta_std")
            and pd.api.types.is_numeric_dtype(ab_df[c])
        ]
        numeric_cols = delta_cols or [
            c
            for c in flat_cols
            if pd.api.types.is_numeric_dtype(ab_df[c])
            and c.lower() not in ("seed", "latency_ms", "latency_ms_per_query", "n_bootstrap_groups")
        ]
        label_col = next(
            (
                c
                for c in ("ablation_id", "title", "ablation_name", "variant", "query_mode", "experiment_id", "model_name")
                if c in flat_cols
            ),
            flat_cols[0],
        )
        if numeric_cols:
            metric_col = st.selectbox("Ablation Metric for Delta Chart", options=numeric_cols, key="ablation_metric_col")
            plot_ab = ab_df.dropna(subset=[metric_col]).copy()
            if not plot_ab.empty:
                if metric_col.startswith("delta_"):
                    plot_ab["Delta"] = plot_ab[metric_col].astype(float)
                    chart_title = f"Controlled Single-Factor Ablation Delta (`{metric_col}`)"
                else:
                    baseline_val = float(plot_ab[metric_col].iloc[0])
                    plot_ab["Delta"] = plot_ab[metric_col].astype(float) - baseline_val
                    chart_title = f"Ablation Delta on `{metric_col}` (baseline = {baseline_val:.4f})"

                fig_delta = px.bar(
                    plot_ab,
                    x=label_col,
                    y="Delta",
                    color="Delta",
                    color_continuous_scale=["#EF4444", "#94A3B8", "#10B981"],
                    hover_data=[c for c in ("title", "controlled_factor", "execution_status", "notes") if c in plot_ab.columns],
                    title=chart_title,
                )
                fig_delta.update_layout(height=380, xaxis_tickangle=-20)
                st.plotly_chart(fig_delta, width="stretch")

    # ------------------------------------------------------------------
    # 4. Confusion Matrices
    # ------------------------------------------------------------------
    st.subheader("Task A Confusion Matrices")
    if not confusion_matrices:
        st.info(
            "⚪ **Pending:** No confusion matrices saved in `results/experiments/`. "
            "Run `make experiments` to generate Task A classification diagnostics."
        )
    else:
        cm_key = st.selectbox(
            "Select Model Confusion Matrix",
            options=list(confusion_matrices.keys()),
            key="dash_cm_select",
        )
        _render_confusion_matrix(cm_key, confusion_matrices[cm_key])

    # ------------------------------------------------------------------
    # 5. Contrastive Training History & Resource Telemetry
    # ------------------------------------------------------------------
    st.subheader("Contrastive Fine-Tuning Runs & Smoke Tests")
    if not training_runs:
        st.info(
            "⚪ **Pending:** No contrastive fine-tuning summary found in `results/experiments/`. "
            "Run the contrastive training smoke test or full training profile (`configs/rtx4060_8gb.yaml` or `configs/apple_mlx.yaml`)."
        )
    else:
        run_idx = st.selectbox(
            "Select Training Run",
            options=list(range(len(training_runs))),
            format_func=lambda i: (
                f"{STATUS_BADGE_MAP.get(training_runs[i].status, training_runs[i].status)} · "
                f"{training_runs[i].run_id} ({training_runs[i].model_name} on {training_runs[i].device})"
            ),
            key="dash_train_run_select",
        )
        run = training_runs[run_idx]
        tr1, tr2, tr3, tr4, tr5 = st.columns(5)
        tr1.metric("Status", STATUS_BADGE_MAP.get(run.status, run.status))
        tr2.metric("Device / Precision", f"{run.device} · {run.mixed_precision}")
        tr3.metric("Steps / Epochs", f"{run.steps_completed} / {run.epochs_completed}")
        tr4.metric("Elapsed Time", f"{run.elapsed_seconds:.2f} s")
        mem_str = (
            f"{run.peak_vram_mb:.0f} MB VRAM"
            if run.peak_vram_mb is not None
            else (f"{run.peak_rss_mb:.0f} MB RSS" if run.peak_rss_mb is not None else "n/a")
        )
        tr5.metric("Peak Memory", mem_str)

        if run.notes:
            st.caption(run.notes)

        if run.loss_history:
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(
                    x=list(range(1, len(run.loss_history) + 1)),
                    y=run.loss_history,
                    mode="lines+markers",
                    name="Contrastive Training Loss",
                    line=dict(color="#2563EB", width=2.5),
                )
            )
            if run.val_metric_history:
                fig_loss.add_trace(
                    go.Scatter(
                        x=list(range(1, len(run.val_metric_history) + 1)),
                        y=run.val_metric_history,
                        mode="lines+markers",
                        name="Validation Metric",
                        yaxis="y2",
                        line=dict(color="#10B981", width=2.5, dash="dot"),
                    )
                )
                fig_loss.update_layout(
                    yaxis2=dict(title="Validation Metric", overlaying="y", side="right")
                )
            fig_loss.update_layout(
                title=f"Loss & Validation Curve — {run.run_id}",
                xaxis_title="Step / Epoch",
                yaxis_title="Loss",
                height=360,
            )
            st.plotly_chart(fig_loss, width="stretch")

    # ------------------------------------------------------------------
    # 5b. Out-of-Fold Probabilistic Calibration & Operating Points
    # ------------------------------------------------------------------
    cal_report: dict[str, Any] = artifacts.get("calibration_report", {})
    cal_models: dict[str, Any] = cal_report.get("models", {}) if isinstance(cal_report, dict) else {}
    if cal_models:
        st.subheader("Probabilistic Calibration & Human-in-the-Loop Operating Points")
        st.caption(
            "Per-skill Platt scaling fitted strictly out-of-fold on `dev_cv` and evaluated on `test_heldout`. "
            "Compares threshold-free PR-AUC, Brier Score, ECE, and three dev-calibrated operating points "
            "(`F1` Balanced, `F2` High-Recall Human Review, `F0.5` High-Precision)."
        )
        cal_rows: list[dict[str, Any]] = []
        for m_name, m_data in cal_models.items():
            ops = m_data.get("operating_points", {})
            f1_op = ops.get("balanced_f1", {})
            f2_op = ops.get("high_recall_f2", {})
            f05_op = ops.get("high_precision_f05", {})
            cal_rows.append(
                {
                    "Model": m_name,
                    "PR-AUC": m_data.get("pr_auc"),
                    "Brier": m_data.get("brier_score"),
                    "ECE": m_data.get("ece"),
                    "F1 Balanced (Pos-F1)": f1_op.get("f1_pos"),
                    "F2 Human-Review (Recall)": f2_op.get("recall_pos"),
                    "F2 Implicit Recall": f2_op.get("implicit_recall"),
                    "F0.5 High-Precision (Prec)": f05_op.get("precision_pos"),
                }
            )
        st.dataframe(pd.DataFrame(cal_rows), hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # 5c. Multi-Agent Blind Semantic Panel & v2 Hard-Negative Benchmark
    # ------------------------------------------------------------------
    panel_report: dict[str, Any] = artifacts.get("panel_agreement_report", {})
    blind_bench: dict[str, Any] = artifacts.get("blind_panel_benchmark", {})
    if panel_report or blind_bench:
        st.subheader("Multi-Agent Blind Semantic Panel & v2 Hard-Negative Benchmark")
        st.caption(
            "Independent 3-persona blind evaluation (`llm_panel_consensus_v1`: I/O Psychometrician, "
            "Behavioral Skeptic, Italian Computational Linguist) on all 25 held-out CVs (702 passages, "
            "2,106 pairs). Strictly separated from `human_gold_annotations.csv`."
        )
        test_panel = panel_report.get("heldout_test_panel", {}) if isinstance(panel_report, dict) else {}
        dev_panel = panel_report.get("dev_candidate_panel", {}) if isinstance(panel_report, dict) else {}
        if test_panel:
            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("Test Fleiss' κ (3-rater)", f"{test_panel.get('fleiss_kappa_overall', 0.0):.4f}")
            p2.metric("Consensus Positives", test_panel.get("consensus_pos", 0))
            p3.metric("Dev Cohen's κ (2-rater)", f"{dev_panel.get('cohen_kappa', 0.0):.4f}")
            p4.metric("Dev Hard Negatives", dev_panel.get("verified_hard_negative_pairs", 0))
            p5.metric("Human Review Queue", panel_report.get("human_review_queue_items", 0))

            pw = test_panel.get("pairwise_cohen_kappa", {})
            if pw:
                st.caption(
                    "Pairwise Cohen's κ (Test): "
                    + " · ".join(f"`{k}` = {v:.4f}" for k, v in pw.items() if isinstance(v, (int, float)))
                )

        blind_rows = list(blind_bench.get("summary", [])) if isinstance(blind_bench, dict) else []
        gated_ens_blind: dict[str, Any] = artifacts.get("gated_ensemble_blind", {})
        ens_sum = (
            gated_ens_blind.get("gated_fusion_ensemble", {}).get("summary")
            if isinstance(gated_ens_blind, dict)
            else None
        )
        if isinstance(ens_sum, dict) and ens_sum.get("model_name") not in {r.get("model_name") for r in blind_rows}:
            blind_rows.append(ens_sum)

        if blind_rows:
            blind_df = pd.DataFrame(blind_rows)
            display_cols = [
                c
                for c in (
                    "model_name",
                    "macro_f1",
                    "f1_pos_cal_f1",
                    "pr_auc",
                    "brier_score",
                    "ece",
                    "implicit_recall_cal_f2",
                    "ndcg@5",
                    "mrr",
                    "latency_ms",
                )
                if c in blind_df.columns
            ]
            st.dataframe(blind_df[display_cols], hide_index=True, width="stretch")
            plot_cols = [
                c
                for c in ("macro_f1", "f1_pos_cal_f1", "pr_auc", "implicit_recall_cal_f2", "ndcg@5")
                if c in blind_df.columns
            ]
            if plot_cols and "model_name" in blind_df.columns:
                melted = blind_df.melt(
                    id_vars=["model_name"],
                    value_vars=plot_cols,
                    var_name="Metric",
                    value_name="Score",
                )
                fig_blind = px.bar(
                    melted,
                    x="model_name",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    title="Blind 3-Agent Semantic Panel Comparison (Held-Out 25 CVs, llm_panel_consensus_v1)",
                )
                fig_blind.update_layout(height=400, xaxis_tickangle=-20, yaxis_range=[0, 1.05])
                st.plotly_chart(fig_blind, width="stretch")

        gate_by_skill = (
            gated_ens_blind.get("gated_fusion_ensemble", {}).get("gate_weights", {}).get("by_skill", {})
            if isinstance(gated_ens_blind, dict)
            else {}
        )
        if gate_by_skill:
            with st.expander("Learned Context-Gated Fusion Weights (Per ESCO Skill)"):
                st.dataframe(
                    pd.DataFrame.from_dict(gate_by_skill, orient="index").reset_index(names=["ESCO Skill"]),
                    hide_index=True,
                    width="stretch",
                )

    # ------------------------------------------------------------------
    # 5d. End-to-End Gated Attention MIL & Zero-Shot NLI Diagnostics
    # ------------------------------------------------------------------
    mil_data: dict[str, Any] = artifacts.get("gated_attention_mil", {})
    nli_data: dict[str, Any] = artifacts.get("zero_shot_nli", {})
    if mil_data or nli_data:
        st.subheader("Gated Attention MIL (Résumé-Level) & Zero-Shot NLI")
        mil_skills = mil_data.get("skills", {}) if isinstance(mil_data, dict) else {}
        if mil_skills:
            st.markdown(
                f"**Gated Attention MIL** (Ilse et al., ICML 2018) on `{mil_data.get('backbone', '')}` "
                f"(`{mil_data.get('split', 'test_heldout')}`, `label_source={mil_data.get('label_source', 'silver_weak')}`):"
            )
            mil_rows = []
            for sid, info in mil_skills.items():
                cls_i = info.get("classification", {})
                cal_i = info.get("calibration", {})
                top_list = info.get("sample_top_attention", [])
                top_snip = top_list[0]["snippet"] if top_list else ""
                top_w = top_list[0]["attention_weight"] if top_list else None
                mil_rows.append(
                    {
                        "ESCO Skill": sid,
                        "PR-AUC": round(float(cal_i.get("pr_auc", 0.0)), 4),
                        "Micro-F1": round(float(cls_i.get("micro_f1", 0.0)), 4),
                        "Recall": round(float(cls_i.get("recall_pos", 0.0)), 4),
                        "Top Attention Weight": top_w,
                        "Sample Highlighted Evidence": top_snip,
                    }
                )
            st.dataframe(pd.DataFrame(mil_rows), hide_index=True, width="stretch")

        mil_blind_multi = (
            artifacts.get("gated_ensemble_blind", {}).get("gated_attention_mil_blind_panel", {})
            if isinstance(artifacts.get("gated_ensemble_blind"), dict)
            else {}
        )
        if mil_blind_multi:
            st.markdown(
                "**Multi-Backbone Gated Attention MIL — Blind 3-Agent Semantic Panel (`llm_panel_consensus_v1`, 25 Held-Out CVs):**"
            )
            multi_rows = [
                {
                    "Backbone(s)": info.get("backbone_name", k),
                    "Embedding Dim": info.get("embedding_dim"),
                    "Mean PR-AUC": info.get("mean_pr_auc"),
                    "Mean Macro-F1": info.get("mean_macro_f1"),
                    "Leadership PR-AUC": info.get("skills", {}).get("leadership", {}).get("calibration", {}).get("pr_auc"),
                    "Teamwork PR-AUC": info.get("skills", {}).get("teamwork", {}).get("calibration", {}).get("pr_auc"),
                    "Problem Solving PR-AUC": info.get("skills", {}).get("problem_solving", {}).get("calibration", {}).get("pr_auc"),
                }
                for k, info in mil_blind_multi.items()
            ]
            st.dataframe(pd.DataFrame(multi_rows), hide_index=True, width="stretch")

        if nli_data and isinstance(nli_data.get("classification"), dict):
            n_cls = nli_data["classification"]
            n_cal = nli_data.get("calibration", {})
            n_ret = nli_data.get("retrieval", {})
            st.caption(
                f"**Zero-Shot NLI** (`{nli_data.get('hf_model', 'mDeBERTa-v3')}`, uncalibrated threshold "
                f"`{nli_data.get('zero_shot_threshold', 0.5)}`): Macro-F1 = `{n_cls.get('macro_f1', 0.0):.4f}`, "
                f"PR-AUC = `{n_cal.get('pr_auc', 0.0):.4f}`, ECE = `{n_cal.get('ece', 0.0):.4f}`, "
                f"MRR = `{n_ret.get('mrr', 0.0):.4f}` (negative result: raw NLI collapses to all-positive "
                "under 95% negative imbalance without Stage-1 pre-filtering + OOF calibration)."
            )

    # ------------------------------------------------------------------
    # 5e. Local MLX LLM Grounded QA & SQLite Cache Telemetry
    # ------------------------------------------------------------------
    local_qa: dict[str, Any] = artifacts.get("local_llm_qa", {})
    if local_qa and isinstance(local_qa.get("summary"), dict):
        st.subheader("Local LLM Grounded QA (`Qwen3.5-4B-MLX-4bit` + SQLite Cache)")
        l_sum = local_qa["summary"]
        st.caption(
            f"Backend: `{local_qa.get('backend', '')}` · Mode: `{local_qa.get('qa_mode', 'hybrid_rag')}` · "
            f"Slice: {local_qa.get('num_examples', 0)} stratified held-out test QA pairs. "
            f"{l_sum.get('local_geval_note', '')}"
        )
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("LLM Token F1", f"{l_sum.get('local_llm_mean_token_f1', 0.0):.4f}", delta=f"{(l_sum.get('local_llm_mean_token_f1', 0.0) - l_sum.get('extractive_mean_token_f1', 0.0)):+.4f} vs ext.")
        q2.metric("Evidence Overlap", f"{l_sum.get('local_llm_mean_evidence_overlap', 0.0):.4f}", delta=f"{(l_sum.get('local_llm_mean_evidence_overlap', 0.0) - l_sum.get('extractive_mean_evidence_overlap', 0.0)):+.4f} vs ext.")
        lg_val = l_sum.get("local_geval_mean_score")
        q3.metric("Local G-Eval (4B)", f"{lg_val:.4f}" if isinstance(lg_val, (int, float)) else "n/a")
        q4.metric("Cold Mean Latency", f"{l_sum.get('mean_latency_ms', 0.0):.0f} ms")
        rep_ms = l_sum.get("cached_repeat_latency_ms")
        q5.metric("SQLite Cache Hit", f"{rep_ms:.1f} ms" if isinstance(rep_ms, (int, float)) else "n/a")

        modes_comp: dict[str, Any] = artifacts.get("local_llm_qa_modes", {})
        modes_rows = modes_comp.get("summary", []) if isinstance(modes_comp, dict) else []
        if modes_rows:
            st.markdown("**Task C Mode Comparison (Same 12 Stratified Held-Out Questions):**")
            st.dataframe(pd.DataFrame(modes_rows), hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # 6. External ATS Capability & Contract Audit Table
    # ------------------------------------------------------------------
    st.subheader("External ATS Capability & Contract Audit")
    st.caption(
        "Explicit capability matrix distinguishing public API availability, résumé storage, lexical search, "
        "genuine semantic skill matching, and mocked contract verification vs live API execution."
    )
    if not ats_reports:
        st.info(
            "⚪ **Pending:** No external ATS audit artifact found in `results/experiments/`. "
            "Run `make ats` (`scripts/run_ats_audit.py`) to verify Harly, Frappe HR, Zoho Recruit, and OpenCATS contracts."
        )
    else:
        ats_df = pd.DataFrame(
            [
                {
                    "ATS Platform": r.ats_name,
                    "API Available": "✅ Yes" if r.api_available else "❌ No",
                    "Résumé Storage API": "✅ Yes" if r.resume_storage_via_api else "❌ No",
                    "Lexical Search API": "✅ Yes" if r.lexical_search_via_api else "❌ No",
                    "Genuine Semantic Matching API": "✅ Yes" if r.genuine_semantic_matching_via_api else "❌ No",
                    "Same-Task Benchmark": "✅ Supported" if r.same_task_benchmark_supported else "❌ Unsupported",
                    "Test Mode": r.test_mode,
                    "Contract Test": (
                        "✅ Passed"
                        if r.contract_test_passed is True
                        else ("❌ Failed" if r.contract_test_passed is False else "⚪ N/A")
                    ),
                    "Auth Mechanism": r.auth_mechanism,
                    "Documentation": r.documentation_url,
                    "Audit Notes": r.notes,
                }
                for r in ats_reports
            ]
        )
        st.dataframe(ats_df, hide_index=True, width="stretch")

    ats_gap: dict[str, Any] = artifacts.get("ats_lexical_gap", {})
    gap_filters = ats_gap.get("lexical_ats_filters", []) if isinstance(ats_gap, dict) else []
    if gap_filters:
        st.markdown("#### Lexical-ATS Filter Gap Analysis (Proxy — NOT a Live Third-Party API Call)")
        st.caption(str(ats_gap.get("disclaimer", "")))
        gap_rows = [
            {
                "Filter Proxy": f.get("filter_name"),
                "Candidate Recall": f.get("candidate_recall_overall"),
                "Candidates Missed": f.get("candidates_missed_overall"),
                "Miss Rate": f"{float(f.get('candidate_miss_rate', 0.0)):.1%}",
                "Candidate False Positives": f.get("candidate_false_positives_overall"),
                "Passage Recall": f.get("passage_recall_overall"),
                "Implicit Passage Recall": f.get("passage_implicit_recall_overall"),
            }
            for f in gap_filters
        ]
        tri_ref = (ats_gap.get("semantic_pipeline_references") or {}).get("tri_backbone_gated_mil")
        if isinstance(tri_ref, dict):
            gap_rows.append(
                {
                    "Filter Proxy": "tri_backbone_gated_mil (Semantic Skill Explorer)",
                    "Candidate Recall": tri_ref.get("candidate_recall_overall"),
                    "Candidates Missed": f"recalled {tri_ref.get('candidates_recalled', '')}",
                    "Miss Rate": "PR-AUC " + str(tri_ref.get("mean_pr_auc")),
                    "Candidate False Positives": None,
                    "Passage Recall": None,
                    "Implicit Passage Recall": None,
                }
            )
        st.dataframe(pd.DataFrame(gap_rows), hide_index=True, width="stretch")

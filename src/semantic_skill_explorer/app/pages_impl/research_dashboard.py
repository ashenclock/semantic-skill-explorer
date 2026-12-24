"""Page 4: Research Dashboard — Focused 5-Tab Scientific Hub (SOTA, ATS & AI-ATS Guide, Ablations, MIL/QA, Diagnostics)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from semantic_skill_explorer.app.ui_kit import (
    apply_plotly_theme,
    friendly_category,
    friendly_metric,
    friendly_model,
    pill_html,
    render_page_header,
)
from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    ATSCapabilityReport,
    ExperimentRecord,
    SplitManifest,
    TrainingRunSummary,
)

STATUS_BADGE_MAP: dict[str, str] = {
    "real_executed": "Executed",
    "completed": "Completed",
    "smoke_test": "Smoke Test",
    "pending": "Pending",
    "skipped": "Skipped",
}

AI_ATS_GUIDE_ROWS: list[dict[str, str]] = [
    {
        "Piattaforma": "Affinda",
        "Categoria": "HR-AI Parsing & Match API",
        "Matching Semantico AI": "Sì — parsing, normalizzazione e match score",
        "Trial / Sandbox": "Sandbox web + trial API 14gg + licenza Docker",
        "Come testare live": "Caricare CV sintetici italiani su API trial o container Docker affinda/resume-parser",
    },
    {
        "Piattaforma": "Textkernel / Sovren",
        "Categoria": "Enterprise HR-AI Search & Match",
        "Matching Semantico AI": "Sì — 29+ lingue + motore semantico",
        "Trial / Sandbox": "PoC demo via team commerciale",
        "Come testare live": "Richiedere credenziali di prova e inviare CV sintetici + JD italiane",
    },
    {
        "Piattaforma": "TechWolf Skill Engine",
        "Categoria": "Workforce Skill Intelligence",
        "Matching Semantico AI": "Sì — inferenza ontologica delle skill",
        "Trial / Sandbox": "Enterprise PoC (SaaS chiuso)",
        "Come testare live": "Proxy open-weight già testati su Colab T4 (JobBERT-v3 & ConTeXT-Skill)",
    },
    {
        "Piattaforma": "Lightcast Open Skills",
        "Categoria": "Skill Taxonomy API",
        "Matching Semantico AI": "Standardizzazione e normalizzazione skill",
        "Trial / Sandbox": "Account developer / tier licenziati",
        "Come testare live": "Mappare gli URI ESCO v1.2.0 italiani contro gli ID tassonomia Lightcast",
    },
    {
        "Piattaforma": "Greenhouse / Lever / Ashby / Manatal",
        "Categoria": "Commercial SaaS ATS",
        "Matching Semantico AI": "Solo AI in UI / marketplace (nessuna REST API a passaggio)",
        "Trial / Sandbox": "Sandbox partner / trial",
        "Come testare live": "Webhook (New Application) → Download PDF → Scorer AI esterno → Scorecard API",
    },
    {
        "Piattaforma": "srbhr/Resume-Matcher",
        "Categoria": "Open-Source Self-Hosted Matcher",
        "Matching Semantico AI": "Sì — embedding / LLM locale vs JD",
        "Trial / Sandbox": "Gratuito & Open-Source (locale/Docker)",
        "Come testare live": "Valutare coppie CV + JD sintetiche italiane (livello annuncio)",
    },
    {
        "Piattaforma": "VeriWorkly/ats-engine",
        "Categoria": "Open-Source ATS Simulator",
        "Matching Semantico AI": "Rubrica ATS deterministica CLI",
        "Trial / Sandbox": "Gratuito & Open-Source",
        "Come testare live": "Audit formattazione/keyword su CV sintetici italiani",
    },
]


def _extract_primary_metric(rec: ExperimentRecord) -> tuple[str, float | None]:
    for key in ("macro_f1", "f1_macro", "f1", "ndcg_at_5", "ndcg@5", "mrr", "token_f1", "geval_score"):
        val = rec.metrics.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return key, float(val)
    for key, val in rec.metrics.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return key, float(val)
    return "n/a", None


def _render_confusion_matrix(name: str, matrix_payload: Any) -> None:
    labels = ["Negativo (0)", "Positivo (1)"]
    arr: np.ndarray | None = None
    if isinstance(matrix_payload, dict):
        if all(k in matrix_payload for k in ("tn", "fp", "fn", "tp")):
            arr = np.array(
                [[matrix_payload["tn"], matrix_payload["fp"]], [matrix_payload["fn"], matrix_payload["tp"]]],
                dtype=float,
            )
        elif "matrix" in matrix_payload:
            arr = np.asarray(matrix_payload["matrix"], dtype=float)
            if isinstance(matrix_payload.get("labels"), list):
                labels = [str(x) for x in matrix_payload["labels"]]
    elif isinstance(matrix_payload, list):
        arr = np.asarray(matrix_payload, dtype=float)
    if arr is None or arr.ndim != 2:
        st.caption(f"Formato matrice di confusione non riconosciuto per {name}.")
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
        title=f"Matrice di confusione — {friendly_model(name)}",
        xaxis_title="Etichetta predetta",
        yaxis_title="Etichetta reale",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    st.plotly_chart(apply_plotly_theme(fig, height=350), width="stretch")


def _render_sota_tab(artifacts: dict[str, Any]) -> None:
    panel_report: dict[str, Any] = artifacts.get("panel_agreement_report") or {}
    blind_bench: dict[str, Any] = artifacts.get("blind_panel_benchmark") or {}
    sota_h2h: dict[str, Any] = artifacts.get("sota_head_to_head") or {}
    gated_ens_blind: dict[str, Any] = artifacts.get("gated_ensemble_blind") or {}
    sota_manifest: dict[str, Any] = artifacts.get("best_small_sota_manifest") or {}

    test_panel = panel_report.get("heldout_test_panel", {}) if isinstance(panel_report, dict) else {}
    dev_panel = panel_report.get("dev_candidate_panel", {}) if isinstance(panel_report, dict) else {}

    if test_panel:
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Test Fleiss' κ", f"{float(test_panel.get('fleiss_kappa_overall', 0.0)):.4f}")
        p2.metric("Positivi consenso", f"{int(test_panel.get('consensus_pos', 0)):,}")
        p3.metric("Dev Cohen's κ", f"{float(dev_panel.get('cohen_kappa', 0.0)):.4f}")
        p4.metric("Hard Negatives (dev)", f"{int(dev_panel.get('verified_hard_negative_pairs', 0)):,}")
        p5.metric("Coda revisione umana", f"{int(panel_report.get('human_review_queue_items', 0)):,}")

    raw_rows = list(sota_h2h.get("summary") or []) if isinstance(sota_h2h, dict) else []
    source_title = "SOTA Head-to-Head Leaderboard (Colab T4 · 25 CV held-out)"
    if not raw_rows:
        raw_rows = list(blind_bench.get("summary") or []) if isinstance(blind_bench, dict) else []
        source_title = "Blind 3-Agent Semantic Panel Benchmark (25 CV held-out)"
        ens_sum = (
            gated_ens_blind.get("gated_fusion_ensemble", {}).get("summary")
            if isinstance(gated_ens_blind, dict)
            else None
        )
        if isinstance(ens_sum, dict) and ens_sum.get("model_name") not in {r.get("model_name") for r in raw_rows}:
            raw_rows.append(ens_sum)

    if not raw_rows:
        st.info("Nessun artifact di benchmark sul pannello cieco disponibile.")
        return

    df = pd.DataFrame(raw_rows).dropna(subset=["pr_auc"]).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    if df.empty:
        st.info("Nessuna riga con PR-AUC valida trovata.")
        return

    if sota_manifest:
        mm = sota_manifest.get("blind_panel_metrics") or {}
        st.html(
            '<div style="margin:0.35rem 0 0.65rem 0;display:flex;flex-wrap:wrap;gap:0.35rem;align-items:center;">'
            + pill_html("Best Compact Model (≤300M)", "green")
            + pill_html(friendly_model(str(sota_manifest.get("model_name", ""))), "indigo")
            + pill_html(f"{float(sota_manifest.get('param_count_m', 0)):.0f}M params", "slate")
            + pill_html(f"PR-AUC {float(mm.get('pr_auc', 0.0)):.4f}", "indigo")
            + pill_html(f"Macro-F1 {float(mm.get('macro_f1', 0.0)):.4f}", "slate")
            + "</div>"
        )

    with st.container(border=True):
        st.markdown(f"##### {source_title}")
        st.html(
            '<div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin-bottom:0.2rem;">'
            + pill_html("Fine-Tuned Compact (≤300M)", "indigo")
            + pill_html("HR / MTEB Zero-Shot SOTA", "slate")
            + pill_html("Hybrid / Gated Ensemble", "green")
            + "</div>"
        )

        plot_df = df.iloc[::-1].copy()
        y_labels = [friendly_model(str(m)) for m in plot_df["model_name"]]
        colors = []
        for _, r in plot_df.iterrows():
            cat = str(r.get("category", ""))
            m = str(r.get("model_name", ""))
            if cat == "finetuned_compact" or "finetuned" in m or "best_small_sota" in m:
                colors.append("#4F46E5")
            elif cat in ("hr_domain_sota", "zero_shot_sota"):
                colors.append("#0EA5E9")
            elif cat == "hybrid_ensemble" or "hybrid" in m or "gated" in m:
                colors.append("#10B981")
            else:
                colors.append("#94A3B8")

        err_plus = None
        err_minus = None
        if "pr_auc_ci_high" in plot_df.columns and "pr_auc_ci_low" in plot_df.columns:
            err_plus = (plot_df["pr_auc_ci_high"] - plot_df["pr_auc"]).clip(lower=0).fillna(0.0).tolist()
            err_minus = (plot_df["pr_auc"] - plot_df["pr_auc_ci_low"]).clip(lower=0).fillna(0.0).tolist()

        pr_vals = plot_df["pr_auc"].astype(float).tolist()
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=y_labels,
                x=pr_vals,
                orientation="h",
                name="PR-AUC (95% CI)",
                marker=dict(color=colors),
                error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, color="#334155") if err_plus else None,
                text=[f"{v:.3f}" if v >= 0.22 else "" for v in pr_vals],
                textposition="inside",
                insidetextanchor="start",
                textfont=dict(color="#FFFFFF", size=10.5, family="Inter, sans-serif"),
                hovertemplate="<b>%{y}</b><br>PR-AUC: %{x:.4f}<extra></extra>",
            )
        )
        if "macro_f1" in plot_df.columns:
            fig.add_trace(
                go.Scatter(
                    y=y_labels,
                    x=plot_df["macro_f1"].astype(float),
                    mode="markers",
                    name="Macro-F1",
                    marker=dict(color="#0F172A", size=9, symbol="diamond"),
                    hovertemplate="<b>%{y}</b><br>Macro-F1: %{x:.4f}<extra></extra>",
                )
            )
        fig.update_layout(
            xaxis_title="Score (25 CV held-out · 2,106 coppie · bootstrap raggruppato 1,000 repliche)",
            xaxis=dict(range=[0, 1.02]),
            margin=dict(l=12, r=24, t=34, b=42),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        )
        st.plotly_chart(apply_plotly_theme(fig, height=max(360, len(df) * 30 + 80)), width="stretch")

    st.caption(
        "Etichette silver del pannello cieco a 3 agenti (`llm_panel_consensus_v1`), "
        "rigorosamente separate dal file `human_gold_annotations.csv`."
    )

    display_rows = []
    for _, r in df.iterrows():
        ci_txt = (
            f"[{float(r['pr_auc_ci_low']):.3f}, {float(r['pr_auc_ci_high']):.3f}]"
            if pd.notna(r.get("pr_auc_ci_low")) and pd.notna(r.get("pr_auc_ci_high"))
            else "—"
        )
        params_val = r.get("param_count_m")
        params_txt = f"{float(params_val):.0f}M" if pd.notna(params_val) and float(params_val) > 0 else "Lexical"
        m_raw = str(r.get("model_name", ""))
        display_rows.append(
            {
                "Modello": friendly_model(m_raw),
                "Categoria": friendly_category(str(r.get("category", "")), model_name=m_raw),
                "Taglia": params_txt,
                "PR-AUC": float(r["pr_auc"]),
                "95% CI": ci_txt,
                "Macro-F1": float(r["macro_f1"]) if pd.notna(r.get("macro_f1")) else 0.0,
                "Cal. Pos-F1": float(r["f1_pos_cal_f1"]) if pd.notna(r.get("f1_pos_cal_f1")) else None,
                "Impl. Rec (F2)": float(r["implicit_recall_cal_f2"]) if pd.notna(r.get("implicit_recall_cal_f2")) else None,
                "nDCG@5": float(r["ndcg@5"]) if pd.notna(r.get("ndcg@5")) else None,
                "MRR": float(r["mrr"]) if pd.notna(r.get("mrr")) else None,
            }
        )
    st.dataframe(
        pd.DataFrame(display_rows),
        hide_index=True,
        width="stretch",
        column_config={
            "PR-AUC": st.column_config.ProgressColumn("PR-AUC", format="%.4f", min_value=0.0, max_value=1.0),
            "Macro-F1": st.column_config.NumberColumn("Macro-F1", format="%.4f"),
            "Cal. Pos-F1": st.column_config.NumberColumn("Cal. Pos-F1", format="%.4f"),
            "Impl. Rec (F2)": st.column_config.NumberColumn("Impl. Rec (F2)", format="%.3f"),
            "nDCG@5": st.column_config.NumberColumn("nDCG@5", format="%.4f"),
            "MRR": st.column_config.NumberColumn("MRR", format="%.4f"),
        },
    )

    errors_log = sota_h2h.get("errors") if isinstance(sota_h2h, dict) else None
    if errors_log:
        with st.expander(f"Modelli HF saltati / incompatibili ({len(errors_log)})"):
            for k, v in errors_log.items():
                st.caption(f"**{k}**: {v}")

    gate_by_skill = (
        gated_ens_blind.get("gated_fusion_ensemble", {}).get("gate_weights", {}).get("by_skill", {})
        if isinstance(gated_ens_blind, dict)
        else {}
    )
    if gate_by_skill:
        with st.expander("Pesi Context-Gated Fusion (per competenza ESCO)"):
            st.dataframe(
                pd.DataFrame.from_dict(gate_by_skill, orient="index").reset_index(names=["Competenza ESCO"]),
                hide_index=True,
                width="stretch",
            )


def _render_ats_tab(artifacts: dict[str, Any]) -> None:
    ats_reports: list[ATSCapabilityReport] = artifacts.get("ats_reports", [])
    ats_gap: dict[str, Any] = artifacts.get("ats_lexical_gap") or {}

    st.html(
        '<div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.25rem;">'
        '<span style="font-size:1.15rem;font-weight:700;color:#0F172A;">Divario dei filtri ATS lessicali</span>'
        + pill_html("Simulation Proxy · Not Live Vendor API", "amber")
        + "</div>"
    )
    st.caption(
        "Quota di coppie reali (candidato, skill) mancate su 65 casi positivi (25 CV italiani held-out)."
    )
    gap_filters = ats_gap.get("lexical_ats_filters", []) if isinstance(ats_gap, dict) else []
    tri_ref = (ats_gap.get("semantic_pipeline_references") or {}).get("tri_backbone_gated_mil")
    if gap_filters:
        bar_labels = []
        miss_rates = []
        bar_colors = []
        for f in gap_filters:
            nm = "SQL-LIKE Canonico" if "sql" in str(f.get("filter_name")) else "Booleano Espanso"
            bar_labels.append(nm)
            miss_rates.append(float(f.get("candidate_miss_rate", 0.0)) * 100.0)
            bar_colors.append("#EF4444" if "sql" in nm.lower() else "#F59E0B")
        if isinstance(tri_ref, dict) and tri_ref.get("candidate_recall_overall") is not None:
            bar_labels.append("Tri-Backbone Gated MIL")
            miss_rates.append((1.0 - float(tri_ref["candidate_recall_overall"])) * 100.0)
            bar_colors.append("#10B981")

        fig_gap = go.Figure(
            data=[
                go.Bar(
                    x=bar_labels,
                    y=miss_rates,
                    marker_color=bar_colors,
                    text=[f"{v:.1f}%" for v in miss_rates],
                    textposition="outside",
                )
            ]
        )
        fig_gap.update_layout(
            yaxis_title="% candidati mancati (↓ meglio)",
            yaxis=dict(range=[0, 82]),
            margin=dict(l=20, r=20, t=22, b=28),
        )
        st.plotly_chart(apply_plotly_theme(fig_gap, height=260), width="stretch")

    st.markdown("#### API REST ATS open-source / SaaS verificate")
    if not ats_reports:
        st.info("Nessun audit ATS trovato. Esegui `make ats`.")
    else:
        ats_df = pd.DataFrame(
            [
                {
                    "ATS": r.ats_name,
                    "REST API": "Sì" if r.api_available else "No",
                    "Storage CV": "Sì" if r.resume_storage_via_api else "No",
                    "Ricerca lessicale": "Sì" if r.lexical_search_via_api else "No",
                    "API semantica passaggi": "Sì" if r.genuine_semantic_matching_via_api else "No",
                    "Same-Task Benchmark": "Supportato" if r.same_task_benchmark_supported else "Non supportato",
                    "Verifica": r.test_mode,
                    "Note": r.notes,
                }
                for r in ats_reports
            ]
        )
        st.dataframe(ats_df, hide_index=True, width="stretch")

    st.markdown("#### Piattaforme ATS / HR-AI reali con AI — come testarle live")
    st.caption(
        "Usare esclusivamente CV sintetici e credenziali fornite via variabili d'ambiente (.env mai committato)."
    )
    st.dataframe(pd.DataFrame(AI_ATS_GUIDE_ROWS), hide_index=True, width="stretch")


def _render_tracks_and_ablations_tab(artifacts: dict[str, Any]) -> None:
    records: list[ExperimentRecord] = artifacts.get("experiment_records", [])
    ablation_rows: list[dict[str, Any]] = artifacts.get("ablation_rows", [])
    cal_report: dict[str, Any] = artifacts.get("calibration_report") or {}

    if not records:
        st.info("Nessun benchmark storico trovato in results/experiments/.")
    else:
        f1, f2, f3 = st.columns(3)
        selected_task = f1.selectbox("Task", ["all", *sorted({r.task for r in records})], key="dash_task_filter")
        selected_split = f2.selectbox("Split", ["all", *sorted({r.split for r in records})], key="dash_split_filter")
        selected_source = f3.selectbox("Origine etichette", ["all", *sorted({r.label_source for r in records})], key="dash_source_filter")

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
            rows.append(
                {
                    "Stato": STATUS_BADGE_MAP.get(rec.execution_status, rec.execution_status),
                    "Percorso": "Corso LC" if rec.track == "university" else "Ricerca",
                    "Modello": friendly_model(rec.model_name),
                    "Task": rec.task,
                    "Split": rec.split,
                    "Origine": rec.label_source,
                    "Metrica": friendly_metric(m_name),
                    "Score": round(m_val, 4) if m_val is not None else None,
                    "Latenza (ms)": round(rec.latency_ms_per_query, 1),
                }
            )
        df_metrics = pd.DataFrame(rows)
        plot_df = df_metrics.dropna(subset=["Score"]).copy()

        if not plot_df.empty:
            ch1, ch2 = st.columns(2)
            with ch1:
                fig_bar = px.bar(
                    plot_df,
                    x="Modello",
                    y="Score",
                    color="Percorso",
                    barmode="group",
                    hover_data=["Task", "Split", "Metrica"],
                    title="Benchmark storico per percorso (v1 + MLX)",
                    color_discrete_map={"Corso LC": "#F59E0B", "Ricerca": "#4F46E5"},
                )
                fig_bar.update_layout(xaxis_tickangle=-25, margin=dict(l=10, r=10, t=48, b=40))
                st.plotly_chart(apply_plotly_theme(fig_bar, height=360), width="stretch")
            with ch2:
                fig_lat = px.scatter(
                    plot_df,
                    x="Latenza (ms)",
                    y="Score",
                    color="Percorso",
                    symbol="Split",
                    hover_name="Modello",
                    title="Qualità vs Latenza query",
                    color_discrete_map={"Corso LC": "#F59E0B", "Ricerca": "#4F46E5"},
                )
                fig_lat.update_traces(marker=dict(size=11))
                st.plotly_chart(apply_plotly_theme(fig_lat, height=360), width="stretch")

        with st.expander("Tabelle dettagliate (Corso LC vs Ricerca)", expanded=False):
            st.markdown("**Corso LC (Keyword, TF-IDF, Word2Vec)**")
            st.dataframe(df_metrics[df_metrics["Percorso"] == "Corso LC"], hide_index=True, width="stretch")
            st.markdown("**Percorso Ricerca (BM25, Dense, Hybrid, Contrastive, MLX)**")
            st.dataframe(df_metrics[df_metrics["Percorso"] == "Ricerca"], hide_index=True, width="stretch")

    st.markdown("### Ablation study controllata")
    if ablation_rows:
        ab_df = pd.DataFrame(ablation_rows)
        flat_cols = [c for c in ab_df.columns if not ab_df[c].apply(lambda v: isinstance(v, (dict, list))).any()]
        if not flat_cols:
            st.info("Nessuna colonna tabellare piatta disponibile per l'ablation.")
            return
        delta_cols = [
            c
            for c in flat_cols
            if c.startswith("delta_")
            and c not in ("delta_ci_low", "delta_ci_high", "delta_std")
            and pd.api.types.is_numeric_dtype(ab_df[c])
        ]
        label_col = next((c for c in ("ablation_id", "title", "model_name") if c in flat_cols), flat_cols[0])
        if delta_cols:
            metric_col = st.selectbox(
                "Metrica delta",
                options=delta_cols,
                format_func=friendly_metric,
                key="ablation_metric_col",
            )
            plot_ab = ab_df.dropna(subset=[metric_col]).copy()
            fig_delta = px.bar(
                plot_ab,
                x=label_col,
                y=metric_col,
                color=metric_col,
                color_continuous_scale=["#EF4444", "#CBD5E1", "#10B981"],
                title=f"Delta ablation ({friendly_metric(metric_col)})",
            )
            fig_delta.update_layout(xaxis_tickangle=-20)
            st.plotly_chart(apply_plotly_theme(fig_delta, height=340), width="stretch")
        with st.expander("Tabella grezza ablation", expanded=False):
            st.dataframe(ab_df[flat_cols], hide_index=True, width="stretch")
    else:
        st.info("Nessun artifact di ablation trovato.")

    cal_models = cal_report.get("models", {}) if isinstance(cal_report, dict) else {}
    if cal_models:
        st.markdown("### Calibrazione probabilistica out-of-fold (Platt)")
        cal_rows = [
            {
                "Modello": friendly_model(m_name),
                "PR-AUC": m_data.get("pr_auc"),
                "Brier": m_data.get("brier_score"),
                "ECE": m_data.get("ece"),
                "F1 Pos-F1": m_data.get("operating_points", {}).get("balanced_f1", {}).get("f1_pos"),
                "F2 Impl. Recall": m_data.get("operating_points", {}).get("high_recall_f2", {}).get("implicit_recall"),
                "F0.5 Precision": m_data.get("operating_points", {}).get("high_precision_f05", {}).get("precision_pos"),
            }
            for m_name, m_data in cal_models.items()
        ]
        st.dataframe(pd.DataFrame(cal_rows), hide_index=True, width="stretch")


def _render_mil_and_qa_tab(artifacts: dict[str, Any]) -> None:
    mil_data: dict[str, Any] = artifacts.get("gated_attention_mil") or {}
    gated_blind: dict[str, Any] = artifacts.get("gated_ensemble_blind") or {}
    nli_data: dict[str, Any] = artifacts.get("zero_shot_nli") or {}
    local_qa: dict[str, Any] = artifacts.get("local_llm_qa") or {}
    modes_comp: dict[str, Any] = artifacts.get("local_llm_qa_modes") or {}

    mil_blind_multi = gated_blind.get("gated_attention_mil_blind_panel", {}) if isinstance(gated_blind, dict) else {}
    if mil_blind_multi:
        st.markdown("### Multi-Backbone Gated Attention MIL (25 CV held-out)")
        multi_rows = [
            {
                "Backbone": info.get("backbone_name", k),
                "Dim": info.get("embedding_dim"),
                "Mean PR-AUC": info.get("mean_pr_auc"),
                "Mean Macro-F1": info.get("mean_macro_f1"),
                "Leadership": info.get("skills", {}).get("leadership", {}).get("calibration", {}).get("pr_auc"),
                "Teamwork": info.get("skills", {}).get("teamwork", {}).get("calibration", {}).get("pr_auc"),
                "Problem Solving": info.get("skills", {}).get("problem_solving", {}).get("calibration", {}).get("pr_auc"),
            }
            for k, info in mil_blind_multi.items()
        ]
        st.dataframe(pd.DataFrame(multi_rows), hide_index=True, width="stretch")

    mil_skills = mil_data.get("skills", {}) if isinstance(mil_data, dict) else {}
    if mil_skills:
        with st.expander("Storico v1 Single-Backbone MIL (BGE-M3)", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Competenza ESCO": sid,
                            "PR-AUC": round(float(info.get("calibration", {}).get("pr_auc", 0.0)), 4),
                            "Micro-F1": round(float(info.get("classification", {}).get("micro_f1", 0.0)), 4),
                            "Recall": round(float(info.get("classification", {}).get("recall_pos", 0.0)), 4),
                        }
                        for sid, info in mil_skills.items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

    if local_qa and isinstance(local_qa.get("summary"), dict):
        st.markdown("### QA grounded locale (Qwen3.5-4B-MLX-4bit + cache SQLite)")
        l_sum = local_qa["summary"]
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("LLM Token F1", f"{float(l_sum.get('local_llm_mean_token_f1', 0.0)):.4f}")
        q2.metric("Evidence Overlap", f"{float(l_sum.get('local_llm_mean_evidence_overlap', 0.0)):.4f}")
        lg_val = l_sum.get("local_geval_mean_score")
        q3.metric("Local G-Eval (4B)", f"{float(lg_val):.4f}" if isinstance(lg_val, (int, float)) else "n/d")
        rep_ms = l_sum.get("cached_repeat_latency_ms")
        q4.metric("Cache Hit SQLite", f"{float(rep_ms):.1f} ms" if isinstance(rep_ms, (int, float)) else "n/d")

    modes_rows = modes_comp.get("summary", []) if isinstance(modes_comp, dict) else []
    if modes_rows:
        st.dataframe(pd.DataFrame(modes_rows), hide_index=True, width="stretch")

    if nli_data and isinstance(nli_data.get("classification"), dict):
        n_cls = nli_data["classification"]
        n_cal = nli_data.get("calibration", {})
        st.info(
            f"**Risultato negativo — Zero-Shot NLI ({nli_data.get('hf_model', 'mDeBERTa-v3')}, soglia 0.5):** "
            f"Macro-F1 {float(n_cls.get('macro_f1', 0.0)):.4f}, PR-AUC {float(n_cal.get('pr_auc', 0.0)):.4f}, "
            f"ECE {float(n_cal.get('ece', 0.0)):.4f}."
        )


def _render_diagnostics_tab(artifacts: dict[str, Any]) -> None:
    training_runs: list[TrainingRunSummary] = artifacts.get("training_runs", [])
    sota_train: dict[str, Any] = artifacts.get("sota_training_summaries") or {}
    confusion_matrices: dict[str, Any] = artifacts.get("confusion_matrices", {})

    st.markdown("### Cronologia training Colab T4 / locale")
    combined_runs: list[dict[str, Any]] = [r.model_dump() for r in training_runs]
    for name, info in sota_train.items():
        if isinstance(info, dict):
            row = dict(info)
            row["run_id"] = row.get("run_id") or name
            combined_runs.append(row)

    if not combined_runs:
        st.info("Nessun riepilogo di training disponibile.")
    else:
        idx = st.selectbox(
            "Seleziona run",
            options=list(range(len(combined_runs))),
            format_func=lambda i: (
                f"{combined_runs[i].get('run_id', '')} · "
                f"{friendly_model(str(combined_runs[i].get('model_name', '')))} ({combined_runs[i].get('device', '')})"
            ),
            key="dash_train_run_select",
        )
        run = combined_runs[idx]
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Stato", str(run.get("status", "")).title())
        t2.metric("Device / AMP", f"{run.get('device', '')} · {run.get('mixed_precision', '')}")
        t3.metric("Tempo", f"{float(run.get('elapsed_seconds', 0.0)):.1f} s")
        vram = run.get("peak_vram_mb")
        rss = run.get("peak_rss_mb")
        t4.metric("Memoria picco", f"{float(vram):.0f} MB VRAM" if vram else (f"{float(rss):.0f} MB RSS" if rss else "n/d"))

        loss_hist = run.get("loss_history") or []
        val_hist = run.get("val_metric_history") or []
        if loss_hist:
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(
                    x=list(range(1, len(loss_hist) + 1)),
                    y=loss_hist,
                    mode="lines+markers",
                    name="Train Loss",
                    line=dict(color="#4F46E5", width=2.5),
                )
            )
            if val_hist:
                fig_loss.add_trace(
                    go.Scatter(
                        x=list(range(1, len(val_hist) + 1)),
                        y=val_hist,
                        mode="lines+markers",
                        name="Val Separation",
                        yaxis="y2",
                        line=dict(color="#10B981", width=2.5, dash="dot"),
                    )
                )
                fig_loss.update_layout(yaxis2=dict(title="Validation Metric", overlaying="y", side="right"))
            fig_loss.update_layout(title="Curva di training contrastivo", xaxis_title="Epoca", yaxis_title="Loss")
            st.plotly_chart(apply_plotly_theme(fig_loss, height=340), width="stretch")

    st.markdown("### Matrici di confusione (classificazione evidenze)")
    if confusion_matrices:
        cm_key = st.selectbox("Seleziona modello", options=list(confusion_matrices.keys()), key="dash_cm_select")
        _render_confusion_matrix(cm_key, confusion_matrices[cm_key])
    else:
        st.info("Nessuna matrice di confusione salvata.")


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render Page 4: Streamlined 5-Tab Research Dashboard."""
    records: list[ExperimentRecord] = artifacts.get("experiment_records", [])
    split_manifest: SplitManifest | None = data.get("split_manifest")
    gold_annotations: list[AnnotationRecord] = data.get("human_gold_annotations", [])
    silver_annotations: list[AnnotationRecord] = data.get("silver_annotations", [])

    badges: list[tuple[str, str]] = [
        ("Zero metriche fabricate", "green"),
        (f"{sum(1 for r in records if r.execution_status == 'real_executed')} run eseguite", "indigo"),
    ]
    if split_manifest is not None:
        badges.append((f"{split_manifest.total_resumes} CV · {len(split_manifest.dev_resume_ids)} dev / {len(split_manifest.test_resume_ids)} test", "slate"))
        if split_manifest.zero_leakage_verified:
            badges.append(("Zero-Leakage verificato", "green"))
    badges.append((f"Gold umani: {len(gold_annotations)}", "amber"))
    badges.append((f"Silver AI: {len(silver_annotations):,}", "slate"))

    render_page_header(
        "Research Dashboard",
        "Risultati verificabili eseguiti su Google Colab T4 e cache locale: confronto SOTA head-to-head, "
        "audit ATS, ablazioni controllate e diagnostica di training.",
        badges=badges,
    )

    t_sota, t_ats, t_tracks, t_mil, t_diag = st.tabs(
        [
            "SOTA & Blind Panel",
            "External ATS & AI-ATS Guide",
            "Tracks & Ablations",
            "MIL & Local LLM QA",
            "Training & Diagnostics",
        ]
    )
    with t_sota:
        _render_sota_tab(artifacts)
    with t_ats:
        _render_ats_tab(artifacts)
    with t_tracks:
        _render_tracks_and_ablations_tab(artifacts)
    with t_mil:
        _render_mil_and_qa_tab(artifacts)
    with t_diag:
        _render_diagnostics_tab(artifacts)

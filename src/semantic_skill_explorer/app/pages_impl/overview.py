"""Page 0: Executive Overview — Platform Entry Point, Headline SOTA KPIs & Guided Workflows."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from semantic_skill_explorer.app.state import has_disk_embedding_cache
from semantic_skill_explorer.app.ui_kit import (
    apply_plotly_theme,
    friendly_category,
    friendly_model,
    pill_html,
    render_page_header,
)
from semantic_skill_explorer.schemas import PassageRecord, SkillDefinition, SplitManifest


def _pick_headline_benchmark(artifacts: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    sota = artifacts.get("sota_head_to_head") or {}
    if isinstance(sota, dict) and sota.get("summary"):
        return list(sota["summary"]), "SOTA Head-to-Head (Blind 25-CV Panel)"
    blind = artifacts.get("blind_panel_benchmark") or {}
    if isinstance(blind, dict) and blind.get("summary"):
        return list(blind["summary"]), "Blind 3-Agent Semantic Panel (25 Held-Out CVs)"
    return [], "Pending Benchmark"


def _compute_implicit_share(test_panel: dict[str, Any]) -> float | None:
    total_pos = test_panel.get("consensus_pos")
    if not isinstance(total_pos, (int, float)) or total_pos <= 0:
        return None
    by_skill = test_panel.get("by_skill")
    if isinstance(by_skill, dict) and by_skill:
        implicit_sum = sum(
            int(info.get("implicit", 0))
            for info in by_skill.values()
            if isinstance(info, dict)
        )
        if implicit_sum > 0:
            return implicit_sum / float(total_pos)
    return None


def _build_overview_chart(rows: list[dict[str, Any]]) -> go.Figure | None:
    if not rows:
        return None
    df = pd.DataFrame(rows).copy()
    if "pr_auc" not in df.columns or "model_name" not in df.columns:
        return None
    df = df.dropna(subset=["pr_auc"]).sort_values("pr_auc", ascending=False).head(10).iloc[::-1]
    labels = [friendly_model(str(m)) for m in df["model_name"]]
    colors = []
    for _, r in df.iterrows():
        m = str(r["model_name"])
        cat = str(r.get("category", ""))
        if cat == "finetuned_compact" or "finetuned" in m or "best_small_sota" in m:
            colors.append("#4F46E5")
        elif cat in ("hr_domain_sota", "zero_shot_sota"):
            colors.append("#0EA5E9")
        elif cat == "hybrid_ensemble" or "hybrid" in m or "gated" in m:
            colors.append("#10B981")
        else:
            colors.append("#94A3B8")

    pr_vals = df["pr_auc"].astype(float).tolist()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=pr_vals,
            orientation="h",
            name="PR-AUC",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.3f}" for v in pr_vals],
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(color="#FFFFFF", size=11, family="Inter, sans-serif"),
            hovertemplate="<b>%{y}</b><br>PR-AUC: %{x:.4f}<extra></extra>",
        )
    )
    if "macro_f1" in df.columns:
        fig.add_trace(
            go.Scatter(
                y=labels,
                x=df["macro_f1"].astype(float),
                mode="markers",
                name="Macro-F1",
                marker=dict(color="#0F172A", size=9, symbol="diamond"),
                hovertemplate="<b>%{y}</b><br>Macro-F1: %{x:.4f}<extra></extra>",
            )
        )
    fig.update_layout(
        xaxis_title="Score (25 Held-Out Italian CVs · 2,106 pairs)",
        xaxis=dict(range=[0, 1.0]),
        margin=dict(l=8, r=18, t=34, b=46),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
    )
    return apply_plotly_theme(fig, height=375)


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render the executive Overview home page."""
    split_manifest: SplitManifest | None = data.get("split_manifest")
    passages: list[PassageRecord] = data.get("passages", [])
    skills: list[SkillDefinition] = data.get("skills", [])
    config: dict[str, Any] = data.get("config", {})
    panel_report: dict[str, Any] = artifacts.get("panel_agreement_report") or {}
    ats_gap: dict[str, Any] = artifacts.get("ats_lexical_gap") or {}
    sota_manifest: dict[str, Any] = artifacts.get("best_small_sota_manifest") or {}
    pages: dict[str, Any] = st.session_state.get("_sse_pages", {})
    sota_cached = has_disk_embedding_cache("best_small_sota", config)

    render_page_header(
        "Semantic Skill Explorer",
        "Piattaforma di ricerca per estrazione semantica di evidenze comportamentali, "
        "retrieval e question answering grounded su curricula italiani (JobResQA + ESCO v1.2.0).",
        badges=[
            ("JobResQA IT · 105 CV", "indigo"),
            ("Zero-Leakage Splits", "green"),
            ("ESCO v1.2.0", "slate"),
            ("Research Only · Non-Diagnostic", "amber"),
        ],
    )

    bench_rows, bench_label = _pick_headline_benchmark(artifacts)
    top_model = (
        max(bench_rows, key=lambda r: float(r.get("pr_auc") or 0.0))
        if bench_rows
        else None
    )
    test_panel = panel_report.get("heldout_test_panel", {}) if isinstance(panel_report, dict) else {}
    fleiss_k = test_panel.get("fleiss_kappa_overall")
    implicit_share = _compute_implicit_share(test_panel)

    sql_miss = None
    for f_row in ats_gap.get("lexical_ats_filters") or []:
        if f_row.get("filter_name") == "ats_sql_like_canonical":
            sql_miss = f_row.get("candidate_miss_rate")
            break
    mil_ref = (ats_gap.get("semantic_pipeline_references") or {}).get("tri_backbone_gated_mil") or {}
    mil_recall = mil_ref.get("candidate_recall_overall")

    # 4 crisp headline KPI cards (static sub-labels without misleading trend arrows)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        if top_model is not None:
            m_name = friendly_model(str(top_model.get("model_name", "")))
            st.metric(
                "Best Model · PR-AUC",
                f"{float(top_model.get('pr_auc', 0.0)):.3f}",
                delta=f"Macro-F1 {float(top_model.get('macro_f1', 0.0)):.3f}",
                delta_color="off",
                help=f"Top performer on {bench_label}: {m_name}",
            )
        else:
            st.metric("Best Model · PR-AUC", "Pending")
    with k2:
        if isinstance(fleiss_k, (int, float)):
            delta_txt = f"{implicit_share:.1%} implicit evidence" if implicit_share is not None else "3 independent raters"
            st.metric("Blind Panel Reliability", f"κ = {fleiss_k:.4f}", delta=delta_txt, delta_color="off")
        else:
            st.metric("Blind Panel Reliability", "Pending")
    with k3:
        if isinstance(sql_miss, (int, float)):
            if isinstance(mil_recall, (int, float)):
                mil_miss = 1.0 - float(mil_recall)
                diff_pp = (mil_miss - float(sql_miss)) * 100.0
                delta_ats = f"MIL: {mil_miss:.1%} missed ({diff_pp:+.1f} pp)"
            else:
                delta_ats = "SQL-LIKE lexical proxy"
            st.metric("Lexical-ATS Miss Rate", f"{sql_miss:.1%}", delta=delta_ats, delta_color="off")
        else:
            st.metric("Lexical-ATS Miss Rate", "Pending")
    with k4:
        n_cvs = split_manifest.total_resumes if split_manifest else 0
        n_test = len(split_manifest.test_resume_ids) if split_manifest else 0
        st.metric(
            "Corpus (Italian CVs)",
            f"{n_cvs} CVs",
            delta=f"{len(passages):,} passages · {n_test} test",
            delta_color="off",
        )

    st.markdown("### Percorsi Rapidi")
    w1, w2, w3, w4 = st.columns(4)
    workflows = [
        (
            w1,
            "Spazio Semantico & Upload",
            "Esplora 2D/3D (PCA/UMAP), carica un CV in PDF o TXT e verifica i vicini nello spazio originale.",
            "semantic_space",
            "Apri Explorer",
        ),
        (
            w2,
            "Grafo delle Evidenze",
            "Collega CV, passaggi, indicatori comportamentali e competenze ESCO con citazioni testuali.",
            "skill_graph",
            "Esplora Grafo",
        ),
        (
            w3,
            "Ricerca & QA Grounded",
            "Confronta metodi lessicali, semantici e ibridi e interroga i CV con risposte citate in cache.",
            "search_qa",
            "Avvia Ricerca",
        ),
        (
            w4,
            "SOTA, ATS & Annotazione",
            "Analizza il confronto SOTA su Colab T4, il divario ATS e la coda di revisione per psicologi.",
            "research_dashboard",
            "Apri Dashboard",
        ),
    ]
    for col, title, desc, page_key, btn_label in workflows:
        with col:
            with st.container(border=True, height=188):
                st.markdown(f"**{title}**")
                st.caption(desc)
                if st.button(btn_label, key=f"ov_go_{page_key}", width="stretch"):
                    target = pages.get(page_key)
                    if target is not None:
                        st.switch_page(target)

    left_c, right_c = st.columns([1.65, 1.0])
    with left_c:
        with st.container(border=True):
            st.markdown("##### Top Models on 25 Held-Out Italian CVs")
            st.html(
                '<div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin-bottom:0.2rem;">'
                + pill_html("Fine-Tuned Compact", "indigo")
                + pill_html("Zero-Shot SOTA", "slate")
                + pill_html("Hybrid / Ensemble", "green")
                + "</div>"
            )
            fig = _build_overview_chart(bench_rows)
            if fig is not None:
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("Nessun benchmark caricato.")

    with right_c:
        with st.container(border=True):
            if sota_manifest:
                st.markdown("#### Best Compact SOTA (Downloaded)")
                m_metrics = sota_manifest.get("blind_panel_metrics") or {}
                cache_pill = pill_html("Local Cache Ready", "green") if sota_cached else pill_html("Colab Export", "amber")
                st.html(
                    cache_pill
                    + " "
                    + pill_html(f"{float(sota_manifest.get('param_count_m', 0)):.0f}M params", "indigo")
                )
                st.markdown(f"**{friendly_model(str(sota_manifest.get('model_name', 'best_small_sota')))}**")
                st.caption(f"Backbone: `{sota_manifest.get('base_model', '')}`")
                st.markdown(
                    f"- **PR-AUC:** `{float(m_metrics.get('pr_auc', 0.0)):.4f}`\n"
                    f"- **Macro-F1:** `{float(m_metrics.get('macro_f1', 0.0)):.4f}`\n"
                    f"- **nDCG@5:** `{float(m_metrics.get('ndcg@5', 0.0)):.4f}`\n"
                    f"- **Cache:** 3,342 passaggi pre-calcolati su Colab T4"
                )
            elif top_model is not None:
                st.markdown("#### Top Benchmarked Model (Colab T4)")
                m_name = str(top_model.get("model_name", ""))
                cat_lbl = friendly_category(str(top_model.get("category", "")), model_name=m_name)
                st.html(pill_html(cat_lbl, "indigo") + " " + pill_html("Colab T4 Verified", "green"))
                st.markdown(f"**{friendly_model(m_name)}**")
                st.markdown(
                    f"- **PR-AUC:** `{float(top_model.get('pr_auc', 0.0)):.4f}`\n"
                    f"- **Macro-F1:** `{float(top_model.get('macro_f1', 0.0)):.4f}`\n"
                    f"- **nDCG@5:** `{float(top_model.get('ndcg@5', 0.0)):.4f}`"
                )
            else:
                st.caption("Avvia il job Colab SOTA per popolare il manifest del modello vincitore.")

            st.divider()
            st.markdown("**Competenze ESCO v1.2.0 Attive**")
            skill_pills = " ".join(pill_html(s.preferred_label_it, "slate") for s in skills)
            st.html(skill_pills or "<em>Nessuna competenza caricata</em>")
            st.caption(
                "Tutti i benchmark neurali girano su GPU Google Colab T4; "
                "l'app carica embedding e risposte da cache su disco per navigazione istantanea."
            )

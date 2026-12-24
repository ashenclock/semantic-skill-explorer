"""Shared SaaS-grade design system and formatting helpers for Semantic Skill Explorer."""

from __future__ import annotations

import html
from typing import Iterable

import plotly.graph_objects as go
import streamlit as st

FRIENDLY_MODEL_NAMES: dict[str, str] = {
    "best_small_sota": "Best Small SOTA (Fine-Tuned)",
    "finetuned_v2_hardneg": "Fine-Tuned IT BERT v2 (110M)",
    "finetuned_v2_hardneg_110m": "Fine-Tuned IT BERT v2 (110M)",
    "finetuned_e5_base_hardneg_278m": "Fine-Tuned E5-Base (278M)",
    "finetuned_italian_biencoder": "Fine-Tuned IT BERT (110M)",
    "hybrid_rrf_v2": "Hybrid RRF (BM25 + v2)",
    "hybrid_rrf_v2_rerank": "Hybrid RRF + BGE-Reranker",
    "hybrid_rrf_bge_m3": "Hybrid RRF (BM25 + BGE-M3)",
    "hybrid_rrf": "Hybrid RRF (BM25 + Dense)",
    "hybrid_rrf_rerank": "Hybrid RRF + Cross-Encoder",
    "gated_fusion_ensemble": "Context-Gated Fusion Ensemble",
    "techwolf_jobbert_v3": "TechWolf JobBERT-v3 (278M)",
    "techwolf_context_skill": "TechWolf ConTeXT-Skill (110M)",
    "qwen3_embedding_0.6b": "Qwen3-Embedding-0.6B (596M)",
    "deepmount_ita_search": "DeepMount Ita-Search (596M)",
    "multilingual_e5_large_instruct": "E5-Large-Instruct (560M)",
    "multilingual_e5_base_zeroshot": "E5-Base Zero-Shot (278M)",
    "snowflake_arctic_embed_l_v2": "Snowflake Arctic-L v2 (568M)",
    "bge_m3_zeroshot": "BAAI BGE-M3 Zero-Shot (568M)",
    "italian_biencoder": "SBERT-IT Pretrained (111M)",
    "multilingual_biencoder": "MiniLM Multilingual (118M)",
    "mlx_embedding": "MLX E5-Small (118M)",
    "bm25": "BM25 Okapi",
    "tfidf_cosine": "TF-IDF Cosine",
    "exact_keyword": "Exact Keyword",
    "word2vec_cbow": "Word2Vec CBOW",
    "word2vec_skipgram": "Word2Vec Skip-gram",
}

FRIENDLY_CATEGORY_LABELS: dict[str, str] = {
    "finetuned_compact": "Fine-Tuned Compact (≤300M)",
    "hr_domain_sota": "HR-Domain SOTA (Zero-Shot)",
    "zero_shot_sota": "Multilingual MTEB SOTA",
    "zero_shot_legacy": "Pretrained Bi-Encoder",
    "hybrid_ensemble": "Hybrid / Gated Ensemble",
    "lexical": "Lexical Baseline",
    "reference": "Benchmarked Model",
}

FRIENDLY_RELATION_LABELS: dict[str, str] = {
    "contains_passage": "Contiene passaggio",
    "exhibits_evidence": "Mostra evidenza",
    "manifests_indicator": "Manifesta indicatore",
    "operationalizes_construct": "Operazionalizza costrutto",
    "maps_to_esco_skill": "Mappa a competenza ESCO",
}

FRIENDLY_METRIC_LABELS: dict[str, str] = {
    "macro_f1": "Macro-F1",
    "f1_pos_cal_f1": "Calibrated Pos-F1",
    "f1_pos_raw": "Positive F1 (Raw)",
    "pr_auc": "PR-AUC",
    "brier_score": "Brier Score ↓",
    "ece": "Calibration Error (ECE) ↓",
    "implicit_recall_cal_f2": "Implicit Recall (F2)",
    "implicit_recall_cal_f1": "Implicit Recall (F1)",
    "implicit_recall_raw": "Implicit Recall (Raw)",
    "explicit_recall_raw": "Explicit Recall",
    "ndcg@5": "nDCG@5",
    "ndcg@10": "nDCG@10",
    "p@5": "Precision@5",
    "mrr": "MRR",
    "latency_ms": "Latency (ms/query)",
    "delta_macro_f1": "Δ Macro-F1",
    "delta_pr_auc": "Δ PR-AUC",
    "delta_ndcg_at_5": "Δ nDCG@5",
    "delta_mrr": "Δ MRR",
    "delta_implicit_recall": "Δ Implicit Recall",
}

SEMANTIC_MODEL_NAMES: frozenset[str] = frozenset(
    {
        "best_small_sota",
        "finetuned_italian_biencoder",
        "finetuned_v2_hardneg",
        "finetuned_v2_hardneg_110m",
        "finetuned_e5_base_hardneg_278m",
        "italian_biencoder",
        "multilingual_biencoder",
        "mlx_embedding",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
        "hybrid_rrf_v2",
        "hybrid_rrf_v2_rerank",
        "word2vec_cbow",
        "word2vec_skipgram",
    }
)

PLOTLY_BRAND_LAYOUT: dict = dict(
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color="#0F172A", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
    xaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
    yaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
)


def friendly_model(name: str) -> str:
    return FRIENDLY_MODEL_NAMES.get(name, name.replace("_", " ").title())


def friendly_category(cat: str, model_name: str = "") -> str:
    if cat and cat in FRIENDLY_CATEGORY_LABELS and cat != "reference":
        return FRIENDLY_CATEGORY_LABELS[cat]
    low = model_name.lower()
    if "finetuned" in low or "best_small_sota" in low:
        return FRIENDLY_CATEGORY_LABELS["finetuned_compact"]
    if "techwolf" in low:
        return FRIENDLY_CATEGORY_LABELS["hr_domain_sota"]
    if any(k in low for k in ("qwen3", "ita_search", "e5", "snowflake", "bge_m3")):
        return FRIENDLY_CATEGORY_LABELS["zero_shot_sota"]
    if "hybrid" in low or "gated" in low:
        return FRIENDLY_CATEGORY_LABELS["hybrid_ensemble"]
    if any(k in low for k in ("keyword", "tfidf", "bm25")):
        return FRIENDLY_CATEGORY_LABELS["lexical"]
    return FRIENDLY_CATEGORY_LABELS.get(cat, "Benchmarked Model")


def friendly_relation(rel: str) -> str:
    return FRIENDLY_RELATION_LABELS.get(rel, rel.replace("_", " ").capitalize())


def friendly_metric(metric: str) -> str:
    return FRIENDLY_METRIC_LABELS.get(metric, metric.replace("_", " ").title())


def is_semantic_model(model_name: str) -> bool:
    return model_name in SEMANTIC_MODEL_NAMES or "biencoder" in model_name or "sota" in model_name


def inject_design_system_css() -> None:
    """Inject modern SaaS styling via Streamlit's native `st.html` API."""
    st.html(
        """
        <style>
        /* Clear Streamlit 1.69 fixed header bar so top rounded corners of hero banners are never clipped */
        [data-testid="stMainBlockContainer"],
        .block-container {
            padding-top: 3.75rem !important;
            padding-bottom: 2.8rem;
            max-width: 1380px;
        }
        [data-testid="stToolbar"] [data-testid="stAppDeployButton"] {
            display: none !important;
        }
        [data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
            border-radius: 8px;
            padding: 0.35rem 0.65rem;
            margin-bottom: 0.15rem;
            font-weight: 500;
        }
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.77rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
            letter-spacing: 0.01em;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.48rem !important;
            font-weight: 700 !important;
            color: #0F172A !important;
            line-height: 1.2 !important;
        }
        .sse-hero {
            background: linear-gradient(135deg, #F8FAFC 0%, #EEF2FF 100%);
            border: 1px solid #E0E7FF;
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
        }
        .sse-hero-title {
            font-size: 1.55rem;
            font-weight: 750;
            color: #0F172A;
            margin: 0 0 0.22rem 0;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .sse-hero-sub {
            font-size: 0.91rem;
            color: #475569;
            margin: 0;
            line-height: 1.45;
            max-width: 980px;
        }
        .sse-badge-row {
            margin-top: 0.58rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.38rem;
        }
        .sse-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.28rem;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            line-height: 1.35;
            white-space: nowrap;
        }
        .sse-pill-indigo { background: #E0E7FF; color: #3730A3; border: 1px solid #C7D2FE; }
        .sse-pill-green  { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
        .sse-pill-amber  { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
        .sse-pill-slate  { background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0; }
        .sse-pill-red    { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
        .sse-brand {
            padding: 0.15rem 0 0.45rem 0;
        }
        .sse-brand-name {
            font-size: 0.98rem;
            font-weight: 750;
            color: #0F172A;
            letter-spacing: -0.015em;
            line-height: 1.25;
        }
        .sse-brand-tag {
            font-size: 0.74rem;
            color: #64748B;
            margin-top: 0.08rem;
        }
        .sse-disclaimer {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 3px solid #D97706;
            border-radius: 8px;
            padding: 0.52rem 0.68rem;
            font-size: 0.73rem;
            line-height: 1.38;
            color: #78350F;
        }
        .sse-footer-note {
            margin-top: 1.6rem;
            padding-top: 0.75rem;
            border-top: 1px solid #E2E8F0;
            font-size: 0.76rem;
            color: #64748B;
            text-align: center;
        }
        .sse-score-track {
            width: 100%;
            height: 6px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 4px;
        }
        .sse-score-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #4F46E5 0%, #6366F1 100%);
        }
        .sse-evidence-quote {
            background: #F8FAFC;
            border-left: 3px solid #4F46E5;
            border-radius: 6px;
            padding: 0.7rem 0.9rem;
            font-size: 0.91rem;
            line-height: 1.52;
            color: #0F172A;
            margin: 0.4rem 0;
        }
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.87rem !important;
            padding: 0.5rem 0.9rem !important;
        }
        [data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
        }
        [data-testid="stButtonGroup"] {
            flex-wrap: wrap !important;
        }
        [data-testid="stButtonGroup"] button {
            font-size: 0.79rem !important;
        }
        </style>
        """
    )


def pill_html(text: str, variant: str = "slate") -> str:
    safe_text = html.escape(text)
    cls = f"sse-pill sse-pill-{variant}"
    return f'<span class="{cls}">{safe_text}</span>'


def render_page_header(
    title: str,
    subtitle: str,
    badges: Iterable[tuple[str, str]] = (),
) -> None:
    """Render a consistent, elevated SaaS hero header with optional status pills."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    badge_markup = ""
    pills = [pill_html(label, variant) for label, variant in badges]
    if pills:
        badge_markup = f'<div class="sse-badge-row">{"".join(pills)}</div>'
    st.html(
        f"""
        <div class="sse-hero">
            <h1 class="sse-hero-title">{safe_title}</h1>
            <p class="sse-hero-sub">{safe_sub}</p>
            {badge_markup}
        </div>
        """
    )


def render_score_bar(score: float, max_score: float = 1.0, label: str | None = None) -> None:
    pct = max(0.0, min(100.0, (float(score) / max(max_score, 1e-9)) * 100.0))
    label_html = (
        f'<div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#475569;font-weight:600;">'
        f'<span>{html.escape(label)}</span><span>{score:.4f}</span></div>'
        if label
        else ""
    )
    st.html(
        f"""
        <div>
            {label_html}
            <div class="sse-score-track">
                <div class="sse-score-fill" style="width:{pct:.1f}%"></div>
            </div>
        </div>
        """
    )


def render_page_footer() -> None:
    """Subtle persistent non-diagnostic scope reminder visible even when sidebar is collapsed."""
    st.html(
        '<div class="sse-footer-note">'
        "Strumento di ricerca non diagnostico · Identifica evidenze testuali nei CV italiani e non misura competenze psicologiche reali né supporta decisioni automatizzate di selezione."
        "</div>"
    )


def apply_plotly_theme(fig: go.Figure, *, height: int | None = None) -> go.Figure:
    updates = dict(PLOTLY_BRAND_LAYOUT)
    if height is not None:
        updates["height"] = height
    fig.update_layout(**updates)
    return fig

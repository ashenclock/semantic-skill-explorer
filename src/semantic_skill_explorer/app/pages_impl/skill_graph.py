"""Page 2: Skill Evidence Knowledge Graph — Side-by-Side Graph & Verbatim Passage Provenance."""

from __future__ import annotations

import html
from typing import Any

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from semantic_skill_explorer.app.state import (
    GRAPH_NODE_TYPES,
    MODEL_DISPLAY_LABELS,
    NODE_LAYER_MAP,
    build_skill_evidence_graph,
    compute_skill_evidence_predictions,
    graph_edge_records,
    graph_summary,
    pick_default_cached_model,
)
from semantic_skill_explorer.app.ui_kit import (
    apply_plotly_theme,
    friendly_model,
    friendly_relation,
    is_semantic_model,
    pill_html,
    render_page_header,
    render_score_bar,
)
from semantic_skill_explorer.schemas import EvidenceScore, PassageRecord, SkillDefinition

NODE_STYLE_MAP: dict[str, dict[str, Any]] = {
    "resume": {"label": "CV", "color": "#1E3A8A", "symbol": "square", "size": 14},
    "passage": {"label": "Passaggi", "color": "#4F46E5", "symbol": "circle", "size": 10},
    "candidate_evidence": {"label": "Evidenze", "color": "#7C3AED", "symbol": "hexagon", "size": 11},
    "behavioral_indicator": {"label": "Indicatori", "color": "#D97706", "symbol": "triangle-up", "size": 12},
    "psychological_construct": {"label": "Costrutti", "color": "#059669", "symbol": "pentagon", "size": 15},
    "esco_skill": {"label": "ESCO", "color": "#DC2626", "symbol": "diamond", "size": 17},
}


def _compute_layered_positions(graph: nx.DiGraph) -> dict[str, tuple[float, float]]:
    buckets: dict[int, list[str]] = {layer: [] for layer in range(len(GRAPH_NODE_TYPES))}
    for node_id, attrs in graph.nodes(data=True):
        layer = int(attrs.get("layer", NODE_LAYER_MAP.get(attrs.get("node_type", ""), 0)))
        buckets.setdefault(layer, []).append(node_id)

    positions: dict[str, tuple[float, float]] = {}
    for layer, nodes in buckets.items():
        nodes.sort()
        count = len(nodes)
        if count == 0:
            continue
        if count == 1:
            positions[nodes[0]] = (float(layer), 0.5)
        else:
            step = 1.0 / (count - 1)
            for idx, node_id in enumerate(nodes):
                positions[node_id] = (float(layer), 1.0 - idx * step)
    return positions


def _build_graph_figure(
    graph: nx.DiGraph,
    highlight_edge: tuple[str, str] | None = None,
) -> go.Figure:
    pos = _compute_layered_positions(graph)
    fig = go.Figure()

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    mid_x: list[float] = []
    mid_y: list[float] = []
    mid_hover: list[str] = []

    for src, dst, attrs in graph.edges(data=True):
        if src not in pos or dst not in pos:
            continue
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        mid_x.append((x0 + x1) / 2.0)
        mid_y.append((y0 + y1) / 2.0)
        snippet = str(attrs.get("supporting_text", ""))[:140].replace("\n", " ")
        mid_hover.append(
            f"<b>{friendly_relation(str(attrs.get('relation', 'linked')))}</b> ({float(attrs.get('score', 0.0)):.3f})<br>"
            f"Passaggio: {attrs.get('supporting_passage_id', '')} [{attrs.get('section', '')}]<br>"
            f"<i>\"{snippet}…\"</i>"
        )

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.2, color="rgba(100, 116, 139, 0.30)"),
            hoverinfo="none",
            showlegend=False,
        )
    )
    if mid_x:
        fig.add_trace(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers",
                marker=dict(size=7, color="rgba(100, 116, 139, 0.01)"),
                text=mid_hover,
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            )
        )

    if highlight_edge and highlight_edge[0] in pos and highlight_edge[1] in pos:
        hx0, hy0 = pos[highlight_edge[0]]
        hx1, hy1 = pos[highlight_edge[1]]
        fig.add_trace(
            go.Scatter(
                x=[hx0, hx1],
                y=[hy0, hy1],
                mode="lines",
                line=dict(width=4.0, color="#EF4444"),
                hoverinfo="none",
                name="Arco selezionato",
            )
        )

    for ntype in GRAPH_NODE_TYPES:
        style = NODE_STYLE_MAP[ntype]
        nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == ntype and n in pos]
        if not nodes:
            continue
        labels = []
        hovers = []
        for n in nodes:
            d = graph.nodes[n]
            lbl = str(d.get("label", n))
            short_lbl = lbl[:20] + ("…" if len(lbl) > 20 else "")
            labels.append(short_lbl if ntype in ("resume", "esco_skill") else "")
            hovers.append(f"<b>[{style['label']}]</b><br>{lbl}")
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text" if any(labels) else "markers",
                text=labels,
                textposition="top center",
                textfont=dict(size=9),
                hovertext=hovers,
                hovertemplate="%{hovertext}<extra></extra>",
                name=style["label"],
                marker=dict(
                    size=style["size"],
                    color=style["color"],
                    symbol=style["symbol"],
                    line=dict(width=1.2, color="#FFFFFF"),
                ),
            )
        )

    fig.update_layout(
        margin=dict(l=28, r=52, t=72, b=24),
        xaxis=dict(
            range=[-0.48, len(GRAPH_NODE_TYPES) - 0.52],
            side="top",
            tickmode="array",
            tickvals=list(range(len(GRAPH_NODE_TYPES))),
            ticktext=[NODE_STYLE_MAP[t]["label"] for t in GRAPH_NODE_TYPES],
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.18)",
            zeroline=False,
        ),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[-0.10, 1.12]),
        legend=dict(orientation="h", yanchor="top", y=-0.02, x=0.0, font=dict(size=10.5)),
        hovermode="closest",
    )
    return apply_plotly_theme(fig, height=500)


@st.cache_data(show_spinner=False)
def _cached_live_predictions(
    model_name: str,
    passage_ids_key: tuple[str, ...],
    skill_ids_key: tuple[str, ...],
    _passages: list[PassageRecord],
    _skills: list[SkillDefinition],
    _config: dict[str, Any],
) -> tuple[list[EvidenceScore], str]:
    del passage_ids_key, skill_ids_key
    return compute_skill_evidence_predictions(
        model_name=model_name,
        passages=_passages,
        skills=_skills,
        top_k_per_skill=25,
        config=_config,
    )


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render the polished Skill Evidence Knowledge Graph page."""
    passages: list[PassageRecord] = data.get("passages", [])
    skills: list[SkillDefinition] = data.get("skills", [])
    config: dict[str, Any] = data.get("config", {})
    saved_predictions: list[EvidenceScore] = artifacts.get("evidence_predictions", [])

    render_page_header(
        "Skill Evidence Knowledge Graph",
        "Grafo di provenienza a 6 livelli: CV → Passaggi → Evidenze → Indicatori comportamentali → "
        "Costrutti psicologici → Competenze ESCO. Ogni connessione espone il passaggio testuale originale.",
        badges=[
            ("Grafo a 6 livelli", "indigo"),
            ("Evidenza testuale verificabile", "green"),
        ],
    )

    if not passages or not skills:
        st.warning("Servono sia i passaggi elaborati sia la tassonomia ESCO.")
        return

    default_dense = pick_default_cached_model(config)
    base_sources = [default_dense, "italian_biencoder", "bm25", "tfidf_cosine", "exact_keyword", "hybrid_rrf"]
    source_options = list(dict.fromkeys(base_sources))
    if saved_predictions:
        source_options.insert(0, "saved_experiment_predictions")

    # Row 1: scoring model + sliders; Row 2: full-width skill multiselect so no tag is hidden
    c1, c2, c3 = st.columns([2.2, 1.0, 0.9])
    with c1:
        pred_source = st.selectbox(
            "Modello di scoring",
            options=source_options,
            format_func=lambda m: (
                "Precomputed Best SOTA (Istantaneo)"
                if m == "saved_experiment_predictions"
                else MODEL_DISPLAY_LABELS.get(m, friendly_model(m))
            ),
            key="graph_model_select",
        )
    with c2:
        min_score = st.slider(
            "Soglia minima",
            0.0,
            1.0,
            0.20 if (saved_predictions or is_semantic_model(pred_source)) else 0.10,
            0.02,
            key="graph_min_score",
        )
    with c3:
        max_resumes = st.slider("Max CV", 2, 25, 8, 1, key="graph_max_resumes")

    skill_options = {s.skill_id: s.preferred_label_it for s in skills}
    selected_skill_ids = st.multiselect(
        "Competenze ESCO visualizzate",
        options=list(skill_options.keys()),
        default=[s.skill_id for s in skills],
        format_func=lambda sid: skill_options[sid],
        key="graph_skill_filter",
    )

    active_skills = [s for s in skills if s.skill_id in selected_skill_ids] if selected_skill_ids else skills

    if pred_source == "saved_experiment_predictions" and saved_predictions:
        predictions = [p for p in saved_predictions if p.skill_id in {s.skill_id for s in active_skills}]
        active_model_label = friendly_model(predictions[0].model_name if predictions else "best_small_sota")
        source_note = f"{len(predictions)} collegamenti caricati istantaneamente dalla cache Colab ({active_model_label})."
    else:
        with st.spinner(f"Calcolo evidenze con {friendly_model(pred_source)}…"):
            predictions, _ = _cached_live_predictions(
                model_name=pred_source,
                passage_ids_key=tuple(p.passage_id for p in passages),
                skill_ids_key=tuple(s.skill_id for s in active_skills),
                _passages=passages,
                _skills=active_skills,
                _config=config,
            )
        source_note = f"Modello attivo: {friendly_model(pred_source)}"

    graph = build_skill_evidence_graph(
        passages=passages,
        skills=active_skills,
        predictions=predictions,
        min_score=min_score,
        max_resumes=max_resumes,
    )
    summary = graph_summary(graph)
    edge_rows = graph_edge_records(graph)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Connessioni", summary["total_edges"])
    k2.metric("CV collegati", summary["node_counts_by_type"]["resume"])
    k3.metric("Passaggi", summary["node_counts_by_type"]["passage"])
    k4.metric("Competenze ESCO", summary["node_counts_by_type"]["esco_skill"])

    if summary["total_edges"] == 0:
        st.info("Nessuna connessione supera la soglia selezionata. Abbassa **Soglia minima** per esplorare più collegamenti.")
        return

    st.caption(source_note)

    col_graph, col_detail = st.columns([1.62, 1.0])

    with col_detail:
        mode_tab_edge, mode_tab_node = st.tabs(["Provenienza arco", "Vicini del nodo"])
        highlight_edge: tuple[str, str] | None = None
        selected_edge_rec: dict[str, Any] | None = None

        with mode_tab_edge:
            edge_idx = st.selectbox(
                "Ispeziona connessione",
                options=list(range(len(edge_rows))),
                format_func=lambda i: (
                    f"{friendly_relation(str(edge_rows[i]['relation']))} · "
                    f"{str(edge_rows[i]['source_label'])[:22]} → "
                    f"{str(edge_rows[i]['target_label'])[:22]} ({edge_rows[i]['score']:.2f})"
                ),
                key="graph_edge_selector",
            )
            selected_edge_rec = edge_rows[edge_idx]
            highlight_edge = (selected_edge_rec["source_id"], selected_edge_rec["target_id"])

            edge_model_raw = str(selected_edge_rec["model_name"])
            with st.container(border=True):
                badges = (
                    pill_html(f"CV {selected_edge_rec['resume_id']}", "indigo")
                    + " "
                    + pill_html(str(selected_edge_rec["section"]), "slate")
                    + " "
                    + pill_html(friendly_model(edge_model_raw), "green")
                )
                st.html(f'<div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin-bottom:0.5rem;">{badges}</div>')
                render_score_bar(float(selected_edge_rec["score"]), label="Punteggio evidenza")
                safe_text = html.escape(str(selected_edge_rec["supporting_text"]))
                st.html(f'<div class="sse-evidence-quote">{safe_text}</div>')
                matched = selected_edge_rec.get("matched_terms") or []
                if matched:
                    cue_pills = " ".join(pill_html(t, "amber") for t in matched[:8])
                    st.html(f'<div style="margin-top:0.35rem;display:flex;flex-wrap:wrap;gap:0.25rem;">{cue_pills}</div>')
                elif is_semantic_model(edge_model_raw):
                    st.caption("Evidenza semantica implicita (nessuna parola chiave esatta richiesta).")
                else:
                    st.caption("Nessun termine lessicale evidenziato dal modello selezionato.")
                st.caption(f"Riferimento passaggio: {selected_edge_rec['supporting_passage_id']}")

            all_recs = selected_edge_rec.get("supporting_records", [])
            if len(all_recs) > 1:
                with st.expander(f"Tutti i {len(all_recs)} passaggi su questo arco"):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "CV": r["resume_id"],
                                    "Sezione": r["section"],
                                    "Score": round(float(r["score"]), 4),
                                    "Testo": r["supporting_text"][:160],
                                }
                                for r in all_recs
                            ]
                        ),
                        hide_index=True,
                        width="stretch",
                    )

        with mode_tab_node:
            node_list = sorted(
                graph.nodes(data=True),
                key=lambda item: (item[1].get("layer", 0), str(item[1].get("label", item[0]))),
            )
            selected_node_id = st.selectbox(
                "Seleziona nodo",
                options=[n for n, _ in node_list],
                format_func=lambda nid: f"[{graph.nodes[nid].get('node_type', '')}] {graph.nodes[nid].get('label', nid)[:42]}",
                key="graph_node_selector",
            )
            incident = [
                rec
                for rec in edge_rows
                if rec["source_id"] == selected_node_id or rec["target_id"] == selected_node_id
            ]
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Dir": "→" if r["source_id"] == selected_node_id else "←",
                            "Relazione": friendly_relation(str(r["relation"])),
                            "Score": round(r["score"], 3),
                            "CV": r["resume_id"],
                        }
                        for r in incident
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

    with col_graph:
        with st.container(border=True):
            fig = _build_graph_figure(graph, highlight_edge=highlight_edge)
            st.plotly_chart(fig, width="stretch")

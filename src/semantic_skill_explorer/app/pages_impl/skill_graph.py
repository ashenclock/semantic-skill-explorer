"""Page 2: Skill Evidence Knowledge Graph with Verbatim Supporting Passage Provenance."""

from __future__ import annotations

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
)
from semantic_skill_explorer.schemas import EvidenceScore, PassageRecord, SkillDefinition

NODE_STYLE_MAP: dict[str, dict[str, Any]] = {
    "resume": {"label": "Resumes", "color": "#1E3A8A", "symbol": "square", "size": 15},
    "passage": {"label": "Text Passages", "color": "#2563EB", "symbol": "circle", "size": 11},
    "candidate_evidence": {
        "label": "Candidate Textual Evidence",
        "color": "#7C3AED",
        "symbol": "hexagon",
        "size": 12,
    },
    "behavioral_indicator": {
        "label": "Behavioral Indicators",
        "color": "#D97706",
        "symbol": "triangle-up",
        "size": 13,
    },
    "psychological_construct": {
        "label": "Psychological Constructs",
        "color": "#059669",
        "symbol": "pentagon",
        "size": 16,
    },
    "esco_skill": {"label": "ESCO Italian Skills", "color": "#DC2626", "symbol": "diamond", "size": 18},
}


def _compute_layered_positions(graph: nx.DiGraph) -> dict[str, tuple[float, float]]:
    """Arrange the 6 semantic node types cleanly across 6 vertical columns (layers 0..5)."""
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
    """Render the 6-layer Skill Evidence Graph in Plotly with provenance hover details."""
    pos = _compute_layered_positions(graph)
    fig = go.Figure()

    # Background edges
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
        snippet = str(attrs.get("supporting_text", ""))[:160].replace("\n", " ")
        mid_hover.append(
            f"<b>{attrs.get('relation', 'linked')}</b> (score: {float(attrs.get('score', 0.0)):.3f})<br>"
            f"Model: {attrs.get('model_name', '')}<br>"
            f"Passage: {attrs.get('supporting_passage_id', '')} [{attrs.get('section', '')}]<br>"
            f"<i>\"{snippet}…\"</i>"
        )

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.2, color="rgba(100, 116, 139, 0.35)"),
            hoverinfo="none",
            showlegend=False,
            name="Connections",
        )
    )

    # Invisible midpoint markers so hovering any edge displays provenance immediately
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
                name="Edge Provenance",
            )
        )

    # Highlight currently inspected edge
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
                name="Inspected Connection",
            )
        )

    # Node traces grouped by the 6 required semantic types
    for ntype in GRAPH_NODE_TYPES:
        style = NODE_STYLE_MAP[ntype]
        nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == ntype and n in pos]
        if not nodes:
            continue
        nx_vals = [pos[n][0] for n in nodes]
        ny_vals = [pos[n][1] for n in nodes]
        labels = []
        hovers = []
        for n in nodes:
            d = graph.nodes[n]
            lbl = str(d.get("label", n))
            short_lbl = lbl[:28] + ("…" if len(lbl) > 28 else "")
            labels.append(short_lbl if ntype in ("resume", "psychological_construct", "esco_skill") else "")
            extra_detail = ""
            if ntype == "passage":
                extra_detail = f"<br><i>{str(d.get('text', ''))[:160].replace(chr(10), ' ')}…</i>"
            elif ntype == "candidate_evidence":
                extra_detail = (
                    f"<br>Score: {float(d.get('score', 0.0)):.3f} | Model: {d.get('model_name', '')}"
                    f"<br><i>{str(d.get('supporting_text', ''))[:150].replace(chr(10), ' ')}…</i>"
                )
            elif ntype == "behavioral_indicator":
                extra_detail = f"<br>{str(d.get('description', ''))[:150]}"
            elif ntype == "psychological_construct":
                extra_detail = f"<br>{str(d.get('definition', ''))[:150]}"
            elif ntype == "esco_skill":
                extra_detail = f"<br>URI: {d.get('esco_uri', '')}"
            hovers.append(f"<b>[{style['label']}]</b><br>{lbl}{extra_detail}")

        fig.add_trace(
            go.Scatter(
                x=nx_vals,
                y=ny_vals,
                mode="markers+text" if any(labels) else "markers",
                text=labels,
                textposition="top center",
                textfont=dict(size=9),
                customdata=nodes,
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
        title=dict(text="Typed 6-Layer Skill Evidence Knowledge Graph", y=0.98),
        height=620,
        margin=dict(l=20, r=20, t=90, b=35),
        xaxis=dict(
            tickmode="array",
            tickvals=list(range(len(GRAPH_NODE_TYPES))),
            ticktext=[NODE_STYLE_MAP[t]["label"] for t in GRAPH_NODE_TYPES],
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.2)",
            zeroline=False,
        ),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[-0.08, 1.08]),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0),
        hovermode="closest",
        plot_bgcolor="#FFFFFF",
    )
    return fig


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
    """Render the interactive Skill Evidence Graph page."""
    st.header("Skill Evidence Knowledge Graph")
    st.caption(
        "Typed 6-layer evidence provenance graph connecting Résumés → Text Passages → Candidate Textual Evidence → "
        "Behavioral Indicators → Psychological Constructs → ESCO Italian Skills. Every edge retains verbatim passage provenance."
    )

    passages: list[PassageRecord] = data.get("passages", [])
    skills: list[SkillDefinition] = data.get("skills", [])
    config: dict[str, Any] = data.get("config", {})
    saved_predictions: list[EvidenceScore] = artifacts.get("evidence_predictions", [])

    if not passages or not skills:
        st.warning(
            "Both processed résumé passages (`data/processed/passages.json`) and ESCO taxonomy "
            "(`configs/esco_taxonomy_it.json`) are required to build the Skill Evidence Graph. Run `make data` first."
        )
        return

    # Controls
    source_options = ["tfidf_cosine", "bm25", "exact_keyword", "italian_biencoder", "hybrid_rrf"]
    if saved_predictions:
        source_options.insert(0, "saved_experiment_predictions")

    c1, c2, c3, c4 = st.columns([1.8, 2.0, 1.1, 1.0])
    with c1:
        pred_source = st.selectbox(
            "Evidence Scoring Model",
            options=source_options,
            format_func=lambda m: (
                "Saved Experiment Predictions"
                if m == "saved_experiment_predictions"
                else MODEL_DISPLAY_LABELS.get(m, m)
            ),
            key="graph_model_select",
        )
    with c2:
        skill_options = {s.skill_id: f"{s.preferred_label_it} ({s.psychological_construct})" for s in skills}
        default_skills = [s.skill_id for s in skills[: min(6, len(skills))]]
        selected_skill_ids = st.multiselect(
            "Filter ESCO Skills",
            options=list(skill_options.keys()),
            default=default_skills,
            format_func=lambda sid: skill_options[sid],
            key="graph_skill_filter",
        )
    with c3:
        min_score = st.slider(
            "Min Evidence Score",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.02,
            key="graph_min_score",
        )
    with c4:
        max_resumes = st.slider(
            "Max Résumés",
            min_value=2,
            max_value=25,
            value=8,
            step=1,
            key="graph_max_resumes",
        )

    active_skills = [s for s in skills if s.skill_id in selected_skill_ids] if selected_skill_ids else skills

    if pred_source == "saved_experiment_predictions" and saved_predictions:
        predictions = saved_predictions
        source_note = f"Loaded {len(predictions)} precomputed evidence predictions from `results/experiments/`."
    else:
        with st.spinner(f"Scoring passages against {len(active_skills)} ESCO skills with `{pred_source}`…"):
            predictions, source_note = _cached_live_predictions(
                model_name=pred_source,
                passage_ids_key=tuple(p.passage_id for p in passages),
                skill_ids_key=tuple(s.skill_id for s in active_skills),
                _passages=passages,
                _skills=active_skills,
                _config=config,
            )

    # Optional résumé subset filter
    resume_ids_available = sorted({p.resume_id for p in passages})
    selected_resumes = st.multiselect(
        "Optional Résumé Subset Filter (leave empty to auto-select top scoring résumés)",
        options=resume_ids_available,
        default=[],
        key="graph_resume_subset",
    )
    if selected_resumes:
        selected_set = set(selected_resumes)
        filtered_preds = [p for p in predictions if p.resume_id in selected_set]
    else:
        filtered_preds = predictions

    graph = build_skill_evidence_graph(
        passages=passages,
        skills=active_skills,
        predictions=filtered_preds,
        min_score=min_score,
        max_resumes=max_resumes,
    )
    summary = graph_summary(graph)
    edge_rows = graph_edge_records(graph)

    # KPI Row
    kpi_cols = st.columns(7)
    kpi_cols[0].metric("Total Edges", summary["total_edges"])
    for idx, ntype in enumerate(GRAPH_NODE_TYPES, start=1):
        kpi_cols[idx].metric(
            NODE_STYLE_MAP[ntype]["label"].split()[0],
            summary["node_counts_by_type"][ntype],
        )

    if summary["total_edges"] == 0:
        st.info(
            f"No edges exceed `min_score = {min_score:.2f}` for the current skill/résumé filter. "
            "Lower the score threshold slider to inspect weaker evidence connections."
        )
        return

    st.caption(source_note)

    # Connection selector (placed so selecting an edge also highlights it on the Plotly graph)
    inspector_tab_edge, inspector_tab_node = st.tabs(
        ["Inspect Connection (Edge Provenance)", "Inspect Node Neighborhood"]
    )

    highlight_edge: tuple[str, str] | None = None
    selected_edge_rec: dict[str, Any] | None = None

    with inspector_tab_edge:
        edge_idx = st.selectbox(
            "Select any graph connection to expose its original supporting Italian résumé passage",
            options=list(range(len(edge_rows))),
            format_func=lambda i: (
                f"[{edge_rows[i]['relation']}] {edge_rows[i]['source_label']} → "
                f"{edge_rows[i]['target_label']} (score={edge_rows[i]['score']:.3f})"
            ),
            key="graph_edge_selector",
        )
        selected_edge_rec = edge_rows[edge_idx]
        highlight_edge = (selected_edge_rec["source_id"], selected_edge_rec["target_id"])

    # Interactive Plotly Graph
    fig = _build_graph_figure(graph, highlight_edge=highlight_edge)
    st.plotly_chart(fig, width="stretch")

    # Show detailed provenance card for the selected connection
    with inspector_tab_edge:
        if selected_edge_rec is not None:
            st.markdown("#### Supporting Résumé Passage Provenance")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Evidence Score", f"{selected_edge_rec['score']:.4f}")
            m2.metric("Passage ID", selected_edge_rec["supporting_passage_id"])
            m3.metric("Resume ID / Section", f"{selected_edge_rec['resume_id']} · {selected_edge_rec['section']}")
            m4.metric("Model", selected_edge_rec["model_name"])

            matched = selected_edge_rec.get("matched_terms") or []
            if matched:
                st.markdown("**Matched behavioral cue terms:** " + ", ".join(f"`{t}`" for t in matched))
            else:
                st.caption("No exact lexical cue match recorded (semantic or aggregated evidence connection).")

            st.info(selected_edge_rec["supporting_text"])

            all_recs = selected_edge_rec.get("supporting_records", [])
            if len(all_recs) > 1:
                with st.expander(f"All {len(all_recs)} supporting passages traversing this edge"):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Passage ID": r["supporting_passage_id"],
                                    "Resume ID": r["resume_id"],
                                    "Section": r["section"],
                                    "Score": round(float(r["score"]), 4),
                                    "Supporting Italian Text": r["supporting_text"],
                                }
                                for r in all_recs
                            ]
                        ),
                        hide_index=True,
                        width="stretch",
                    )

    with inspector_tab_node:
        node_list = sorted(
            graph.nodes(data=True),
            key=lambda item: (item[1].get("layer", 0), str(item[1].get("label", item[0]))),
        )
        selected_node_id = st.selectbox(
            "Select any node to inspect incoming & outgoing evidence edges",
            options=[n for n, _ in node_list],
            format_func=lambda nid: (
                f"[{graph.nodes[nid].get('node_type', '')}] {graph.nodes[nid].get('label', nid)}"
            ),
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
                        "Direction": "Outgoing" if r["source_id"] == selected_node_id else "Incoming",
                        "Relation": r["relation"],
                        "Connected Node": r["target_label"]
                        if r["source_id"] == selected_node_id
                        else r["source_label"],
                        "Score": round(r["score"], 4),
                        "Passage ID": r["supporting_passage_id"],
                        "Supporting Text": r["supporting_text"],
                    }
                    for r in incident
                ]
            ),
            hide_index=True,
            width="stretch",
        )

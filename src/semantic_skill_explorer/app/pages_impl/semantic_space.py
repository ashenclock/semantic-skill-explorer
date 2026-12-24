"""Page 1: Semantic Space Explorer (2D/3D PCA & UMAP + PDF/TXT Upload + Original-Space Neighbors)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from semantic_skill_explorer.app.state import (
    EMBEDDING_MODELS_BY_TRACK,
    MODEL_DISPLAY_LABELS,
    EmbeddingSpaceProjector,
    compute_corpus_and_query_embeddings,
    parse_uploaded_resume,
    pick_default_cached_model,
)
from semantic_skill_explorer.app.ui_kit import apply_plotly_theme, render_page_header
from semantic_skill_explorer.schemas import PassageRecord, SkillDefinition, SplitManifest

PRESET_QUERIES_IT: list[str] = [
    "Gestione conflitti e leadership di team interfunzionali",
    "Sviluppo backend Python, API REST e architetture cloud",
    "Analisi dati finanziari, budget e controllo di gestione",
    "Comunicazione con clienti, negoziazione e orientamento ai risultati",
    "Problem solving analitico e miglioramento continuo dei processi",
]

SHORT_PRESET_MAP: dict[str, str] = {
    "Leadership & Conflitti": PRESET_QUERIES_IT[0],
    "Backend & Cloud": PRESET_QUERIES_IT[1],
    "Budget & Finanza": PRESET_QUERIES_IT[2],
    "Clienti & Negoziazione": PRESET_QUERIES_IT[3],
    "Problem Solving": PRESET_QUERIES_IT[4],
}


def _sync_space_query_from_pill() -> None:
    chosen = st.session_state.get("space_preset_pills")
    if chosen and chosen in SHORT_PRESET_MAP:
        st.session_state["space_custom_query"] = SHORT_PRESET_MAP[chosen]


@st.cache_resource(show_spinner=False)
def _cached_corpus_embeddings(
    model_name: str,
    passage_ids_key: tuple[str, ...],
    skill_ids_key: tuple[str, ...],
    _passages: list[PassageRecord],
    _skills: list[SkillDefinition],
    _config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, Any, str]:
    del passage_ids_key, skill_ids_key
    skill_texts = [s.query_text("full_indicators") for s in _skills]
    return compute_corpus_and_query_embeddings(
        model_name=model_name,
        corpus_passages=_passages,
        extra_texts=skill_texts,
        config=_config,
    )


def _encode_additional_texts(
    retriever: Any,
    model_name: str,
    corpus_passages: list[PassageRecord],
    texts: list[str],
    config: dict[str, Any],
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float64)

    for method_name in ("encode_texts", "encode", "embed", "embed_texts", "transform"):
        fn = getattr(retriever, method_name, None)
        if callable(fn):
            try:
                vecs = fn(texts)
                if vecs is not None:
                    arr = vecs.toarray() if hasattr(vecs, "toarray") else np.asarray(vecs)
                    return np.asarray(arr, dtype=np.float64)
            except Exception:
                continue

    vectorizer = getattr(retriever, "vectorizer", None) or getattr(retriever, "_vectorizer", None)
    if vectorizer is not None and hasattr(vectorizer, "transform"):
        return np.asarray(vectorizer.transform(texts).toarray(), dtype=np.float64)

    _, extra_vecs, _, _ = compute_corpus_and_query_embeddings(
        model_name=model_name,
        corpus_passages=corpus_passages,
        extra_texts=texts,
        config=config,
    )
    return extra_vecs


def _build_scatter_figure(
    *,
    n_components: int,
    method_label: str,
    corpus_coords: np.ndarray,
    corpus_passages: list[PassageRecord],
    split_lookup: dict[str, str],
    skill_coords: np.ndarray,
    skills: list[SkillDefinition],
    uploaded_coords: np.ndarray,
    uploaded_passages: list[PassageRecord],
    query_coord: np.ndarray | None,
    query_text: str,
) -> go.Figure:
    fig = go.Figure()
    is_3d = n_components == 3
    trace_cls = go.Scatter3d if is_3d else go.Scatter

    def _axis_kwargs(coords: np.ndarray) -> dict[str, Any]:
        if is_3d:
            return {"x": coords[:, 0], "y": coords[:, 1], "z": coords[:, 2]}
        return {"x": coords[:, 0], "y": coords[:, 1]}

    for split_name, color, opacity in [
        ("Dev Passages", "#4F46E5", 0.56),
        ("Held-Out Test Passages", "#0EA5E9", 0.76),
    ]:
        idxs = [
            i
            for i, p in enumerate(corpus_passages)
            if (
                split_lookup.get(p.resume_id, "dev") == "test"
                if "Test" in split_name
                else split_lookup.get(p.resume_id, "dev") != "test"
            )
        ]
        if not idxs:
            continue
        sub_coords = corpus_coords[idxs]
        hover_texts = [
            (
                f"<b>{corpus_passages[i].passage_id}</b> (CV {corpus_passages[i].resume_id})<br>"
                f"Sezione: {corpus_passages[i].section} · Split: {split_lookup.get(corpus_passages[i].resume_id, 'dev')}<br>"
                f"{corpus_passages[i].text[:170].replace(chr(10), ' ')}…"
            )
            for i in idxs
        ]
        fig.add_trace(
            trace_cls(
                **_axis_kwargs(sub_coords),
                mode="markers",
                name=split_name,
                marker=dict(size=5 if is_3d else 7, color=color, opacity=opacity, symbol="circle"),
                text=hover_texts,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    if len(skills) > 0 and skill_coords.shape[0] == len(skills):
        skill_hover = [
            (
                f"<b>ESCO Skill: {s.preferred_label_it}</b> ({s.preferred_label_en})<br>"
                f"Costrutto: {s.psychological_construct}<br>"
                f"{s.esco_description_it[:160]}"
            )
            for s in skills
        ]
        fig.add_trace(
            trace_cls(
                **_axis_kwargs(skill_coords),
                mode="markers+text",
                name="ESCO Skills",
                text=[s.preferred_label_it for s in skills],
                textposition="top center",
                textfont=dict(size=10, color="#047857"),
                marker=dict(
                    size=9 if is_3d else 13,
                    color="#10B981",
                    symbol="diamond",
                    line=dict(width=1.5, color="#064E3B"),
                ),
                customdata=skill_hover,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    if len(uploaded_passages) > 0 and uploaded_coords.shape[0] == len(uploaded_passages):
        up_hover = [
            (
                f"<b>CV caricato: {p.passage_id}</b><br>"
                f"Sezione: {p.section}<br>"
                f"{p.text[:170].replace(chr(10), ' ')}…"
            )
            for p in uploaded_passages
        ]
        fig.add_trace(
            trace_cls(
                **_axis_kwargs(uploaded_coords),
                mode="markers+text",
                name="CV caricato",
                text=[f"Upload #{p.passage_index}" for p in uploaded_passages],
                textposition="bottom center",
                textfont=dict(size=10, color="#7C3AED"),
                marker=dict(
                    size=10 if is_3d else 14,
                    color="#A855F7",
                    symbol="diamond" if is_3d else "star",
                    line=dict(width=1.5, color="#581C87"),
                ),
                customdata=up_hover,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    if query_coord is not None and query_coord.shape[0] == 1:
        fig.add_trace(
            trace_cls(
                **_axis_kwargs(query_coord),
                mode="markers+text",
                name="Query",
                text=["Query"],
                textposition="top center",
                textfont=dict(size=11, color="#DC2626"),
                marker=dict(
                    size=11 if is_3d else 15,
                    color="#EF4444",
                    symbol="cross" if is_3d else "x",
                    line=dict(width=2, color="#7F1D1D"),
                ),
                hovertemplate=f"<b>Query in linguaggio naturale</b><br>{query_text}<extra></extra>",
            )
        )

    axis_prefix = method_label.upper()
    if is_3d:
        fig.update_layout(
            scene=dict(
                xaxis_title=f"{axis_prefix} 1",
                yaxis_title=f"{axis_prefix} 2",
                zaxis_title=f"{axis_prefix} 3",
            ),
            margin=dict(l=12, r=12, t=72, b=16),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        )
        return apply_plotly_theme(fig, height=520)

    fig.update_layout(
        xaxis_title=f"{axis_prefix} 1",
        yaxis_title=f"{axis_prefix} 2",
        margin=dict(l=16, r=20, t=72, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        hovermode="closest",
    )
    return apply_plotly_theme(fig, height=470)


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render the polished Semantic Space Explorer page."""
    del artifacts
    passages: list[PassageRecord] = data.get("passages", [])
    skills: list[SkillDefinition] = data.get("skills", [])
    split_manifest: SplitManifest | None = data.get("split_manifest")
    config: dict[str, Any] = data.get("config", {})

    render_page_header(
        "Semantic Space Explorer",
        "Proiezione 2D/3D interattiva dei passaggi di CV italiani, competenze ESCO, "
        "query e nuovi CV caricati (PDF/TXT). I vicini più prossimi sono calcolati nello spazio vettoriale originale.",
        badges=[
            ("Proiezione Out-of-Sample", "indigo"),
            ("Cosine Similarity Originale", "green"),
        ],
    )

    if not passages:
        st.warning("Nessun passaggio elaborato trovato. Esegui `make data` per preparare il corpus.")
        return

    split_lookup: dict[str, str] = {}
    if split_manifest is not None:
        for rid in split_manifest.test_resume_ids:
            split_lookup[rid] = "test"
        for rid in split_manifest.dev_resume_ids:
            split_lookup[rid] = "dev"

    all_models = [
        *EMBEDDING_MODELS_BY_TRACK["university"],
        *EMBEDDING_MODELS_BY_TRACK["research"],
    ]
    default_model = pick_default_cached_model(config)
    default_idx = all_models.index(default_model) if default_model in all_models else 0

    c1, c2, c3, c4 = st.columns([2.2, 0.95, 0.9, 1.15])
    with c1:
        selected_model = st.selectbox(
            "Modello di embedding",
            options=all_models,
            index=default_idx,
            format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, m),
            key="space_model_select",
        )
    with c2:
        proj_method = st.radio(
            "Proiezione",
            options=["pca", "umap"],
            format_func=lambda x: x.upper(),
            horizontal=True,
            key="space_proj_method",
        )
    with c3:
        n_dims = st.radio(
            "Dimensioni",
            options=[2, 3],
            format_func=lambda d: f"{d}D",
            horizontal=True,
            key="space_n_dims",
        )
    with c4:
        split_filter = st.selectbox(
            "Split corpus",
            options=["All Passages", "Dev Only", "Held-Out Test"],
            index=0,
            key="space_split_filter",
        )

    # Full-width quick-query pills so all 5 render cleanly without clipping
    st.pills(
        "Query rapide in italiano",
        options=list(SHORT_PRESET_MAP.keys()),
        selection_mode="single",
        key="space_preset_pills",
        on_change=_sync_space_query_from_pill,
    )

    q_col, up_col = st.columns([1.45, 1.0])
    with q_col:
        st.session_state.setdefault("space_custom_query", "")
        user_query = st.text_input(
            "Proietta una query in italiano",
            placeholder="es. Gestione conflitti e leadership di team interfunzionali",
            key="space_custom_query",
        ).strip()

    with up_col:
        uploaded_file = st.file_uploader(
            "Carica un CV (PDF o TXT)",
            type=["pdf", "txt"],
            key="space_resume_uploader",
            help="Testo estratto localmente e proiettato nello spazio già adattato senza ri-addestrare la mappa.",
        )

    if split_filter == "Dev Only":
        filtered_passages = [p for p in passages if split_lookup.get(p.resume_id, "dev") != "test"]
    elif split_filter == "Held-Out Test":
        filtered_passages = [p for p in passages if split_lookup.get(p.resume_id, "dev") == "test"]
    else:
        filtered_passages = list(passages)

    if len(filtered_passages) < 2:
        filtered_passages = list(passages)

    max_points = len(filtered_passages)
    default_points = min(250, max_points)
    current_points = min(int(st.session_state.get("space_max_passages", default_points)), max_points)
    with st.expander(f"Impostazioni visualizzazione ({current_points:,} / {max_points:,} passaggi)", expanded=False):
        n_display = st.slider(
            "Passaggi del corpus da proiettare",
            min_value=min(20, max_points),
            max_value=max_points,
            value=current_points,
            step=10,
            key="space_max_passages",
        )
    active_passages = filtered_passages[:n_display]

    uploaded_passages: list[PassageRecord] = []
    if uploaded_file is not None:
        try:
            uploaded_passages = parse_uploaded_resume(
                filename=uploaded_file.name,
                content=uploaded_file.getvalue(),
            )
            st.success(
                f"Caricato {uploaded_file.name}: {len(uploaded_passages)} passaggi proiettati nello spazio esistente."
            )
        except ValueError as exc:
            st.error(f"Errore nel caricamento del CV: {exc}")

    with st.spinner(f"Caricamento embedding per {MODEL_DISPLAY_LABELS.get(selected_model, selected_model)}…"):
        corpus_vecs, skill_vecs, retriever, model_status = _cached_corpus_embeddings(
            model_name=selected_model,
            passage_ids_key=tuple(p.passage_id for p in active_passages),
            skill_ids_key=tuple(s.skill_id for s in skills),
            _passages=active_passages,
            _skills=skills,
            _config=config,
        )

    if any(k in model_status.lower() for k in ("unavailable", "fell back", "warning")):
        st.info(model_status)

    projector = EmbeddingSpaceProjector()
    fit_matrix = (
        np.vstack([corpus_vecs, skill_vecs])
        if skill_vecs.size > 0 and skill_vecs.shape[1] == corpus_vecs.shape[1]
        else corpus_vecs
    )
    all_fit_coords = projector.fit_transform(
        fit_matrix,
        method=proj_method,
        n_components=n_dims,
        random_state=42,
    )
    corpus_coords = all_fit_coords[: len(active_passages)]
    skill_coords = (
        all_fit_coords[len(active_passages) :]
        if skill_vecs.size > 0 and skill_vecs.shape[1] == corpus_vecs.shape[1]
        else np.empty((0, n_dims))
    )

    if projector.fallback_reason:
        st.warning(projector.fallback_reason)

    uploaded_vecs = np.empty((0, corpus_vecs.shape[1]), dtype=np.float64)
    uploaded_coords = np.empty((0, n_dims), dtype=np.float64)
    if uploaded_passages:
        uploaded_vecs = _encode_additional_texts(
            retriever=retriever,
            model_name=selected_model,
            corpus_passages=active_passages,
            texts=[p.text for p in uploaded_passages],
            config=config,
        )
        if uploaded_vecs.size > 0:
            uploaded_coords = projector.transform(uploaded_vecs)

    query_vec: np.ndarray | None = None
    query_coord: np.ndarray | None = None
    if user_query:
        q_mat = _encode_additional_texts(
            retriever=retriever,
            model_name=selected_model,
            corpus_passages=active_passages,
            texts=[user_query],
            config=config,
        )
        if q_mat.size > 0:
            query_vec = q_mat[0]
            query_coord = projector.transform(q_mat)

    fig = _build_scatter_figure(
        n_components=n_dims,
        method_label=projector.method,
        corpus_coords=corpus_coords,
        corpus_passages=active_passages,
        split_lookup=split_lookup,
        skill_coords=skill_coords,
        skills=skills,
        uploaded_coords=uploaded_coords,
        uploaded_passages=uploaded_passages,
        query_coord=query_coord,
        query_text=user_query,
    )
    with st.container(border=True):
        st.markdown(f"##### Spazio di Embedding ({projector.method.upper()} {n_dims}D · {MODEL_DISPLAY_LABELS.get(selected_model, selected_model)})")
        st.plotly_chart(fig, width="stretch")
        if projector.method == "pca" and projector.explained_variance_ratio_ is not None:
            total_var = float(np.sum(projector.explained_variance_ratio_)) * 100.0
            st.caption(
                f"PCA spiega il **{total_var:.1f}%** della varianza ({corpus_vecs.shape[1]} dimensioni originali). "
                "I vicini sottostanti usano la cosine similarity esatta nello spazio originale."
            )
        else:
            st.caption(
                f"UMAP {n_dims}D da vettori a {corpus_vecs.shape[1]} dimensioni. "
                "I vicini sottostanti usano la cosine similarity esatta nello spazio originale."
            )

    st.subheader("Passaggi più simili (spazio vettoriale originale)")
    target_options: list[tuple[str, np.ndarray, str]] = []
    if query_vec is not None:
        target_options.append((f"Query: {user_query[:70]}", query_vec, user_query))
    for idx, up in enumerate(uploaded_passages):
        if idx < uploaded_vecs.shape[0]:
            target_options.append(
                (f"CV caricato: {up.passage_id} [{up.section}]", uploaded_vecs[idx], up.text)
            )
    for idx, sk in enumerate(skills):
        if idx < skill_vecs.shape[0]:
            target_options.append(
                (f"Competenza ESCO: {sk.preferred_label_it}", skill_vecs[idx], sk.esco_description_it)
            )
    for idx, cp in enumerate(active_passages[:30]):
        target_options.append(
            (f"Passaggio: {cp.passage_id} (CV {cp.resume_id})", corpus_vecs[idx], cp.text)
        )

    if target_options:
        n_col1, n_col2 = st.columns([3.0, 1.0])
        with n_col1:
            selected_idx = st.selectbox(
                "Ispeziona i vicini di (primi 30 passaggi del corpus + query/upload/ESCO)",
                options=list(range(len(target_options))),
                format_func=lambda i: target_options[i][0],
                key="space_neighbor_target",
            )
        with n_col2:
            top_k = st.slider("Top-K", min_value=3, max_value=15, value=8, key="space_top_k")

        label, target_vec, target_desc = target_options[selected_idx]
        neighbors = EmbeddingSpaceProjector.find_original_space_neighbors(
            query_vec=target_vec,
            corpus_vectors=corpus_vecs,
            top_k=top_k,
        )

        with st.expander(f"Testo selezionato — {label}", expanded=False):
            st.write(target_desc)

        rows = []
        for rank_i, (p_idx, cos_sim) in enumerate(neighbors, start=1):
            p = active_passages[p_idx]
            rows.append(
                {
                    "Rank": rank_i,
                    "Cosine": float(np.clip(cos_sim, 0.0, 1.0)),
                    "CV": p.resume_id,
                    "Split": split_lookup.get(p.resume_id, "dev"),
                    "Sezione": p.section,
                    "Testo del passaggio": p.text,
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Cosine": st.column_config.ProgressColumn(
                    "Cosine Similarity",
                    format="%.4f",
                    min_value=0.0,
                    max_value=1.0,
                ),
            },
        )

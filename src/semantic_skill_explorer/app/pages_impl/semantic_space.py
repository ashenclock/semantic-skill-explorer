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
)
from semantic_skill_explorer.schemas import PassageRecord, SkillDefinition, SplitManifest

PRESET_QUERIES_IT: list[str] = [
    "Gestione conflitti e leadership di team interfunzionali",
    "Sviluppo backend Python, API REST e architetture cloud",
    "Analisi dati finanziari, budget e controllo di gestione",
    "Comunicazione con clienti, negoziazione e orientamento ai risultati",
    "Problem solving analitico e miglioramento continuo dei processi",
]


@st.cache_resource(show_spinner=False)
def _cached_corpus_embeddings(
    model_name: str,
    passage_ids_key: tuple[str, ...],
    skill_ids_key: tuple[str, ...],
    _passages: list[PassageRecord],
    _skills: list[SkillDefinition],
    _config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, Any, str]:
    """Cache corpus + ESCO skill embeddings per model and passage subset."""
    del passage_ids_key, skill_ids_key  # Used purely as stable cache keys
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
    """Encode new uploaded résumé passages or queries using the already-fitted retriever."""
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
    """Create interactive 2D or 3D Plotly scatter plot uniting passages, skills, uploads, and query."""
    fig = go.Figure()
    is_3d = n_components == 3
    trace_cls = go.Scatter3d if is_3d else go.Scatter

    def _axis_kwargs(coords: np.ndarray) -> dict[str, Any]:
        if is_3d:
            return {"x": coords[:, 0], "y": coords[:, 1], "z": coords[:, 2]}
        return {"x": coords[:, 0], "y": coords[:, 1]}

    # 1. Corpus résumé passages split by dev vs held-out test
    for split_name, color, opacity in [
        ("Dev Résumé Passages", "#2563EB", 0.58),
        ("Held-Out Test Passages", "#0EA5E9", 0.72),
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
                f"Section: {corpus_passages[i].section} | Split: {split_lookup.get(corpus_passages[i].resume_id, 'dev')}<br>"
                f"{corpus_passages[i].text[:180].replace(chr(10), ' ')}…"
            )
            for i in idxs
        ]
        fig.add_trace(
            trace_cls(
                **_axis_kwargs(sub_coords),
                mode="markers",
                name=split_name,
                marker=dict(
                    size=5 if is_3d else 7,
                    color=color,
                    opacity=opacity,
                    symbol="circle",
                ),
                text=hover_texts,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    # 2. ESCO Italian Skills
    if len(skills) > 0 and skill_coords.shape[0] == len(skills):
        skill_hover = [
            (
                f"<b>ESCO Skill: {s.preferred_label_it}</b> ({s.preferred_label_en})<br>"
                f"Construct: {s.psychological_construct}<br>"
                f"URI: {s.esco_uri}<br>"
                f"{s.esco_description_it[:170]}"
            )
            for s in skills
        ]
        fig.add_trace(
            trace_cls(
                **_axis_kwargs(skill_coords),
                mode="markers+text",
                name="ESCO Italian Skills",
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

    # 3. Uploaded PDF/TXT Résumé Passages projected into existing space
    if len(uploaded_passages) > 0 and uploaded_coords.shape[0] == len(uploaded_passages):
        up_hover = [
            (
                f"<b>Uploaded CV: {p.passage_id}</b><br>"
                f"Section: {p.section}<br>"
                f"{p.text[:180].replace(chr(10), ' ')}…"
            )
            for p in uploaded_passages
        ]
        fig.add_trace(
            trace_cls(
                **_axis_kwargs(uploaded_coords),
                mode="markers+text",
                name="Uploaded Résumé Passages",
                text=[f"Upload #{p.passage_index}" for p in uploaded_passages],
                textposition="bottom center",
                textfont=dict(size=10, color="#9333EA"),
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

    # 4. Natural-Language Query Vector
    if query_coord is not None and query_coord.shape[0] == 1:
        fig.add_trace(
            trace_cls(
                **_axis_kwargs(query_coord),
                mode="markers+text",
                name="User Query",
                text=["Query"],
                textposition="top center",
                textfont=dict(size=11, color="#DC2626"),
                marker=dict(
                    size=11 if is_3d else 15,
                    color="#EF4444",
                    symbol="cross" if is_3d else "x",
                    line=dict(width=2, color="#7F1D1D"),
                ),
                hovertemplate=f"<b>Natural-Language Query</b><br>{query_text}<extra></extra>",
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
            height=640,
            margin=dict(l=10, r=10, t=80, b=15),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0),
            title=dict(text=f"Semantic Embedding Space ({axis_prefix} 3D)", y=0.98),
        )
    else:
        fig.update_layout(
            xaxis_title=f"{axis_prefix} 1",
            yaxis_title=f"{axis_prefix} 2",
            height=600,
            margin=dict(l=10, r=10, t=85, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0),
            title=dict(text=f"Semantic Embedding Space ({axis_prefix} 2D)", y=0.98),
            hovermode="closest",
        )
    return fig


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render the Semantic Space Explorer page."""
    del artifacts
    st.header("Semantic Space Explorer")
    st.caption(
        "Interactive 2D/3D PCA & UMAP projection of Italian résumé passages, ESCO skills, uploaded CVs, "
        "and natural-language queries. Nearest-neighbor similarities are ALWAYS computed in the original "
        "high-dimensional embedding space."
    )

    passages: list[PassageRecord] = data.get("passages", [])
    skills: list[SkillDefinition] = data.get("skills", [])
    split_manifest: SplitManifest | None = data.get("split_manifest")
    config: dict[str, Any] = data.get("config", {})

    if not passages:
        st.warning(
            "No processed résumé passages found in `data/processed/passages.json`. "
            "Run `make data` (`scripts/prepare_dataset.py`) to build the Italian JobResQA corpus."
        )
        # Still allow uploading a single PDF/TXT to inspect parsing even without corpus
        uploaded_standalone = st.file_uploader(
            "Test PDF / TXT Résumé Parsing",
            type=["pdf", "txt"],
            key="standalone_resume_upload",
        )
        if uploaded_standalone is not None:
            try:
                parsed = parse_uploaded_resume(uploaded_standalone.name, uploaded_standalone.getvalue())
                st.success(f"Parsed {len(parsed)} passages from `{uploaded_standalone.name}` (source='uploaded').")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "passage_id": p.passage_id,
                                "section": p.section,
                                "words": p.word_count,
                                "text": p.text[:220],
                            }
                            for p in parsed
                        ]
                    ),
                    hide_index=True,
                )
            except ValueError as exc:
                st.error(str(exc))
        return

    split_lookup: dict[str, str] = {}
    if split_manifest is not None:
        for rid in split_manifest.test_resume_ids:
            split_lookup[rid] = "test"
        for rid in split_manifest.dev_resume_ids:
            split_lookup[rid] = "dev"

    # Top control bar
    all_models = [
        *EMBEDDING_MODELS_BY_TRACK["university"],
        *EMBEDDING_MODELS_BY_TRACK["research"],
    ]
    c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.0, 1.3])
    with c1:
        selected_model = st.selectbox(
            "Embedding Model (University vs Research)",
            options=all_models,
            index=0,
            format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, m),
            key="space_model_select",
        )
    with c2:
        proj_method = st.radio(
            "Projection",
            options=["pca", "umap"],
            format_func=lambda x: x.upper(),
            horizontal=True,
            key="space_proj_method",
        )
    with c3:
        n_dims = st.radio(
            "Dimensions",
            options=[2, 3],
            format_func=lambda d: f"{d}D",
            horizontal=True,
            key="space_n_dims",
        )
    with c4:
        split_filter = st.selectbox(
            "Corpus Split",
            options=["All Passages", "Dev Split Only", "Held-Out Test Only"],
            index=0,
            key="space_split_filter",
        )

    if split_filter == "Dev Split Only":
        filtered_passages = [p for p in passages if split_lookup.get(p.resume_id, "dev") != "test"]
    elif split_filter == "Held-Out Test Only":
        filtered_passages = [p for p in passages if split_lookup.get(p.resume_id, "dev") == "test"]
    else:
        filtered_passages = list(passages)

    if len(filtered_passages) < 2:
        st.info("Selected split has fewer than 2 passages; showing full corpus instead.")
        filtered_passages = list(passages)

    max_points = len(filtered_passages)
    default_points = min(250, max_points)
    if max_points > 25:
        n_display = st.slider(
            "Corpus passages to index & project",
            min_value=min(20, max_points),
            max_value=max_points,
            value=default_points,
            step=10,
            key="space_max_passages",
        )
        active_passages = filtered_passages[:n_display]
    else:
        active_passages = filtered_passages

    # Interactive query & PDF/TXT résumé upload controls
    left_ctrl, right_ctrl = st.columns([1.4, 1.2])
    with left_ctrl:
        preset_choice = st.selectbox(
            "Preset Italian HR Query (optional)",
            options=["— Custom query —", *PRESET_QUERIES_IT],
            key="space_preset_query",
        )
        default_q = "" if preset_choice == "— Custom query —" else preset_choice
        user_query = st.text_input(
            "Natural-language Italian query to project onto the semantic space",
            value=default_q,
            placeholder="es. Gestione conflitti e leadership di team interfunzionali",
            key="space_custom_query",
        ).strip()

    with right_ctrl:
        uploaded_file = st.file_uploader(
            "Upload New Italian Résumé (.pdf or .txt) — Projected into Existing Space",
            type=["pdf", "txt"],
            key="space_resume_uploader",
            help="Parsed locally with PyMuPDF (.pdf) or UTF-8 (.txt), embedded with the selected model, and projected via projector.transform().",
        )

    uploaded_passages: list[PassageRecord] = []
    if uploaded_file is not None:
        try:
            uploaded_passages = parse_uploaded_resume(
                filename=uploaded_file.name,
                content=uploaded_file.getvalue(),
            )
            st.success(
                f"Uploaded `{uploaded_file.name}` parsed into **{len(uploaded_passages)}** passage(s) "
                "and projected onto the already-fitted embedding space."
            )
        except ValueError as exc:
            st.error(f"Resume upload error: {exc}")

    # Compute embeddings
    with st.spinner(f"Computing embeddings with `{selected_model}`…"):
        corpus_vecs, skill_vecs, retriever, model_status = _cached_corpus_embeddings(
            model_name=selected_model,
            passage_ids_key=tuple(p.passage_id for p in active_passages),
            skill_ids_key=tuple(s.skill_id for s in skills),
            _passages=active_passages,
            _skills=skills,
            _config=config,
        )

    if (
        "unavailable" in model_status.lower()
        or "fell back" in model_status.lower()
        or "warning" in model_status.lower()
    ):
        st.info(model_status)

    # Fit projector strictly on corpus (+ ESCO skill) vectors, then .transform() new uploads & query!
    projector = EmbeddingSpaceProjector()
    fit_matrix = (
        np.vstack([corpus_vecs, skill_vecs])
        if skill_vecs.size > 0 and skill_vecs.shape[1] == corpus_vecs.shape[1]
        else corpus_vecs
    )
    with st.spinner(f"Fitting {proj_method.upper()} ({n_dims}D) projection…"):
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

    # Out-of-sample projection via projector.transform() for uploaded passages & query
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

    # Plot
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
    st.plotly_chart(fig, width="stretch")

    # Variance caption for PCA
    if projector.method == "pca" and projector.explained_variance_ratio_ is not None:
        total_var = float(np.sum(projector.explained_variance_ratio_)) * 100.0
        st.caption(
            f"PCA explains **{total_var:.1f}%** of variance across {n_dims}D ({corpus_vecs.shape[1]}-dim original space). "
            "Visual distances in 2D/3D are distorted by dimensionality reduction — inspect true neighbors below."
        )
    else:
        st.caption(
            f"UMAP non-linear {n_dims}D layout from {corpus_vecs.shape[1]}-dim vectors. "
            "Neighbor similarities below are computed strictly in the original vector space."
        )

    # Original-Space Neighbor Inspector
    st.subheader("Original-Space Nearest Neighbor Inspector")
    st.caption(
        "Cosine similarities are calculated directly in the original "
        f"**{corpus_vecs.shape[1]}-dimensional** embedding space (NOT 2D/3D projected coordinates)."
    )

    target_options: list[tuple[str, np.ndarray, str]] = []
    if query_vec is not None:
        target_options.append((f"User Query: {user_query[:70]}", query_vec, user_query))
    for idx, up in enumerate(uploaded_passages):
        if idx < uploaded_vecs.shape[0]:
            target_options.append(
                (f"Uploaded Passage: {up.passage_id} [{up.section}]", uploaded_vecs[idx], up.text)
            )
    for idx, sk in enumerate(skills):
        if idx < skill_vecs.shape[0]:
            target_options.append(
                (f"ESCO Skill: {sk.preferred_label_it}", skill_vecs[idx], sk.esco_description_it)
            )
    for idx, cp in enumerate(active_passages[:30]):
        target_options.append(
            (f"Corpus Passage: {cp.passage_id} (CV {cp.resume_id})", corpus_vecs[idx], cp.text)
        )

    if target_options:
        n_col1, n_col2 = st.columns([3, 1])
        with n_col1:
            selected_idx = st.selectbox(
                "Inspect neighbors of",
                options=list(range(len(target_options))),
                format_func=lambda i: target_options[i][0],
                key="space_neighbor_target",
            )
        with n_col2:
            top_k = st.slider("Top-K Neighbors", min_value=3, max_value=15, value=8, key="space_top_k")

        label, target_vec, target_desc = target_options[selected_idx]
        neighbors = EmbeddingSpaceProjector.find_original_space_neighbors(
            query_vec=target_vec,
            corpus_vectors=corpus_vecs,
            top_k=top_k,
        )

        with st.expander(f"Selected Target Text — {label}", expanded=False):
            st.write(target_desc)

        rows = []
        for rank_i, (p_idx, cos_sim) in enumerate(neighbors, start=1):
            p = active_passages[p_idx]
            rows.append(
                {
                    "Rank": rank_i,
                    "Original-Space Cosine": round(cos_sim, 4),
                    "Passage ID": p.passage_id,
                    "Resume ID": p.resume_id,
                    "Split": split_lookup.get(p.resume_id, "dev"),
                    "Section": p.section,
                    "Italian Passage Text": p.text,
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

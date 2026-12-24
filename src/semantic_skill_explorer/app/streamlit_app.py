"""Main entry point for the Semantic Skill Explorer monolithic Streamlit application."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from semantic_skill_explorer import RESEARCH_DISCLAIMER, __version__
from semantic_skill_explorer.app.pages_impl import (
    annotation_studio,
    overview,
    research_dashboard,
    search_qa,
    semantic_space,
    skill_graph,
)
from semantic_skill_explorer.app.state import (
    has_disk_embedding_cache,
    load_experiment_artifacts,
    load_processed_data,
)
from semantic_skill_explorer.app.ui_kit import (
    inject_design_system_css,
    pill_html,
    render_page_footer,
)
from semantic_skill_explorer.models.hardware import detect_hardware


@st.cache_data(show_spinner=False)
def _load_cached_data() -> dict[str, Any]:
    return load_processed_data()


@st.cache_data(show_spinner=False)
def _load_cached_artifacts() -> dict[str, Any]:
    return load_experiment_artifacts()


@st.cache_resource(show_spinner=False)
def _get_hardware_snapshot():
    return detect_hardware()


def _render_sidebar_footer(data: dict[str, Any]) -> None:
    hw = _get_hardware_snapshot()
    split_manifest = data.get("split_manifest")
    passages = data.get("passages", [])
    skills = data.get("skills", [])
    human_gold = data.get("human_gold_annotations", [])
    silver_weak = data.get("silver_annotations", [])
    config = data.get("config", {})
    sota_cached = has_disk_embedding_cache("best_small_sota", config)
    dense_cached = sota_cached or has_disk_embedding_cache("italian_biencoder", config)

    with st.sidebar:
        st.html(
            f"""
            <div class="sse-brand">
                <div class="sse-brand-name">Semantic Skill Explorer</div>
                <div class="sse-brand-tag">Italian HR NLP Platform · v{__version__}</div>
            </div>
            """
        )
        with st.expander("Stato Runtime & Dati", expanded=False):
            hw_label = hw.selected_torch_device.upper()
            badges = pill_html(f"PyTorch: {hw_label}", "indigo")
            if hw.mlx_available:
                badges += " " + pill_html(f"MLX {hw.mlx_version or ''}".strip(), "green")
            if sota_cached:
                badges += " " + pill_html("SOTA Cache Ready", "green")
            elif dense_cached:
                badges += " " + pill_html("Dense Cache Ready", "green")
            st.html(f'<div style="display:flex;flex-wrap:wrap;gap:0.25rem;margin-bottom:0.4rem;">{badges}</div>')

            if split_manifest is not None:
                st.caption(
                    f"CV: **{split_manifest.total_resumes}** "
                    f"({len(split_manifest.dev_resume_ids)} dev / {len(split_manifest.test_resume_ids)} test) · "
                    f"Passaggi: **{len(passages):,}** · Competenze: **{len(skills)}**"
                )
            else:
                st.caption(f"Passaggi: **{len(passages):,}** · Competenze: **{len(skills)}**")

            st.html(
                '<div style="display:flex;flex-wrap:wrap;gap:0.25rem;margin-top:0.2rem;">'
                + pill_html(f"Gold umani: {len(human_gold)}", "amber")
                + pill_html(f"Silver: {len(silver_weak):,}", "slate")
                + "</div>"
            )
            st.caption("Le etichette gold umane e silver sono sempre separate.")

            if st.button("Ricarica dati e artefatti", key="sidebar_reload_btn", width="stretch"):
                st.cache_data.clear()
                st.rerun()

        st.html(f'<div class="sse-disclaimer">{html.escape(RESEARCH_DISCLAIMER)}</div>')


def main() -> None:
    st.set_page_config(
        page_title="Semantic Skill Explorer — Italian HR NLP",
        page_icon=":material/hub:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_design_system_css()

    data = _load_cached_data()
    artifacts = _load_cached_artifacts()

    def _overview() -> None:
        overview.render(data, artifacts)
        render_page_footer()

    def _semantic_space() -> None:
        semantic_space.render(data, artifacts)
        render_page_footer()

    def _skill_graph() -> None:
        skill_graph.render(data, artifacts)
        render_page_footer()

    def _search_qa() -> None:
        search_qa.render(data, artifacts)
        render_page_footer()

    def _research_dashboard() -> None:
        research_dashboard.render(data, artifacts)
        render_page_footer()

    def _annotation_studio() -> None:
        annotation_studio.render(data, artifacts)
        render_page_footer()

    p_overview = st.Page(_overview, title="Overview", icon=":material/space_dashboard:", url_path="overview", default=True)
    p_space = st.Page(_semantic_space, title="Semantic Space Explorer", icon=":material/scatter_plot:", url_path="semantic-space")
    p_graph = st.Page(_skill_graph, title="Skill Evidence Graph", icon=":material/hub:", url_path="skill-graph")
    p_qa = st.Page(_search_qa, title="Search & Question Answering", icon=":material/search:", url_path="search-qa")
    p_dash = st.Page(_research_dashboard, title="Research Dashboard", icon=":material/analytics:", url_path="research-dashboard")
    p_ann = st.Page(_annotation_studio, title="Annotation Studio", icon=":material/fact_check:", url_path="annotation-studio")

    st.session_state["_sse_pages"] = {
        "overview": p_overview,
        "semantic_space": p_space,
        "skill_graph": p_graph,
        "search_qa": p_qa,
        "research_dashboard": p_dash,
        "annotation_studio": p_ann,
    }

    nav = st.navigation(
        {
            "Workspace": [p_overview, p_space, p_graph, p_qa],
            "Research & Validation": [p_dash, p_ann],
        }
    )
    _render_sidebar_footer(data)
    nav.run()


if __name__ == "__main__":
    main()

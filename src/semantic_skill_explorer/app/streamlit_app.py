"""Main entry point for the Semantic Skill Explorer interactive Streamlit research application."""

from __future__ import annotations

from typing import Any

import streamlit as st

from semantic_skill_explorer import RESEARCH_DISCLAIMER, __version__
from semantic_skill_explorer.app.pages_impl import (
    annotation_studio,
    research_dashboard,
    search_qa,
    semantic_space,
    skill_graph,
)
from semantic_skill_explorer.app.state import load_experiment_artifacts, load_processed_data
from semantic_skill_explorer.models.hardware import detect_hardware

PAGE_REGISTRY: list[tuple[str, Any]] = [
    ("Semantic Space Explorer", semantic_space.render),
    ("Skill Evidence Graph", skill_graph.render),
    ("Search & Question Answering", search_qa.render),
    ("Research Dashboard", research_dashboard.render),
    ("Annotation Studio", annotation_studio.render),
]


@st.cache_data(show_spinner=False)
def _load_cached_data() -> dict[str, Any]:
    return load_processed_data()


@st.cache_data(show_spinner=False)
def _load_cached_artifacts() -> dict[str, Any]:
    return load_experiment_artifacts()


@st.cache_resource(show_spinner=False)
def _get_hardware_snapshot():
    return detect_hardware()


def _inject_research_theme_css() -> None:
    st.markdown(
        """
        <style>
        .sse-badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.3rem;
            margin-bottom: 0.25rem;
        }
        .sse-badge-hw { background-color: #DBEAFE; color: #1E40AF; }
        .sse-badge-mlx { background-color: #D1FAE5; color: #065F46; }
        .sse-badge-gold { background-color: #FEF3C7; color: #92400E; }
        .sse-badge-silver { background-color: #E2E8F0; color: #334155; }
        .sse-disclaimer {
            background-color: #FFFBEB;
            border-left: 4px solid #D97706;
            padding: 0.65rem 0.8rem;
            border-radius: 0.35rem;
            font-size: 0.82rem;
            line-height: 1.42;
            color: #78350F;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(data: dict[str, Any]) -> str:
    hw = _get_hardware_snapshot()
    split_manifest = data.get("split_manifest")
    resumes = data.get("resumes", [])
    passages = data.get("passages", [])
    skills = data.get("skills", [])
    human_gold = data.get("human_gold_annotations", [])
    silver_weak = data.get("silver_annotations", [])

    with st.sidebar:
        st.title("Semantic Skill Explorer")
        st.caption(f"Italian HR NLP Research Platform · v{__version__}")

        page_names = [name for name, _ in PAGE_REGISTRY]
        selected_page = st.radio(
            "Navigation",
            options=page_names,
            index=0,
            key="sse_navigation_page",
        )

        st.divider()

        # Live Hardware Badge
        st.markdown("**Runtime Hardware**")
        hw_label = hw.selected_torch_device.upper()
        if hw.cuda_available and hw.cuda_device_name:
            vram = f" ({hw.cuda_total_vram_mb:.0f} MB)" if hw.cuda_total_vram_mb else ""
            hw_detail = f"CUDA · {hw.cuda_device_name}{vram}"
        elif hw.mps_available:
            hw_detail = f"Apple MPS ({hw.architecture})"
        else:
            hw_detail = f"CPU ({hw.architecture})"

        badges_html = f'<span class="sse-badge sse-badge-hw">PyTorch: {hw_label}</span>'
        if hw.mlx_available:
            ver = f" {hw.mlx_version}" if hw.mlx_version else ""
            badges_html += f'<span class="sse-badge sse-badge-mlx">MLX{ver}</span>'
        st.markdown(badges_html, unsafe_allow_html=True)
        ram_text = f" · {hw.system_ram_gb:.0f} GB RAM" if hw.system_ram_gb else ""
        st.caption(f"{hw_detail}{ram_text}")

        st.divider()

        # Dataset & Label-Provenance Summary
        st.markdown("**Dataset & Label Provenance**")
        if split_manifest is not None:
            st.caption(
                f"Résumés: **{split_manifest.total_resumes}** "
                f"(**{len(split_manifest.dev_resume_ids)}** dev / **{len(split_manifest.test_resume_ids)}** held-out test)\n\n"
                f"Passages: **{len(passages)}** · ESCO Skills: **{len(skills)}**"
            )
        else:
            st.caption(
                f"Résumés: **{len(resumes)}** · Passages: **{len(passages)}** · ESCO Skills: **{len(skills)}**\n\n"
                "Split manifest pending (`make data`)."
            )

        st.markdown(
            f'<span class="sse-badge sse-badge-gold">human_gold: {len(human_gold)}</span>'
            f'<span class="sse-badge sse-badge-silver">silver_weak: {len(silver_weak)}</span>',
            unsafe_allow_html=True,
        )
        st.caption(
            "`human_gold` = independent human annotations. `silver_weak` = weak supervision only (never mixed)."
        )

        if st.button("Reload Data & Artifacts", key="sidebar_reload_btn"):
            st.cache_data.clear()
            st.rerun()

        st.divider()

        # Persistent Ethical / Scientific Non-Diagnostic Disclaimer
        st.markdown("**Ethical & Scientific Scope**")
        st.markdown(
            f'<div class="sse-disclaimer">{RESEARCH_DISCLAIMER}</div>',
            unsafe_allow_html=True,
        )

    return selected_page


def main() -> None:
    st.set_page_config(
        page_title="Semantic Skill Explorer — Italian HR NLP",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_research_theme_css()

    data = _load_cached_data()
    artifacts = _load_cached_artifacts()
    selected_page = _render_sidebar(data)

    page_map = dict(PAGE_REGISTRY)
    renderer = page_map[selected_page]
    renderer(data, artifacts)


if __name__ == "__main__":
    main()

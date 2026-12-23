"""Page 3: Search, Grounded Question Answering & Side-by-Side Method Comparison."""

from __future__ import annotations

import html
import os
import re
from time import perf_counter
from typing import Any

import pandas as pd
import streamlit as st

from semantic_skill_explorer.app.state import (
    MODEL_DISPLAY_LABELS,
    RETRIEVAL_METHODS_BY_FAMILY,
    run_retrieval_query,
)
from semantic_skill_explorer.schemas import (
    EvidenceScore,
    PassageRecord,
    QAExample,
    QAResult,
    ResumeRecord,
    SplitManifest,
)

PRESET_SEARCH_QUERIES: list[str] = [
    "Esperienza nella gestione di team, coordinamento collaboratori e leadership",
    "Analisi dati, Python, SQL e sviluppo di dashboard di business intelligence",
    "Gestione relazioni con clienti, trattative commerciali e problem solving",
    "Pianificazione progetti, rispetto delle scadenze e lavoro in autonomia",
    "Competenze amministrative, contabilità, bilancio e controllo di gestione",
]


def _highlight_terms_html(text: str, terms: list[str], query: str) -> str:
    """Safely HTML-escape Italian passage text and highlight matched terms/query words."""
    escaped = html.escape(text)
    candidates = [t.strip() for t in terms if t and len(t.strip()) >= 3]
    if not candidates:
        candidates = [tok for tok in re.findall(r"[a-zA-ZàèéìòùÀÈÉÌÒÙ0-9]{4,}", query)]
    unique_terms = sorted(set(candidates), key=len, reverse=True)[:12]
    if not unique_terms:
        return escaped
    pattern = re.compile(
        "(" + "|".join(re.escape(html.escape(term)) for term in unique_terms) + ")",
        flags=re.IGNORECASE,
    )
    return pattern.sub(
        r'<mark style="background-color:#FEF08A;padding:0 2px;border-radius:3px;">\1</mark>',
        escaped,
    )


def _run_grounded_qa(
    *,
    question: str,
    resume_record: ResumeRecord | None,
    resume_passages: list[PassageRecord],
    mode: str,
    example_id: str,
    selected_example: QAExample | None,
    config: dict[str, Any],
    qa_generator: str = "extractive",
) -> tuple[QAResult, str]:
    """Execute grounded QA via `ResumeQAEngine` (Local MLX/PyTorch LLM, API LLM, or Extractive)."""
    start = perf_counter()
    llm_configured = bool(os.getenv("LLM_API_KEY", "").strip())
    use_local = qa_generator == "local_llm"
    use_api = qa_generator == "api_llm" and llm_configured

    try:
        from semantic_skill_explorer.models.qa import ResumeQAEngine

        rid = (
            resume_record.resume_id
            if resume_record
            else (resume_passages[0].resume_id if resume_passages else "unknown")
        )
        resume_text = (
            resume_record.text
            if resume_record
            else "\n\n".join(p.text for p in resume_passages)
        )
        if selected_example is not None and selected_example.question.strip() == question.strip():
            qa_example = selected_example
        else:
            qa_example = QAExample(
                example_id=example_id,
                resume_id=rid,
                jd_id=selected_example.jd_id if selected_example else "interactive_jd",
                resume=resume_text,
                jd=selected_example.jd if selected_example else "",
                question=question,
                short_answer="",
                explanation="",
                notes="",
                complexity_level=selected_example.complexity_level if selected_example else "Basic",
                language="it",
            )

        local_cfg = config.get("local_llm", {})
        cache_cfg = config.get("cache", {})
        cache_dir = cache_cfg.get("dir", "data/cache") if cache_cfg.get("enabled", True) else None
        local_model = local_cfg.get("mlx_model") or local_cfg.get("torch_model")

        engine = ResumeQAEngine(
            use_llm=use_api,
            use_local_llm=use_local,
            local_llm_model=local_model if use_local else None,
            cache_dir=cache_dir,
            max_new_tokens=int(local_cfg.get("max_new_tokens", 320)),
        )
        result = engine.answer(
            example=qa_example,
            passages=resume_passages,
            mode=mode,  # type: ignore[arg-type]
            top_k=4,
            include_jd=False,
        )
        if result.backend.startswith("local_"):
            hit_label = "Instant SQLite cache hit" if "[cached]" in result.backend else "Generated live on local GPU & saved to SQLite cache"
            backend_note = f"Local LLM grounded backend active (`{result.backend}`) — {hit_label}."
        elif use_api and result.backend.startswith("llm:"):
            backend_note = f"External LLM grounded backend active (`{result.backend}`)."
        else:
            backend_note = f"Transparent grounded baseline active (`{result.backend}`)."
        return result, backend_note
    except Exception as exc:
        fallback_note = (
            f"`ResumeQAEngine` mode `{mode}` unavailable ({exc}); "
            "using transparent local extractive TF-IDF fallback."
        )

    # Local TF-IDF extractive fallback if e.g. dense model weights are unavailable offline
    top_k = len(resume_passages) if mode == "full_context" else min(3, len(resume_passages))
    ranked, _, _ = run_retrieval_query(
        model_name="tfidf_cosine",
        query=question,
        passages=resume_passages,
        top_k=max(1, top_k),
        config=config,
    )
    elapsed_ms = (perf_counter() - start) * 1000.0
    passage_map = {p.passage_id: p for p in resume_passages}
    top_ids = [r.passage_id for r in ranked[:3]]
    top_texts = [passage_map[pid].text for pid in top_ids if pid in passage_map]
    short_ans = (
        top_texts[0][:220].strip() + ("…" if len(top_texts[0]) > 220 else "")
        if top_texts
        else "Nessuna evidenza testuale pertinente trovata nel curriculum selezionato."
    )
    explanation = (
        f"Estratto in modalità `{mode}` dai passaggi più rilevanti ({', '.join(top_ids)}): "
        + " | ".join(t[:180].replace("\n", " ") for t in top_texts[:2])
        if top_texts
        else "Nessun passaggio recuperato sopra soglia."
    )
    rid = (
        resume_record.resume_id
        if resume_record
        else (resume_passages[0].resume_id if resume_passages else "unknown")
    )
    return (
        QAResult(
            example_id=example_id,
            resume_id=rid,
            question=question,
            mode=mode,  # type: ignore[arg-type]
            short_answer=short_ans,
            explanation=explanation,
            retrieved_passage_ids=top_ids,
            latency_ms=round(elapsed_ms, 2),
            backend="extractive_grounded_baseline",
        ),
        fallback_note,
    )


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render Page 3: Search, Grounded QA & Side-by-Side Comparison."""
    del artifacts
    st.header("Search & Grounded Question Answering")
    st.caption(
        "Retrieve behavioral evidence passages across Lexical, Semantic, and Hybrid methods, "
        "compare two retrieval strategies side-by-side, and run grounded Italian résumé QA."
    )

    passages: list[PassageRecord] = data.get("passages", [])
    resumes: list[ResumeRecord] = data.get("resumes", [])
    qa_examples: list[QAExample] = data.get("qa_examples", [])
    split_manifest: SplitManifest | None = data.get("split_manifest")
    config: dict[str, Any] = data.get("config", {})

    if not passages:
        st.warning(
            "No processed résumé passages found in `data/processed/passages.json`. Run `make data` first."
        )
        return

    split_lookup: dict[str, str] = {}
    if split_manifest is not None:
        for rid in split_manifest.test_resume_ids:
            split_lookup[rid] = "test"
        for rid in split_manifest.dev_resume_ids:
            split_lookup[rid] = "dev"

    tab_search, tab_compare, tab_qa = st.tabs(
        [
            "Semantic & Lexical Passage Search",
            "Side-by-Side Method Comparison",
            "Grounded Résumé QA (Task C)",
        ]
    )

    all_methods = [
        *RETRIEVAL_METHODS_BY_FAMILY["lexical"],
        *RETRIEVAL_METHODS_BY_FAMILY["semantic"],
        *RETRIEVAL_METHODS_BY_FAMILY["hybrid"],
    ]

    # ------------------------------------------------------------------
    # Tab 1: Passage Search
    # ------------------------------------------------------------------
    with tab_search:
        col_preset, col_family, col_method = st.columns([2.0, 1.0, 1.8])
        with col_preset:
            preset_q = st.selectbox(
                "Preset Italian HR Research Queries",
                options=PRESET_SEARCH_QUERIES,
                key="search_preset_select",
            )
        with col_family:
            family = st.selectbox(
                "Method Family",
                options=["lexical", "semantic", "hybrid"],
                format_func=lambda f: f.capitalize(),
                key="search_family_select",
            )
        with col_method:
            family_methods = RETRIEVAL_METHODS_BY_FAMILY[family]
            selected_method = st.selectbox(
                "Retrieval Method",
                options=family_methods,
                format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, m),
                key="search_method_select",
            )

        query_text = st.text_input(
            "Natural-language Italian query",
            value=preset_q,
            key="search_query_input",
        ).strip()

        f1, f2 = st.columns([1.2, 2.0])
        with f1:
            top_k = st.slider("Top-K Passages", min_value=3, max_value=20, value=8, key="search_top_k")
        with f2:
            resume_filter = st.multiselect(
                "Filter by Résumé ID (optional)",
                options=sorted({p.resume_id for p in passages}),
                default=[],
                key="search_resume_filter",
            )

        target_passages = (
            [p for p in passages if p.resume_id in set(resume_filter)] if resume_filter else passages
        )

        if query_text and target_passages:
            with st.spinner(f"Retrieving passages using `{selected_method}`…"):
                ranked, latency_ms, status_note = run_retrieval_query(
                    model_name=selected_method,
                    query=query_text,
                    passages=target_passages,
                    top_k=top_k,
                    config=config,
                )

            passage_map = {p.passage_id: p for p in target_passages}
            m1, m2, m3 = st.columns(3)
            m1.metric("Results Returned", len(ranked))
            m2.metric("Query Latency", f"{latency_ms:.1f} ms")
            m3.metric("Corpus Passages Searched", len(target_passages))
            if "unavailable" in status_note.lower() or "fell back" in status_note.lower():
                st.info(status_note)

            for item in ranked:
                p = passage_map.get(item.passage_id)
                section = p.section if p else "GENERALE"
                full_text = p.text if p else item.text_snippet
                split_tag = split_lookup.get(item.resume_id, "dev")
                highlighted = _highlight_terms_html(full_text, item.matched_terms, query_text)
                with st.container(border=True):
                    header_left, header_right = st.columns([3.5, 1.5])
                    header_left.markdown(
                        f"**#{item.rank}** · Passage `{item.passage_id}` · **CV `{item.resume_id}`** "
                        f"· Section `{section}` · Split `{split_tag}`"
                    )
                    header_right.markdown(
                        f"<div style='text-align:right;'><b>Score: {item.score:.4f}</b></div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div style='font-size:0.95rem;line-height:1.5;'>{highlighted}</div>",
                        unsafe_allow_html=True,
                    )
                    if item.matched_terms:
                        st.caption("Matched terms: " + ", ".join(item.matched_terms[:10]))

    # ------------------------------------------------------------------
    # Tab 2: Side-by-Side Method Comparison
    # ------------------------------------------------------------------
    with tab_compare:
        st.subheader("Side-by-Side Retrieval Comparison")
        cmp_query = st.text_input(
            "Comparison Query (Italian)",
            value=PRESET_SEARCH_QUERIES[0],
            key="cmp_query_input",
        ).strip()

        mc1, mc2, mc3 = st.columns([1.8, 1.8, 1.0])
        with mc1:
            method_a = st.selectbox(
                "Method A",
                options=all_methods,
                index=0,
                format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, m),
                key="cmp_method_a",
            )
        with mc2:
            default_b = 1 if len(all_methods) > 1 else 0
            method_b = st.selectbox(
                "Method B",
                options=all_methods,
                index=default_b,
                format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, m),
                key="cmp_method_b",
            )
        with mc3:
            cmp_k = st.slider("Top-K", min_value=3, max_value=15, value=8, key="cmp_top_k")

        if cmp_query:
            with st.spinner("Running side-by-side comparison…"):
                res_a, lat_a, note_a = run_retrieval_query(
                    model_name=method_a, query=cmp_query, passages=passages, top_k=cmp_k, config=config
                )
                res_b, lat_b, note_b = run_retrieval_query(
                    model_name=method_b, query=cmp_query, passages=passages, top_k=cmp_k, config=config
                )

            ids_a = [r.passage_id for r in res_a]
            ids_b = [r.passage_id for r in res_b]
            set_a, set_b = set(ids_a), set(ids_b)
            shared = set_a & set_b
            union = set_a | set_b
            jaccard = (len(shared) / len(union)) if union else 0.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(f"Shared Passages (Top-{cmp_k})", f"{len(shared)} / {cmp_k}")
            k2.metric("Jaccard Overlap", f"{jaccard:.2%}")
            k3.metric(f"Latency A ({method_a})", f"{lat_a:.1f} ms")
            k4.metric(f"Latency B ({method_b})", f"{lat_b:.1f} ms")

            if "fell back" in note_a.lower():
                st.caption(f"Method A note: {note_a}")
            if "fell back" in note_b.lower():
                st.caption(f"Method B note: {note_b}")

            # Rank Difference Table
            rank_a_map: dict[str, EvidenceScore] = {r.passage_id: r for r in res_a}
            rank_b_map: dict[str, EvidenceScore] = {r.passage_id: r for r in res_b}
            passage_lookup = {p.passage_id: p for p in passages}
            diff_rows = []
            for pid in dict.fromkeys([*ids_a, *ids_b]):
                ra = rank_a_map.get(pid)
                rb = rank_b_map.get(pid)
                rank_a = ra.rank if ra else None
                rank_b = rb.rank if rb else None
                delta = (rank_a - rank_b) if (rank_a is not None and rank_b is not None) else None
                p = passage_lookup.get(pid)
                diff_rows.append(
                    {
                        "Passage ID": pid,
                        "Resume ID": p.resume_id if p else "",
                        f"Rank ({method_a})": rank_a,
                        f"Rank ({method_b})": rank_b,
                        "Rank Δ (A - B)": delta,
                        f"Score ({method_a})": round(ra.score, 4) if ra else None,
                        f"Score ({method_b})": round(rb.score, 4) if rb else None,
                        "Snippet": (p.text[:140] + "…") if p else "",
                    }
                )
            st.markdown("#### Rank Overlap & Differences")
            st.dataframe(pd.DataFrame(diff_rows), hide_index=True, width="stretch")

            # Side-by-side ranked passages
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"##### {MODEL_DISPLAY_LABELS.get(method_a, method_a)}")
                for item in res_a:
                    p = passage_lookup.get(item.passage_id)
                    badge = " 🔗 Shared" if item.passage_id in shared else ""
                    with st.container(border=True):
                        st.markdown(
                            f"**#{item.rank}** `{item.passage_id}` (CV `{item.resume_id}`) · "
                            f"Score `{item.score:.4f}`{badge}"
                        )
                        st.write((p.text if p else item.text_snippet)[:280])

            with col_b:
                st.markdown(f"##### {MODEL_DISPLAY_LABELS.get(method_b, method_b)}")
                for item in res_b:
                    p = passage_lookup.get(item.passage_id)
                    badge = " 🔗 Shared" if item.passage_id in shared else ""
                    with st.container(border=True):
                        st.markdown(
                            f"**#{item.rank}** `{item.passage_id}` (CV `{item.resume_id}`) · "
                            f"Score `{item.score:.4f}`{badge}"
                        )
                        st.write((p.text if p else item.text_snippet)[:280])

    # ------------------------------------------------------------------
    # Tab 3: Grounded Résumé QA (Task C)
    # ------------------------------------------------------------------
    with tab_qa:
        st.subheader("Grounded Italian Résumé Question Answering")
        from semantic_skill_explorer.models.local_llm import is_mlx_lm_available

        llm_active = bool(os.getenv("LLM_API_KEY", "").strip())
        local_mlx_ready = is_mlx_lm_available()

        gen_options = ["extractive", "local_llm"]
        if llm_active:
            gen_options.append("api_llm")
        gen_labels = {
            "extractive": "Extractive Baseline (instant, deterministic)",
            "local_llm": (
                "Local MLX LLM — Qwen3.5-4B-MLX-4bit (cached in SQLite)"
                if local_mlx_ready
                else "Local PyTorch LLM — Qwen3.5-4B (cached in SQLite)"
            ),
            "api_llm": "External API LLM (LLM_API_KEY)",
        }

        resume_by_id = {r.resume_id: r for r in resumes}
        resume_ids = sorted({p.resume_id for p in passages})

        qa_c1, qa_c2, qa_c3 = st.columns([1.2, 1.1, 1.7])
        with qa_c1:
            selected_rid = st.selectbox(
                "Select Résumé",
                options=resume_ids,
                format_func=lambda rid: f"CV {rid} (split: {split_lookup.get(rid, 'dev')})",
                key="qa_resume_select",
            )
        with qa_c2:
            qa_mode = st.selectbox(
                "QA Grounding Mode",
                options=["hybrid_rag", "bm25_rag", "dense_rag", "full_context"],
                key="qa_mode_select",
            )
        with qa_c3:
            qa_generator = st.selectbox(
                "Answer Generator",
                options=gen_options,
                index=0,
                format_func=lambda g: gen_labels.get(g, g),
                key="qa_generator_select",
            )

        if qa_generator == "local_llm":
            st.success(
                "Local LLM active (`Qwen3.5-4B-MLX-4bit` on MLX GPU / `Qwen3.5-4B` on CUDA) with persistent "
                "SQLite cache (`data/cache/llm_cache.sqlite`): repeated queries return in <1 ms with zero re-inference."
            )
        elif qa_generator == "api_llm":
            st.success("`LLM_API_KEY` detected — external API grounded LLM generation active.")
        else:
            st.info(
                "Running transparent **extractive grounded baseline** — switch **Answer Generator** "
                "to **Local MLX LLM** for neural Italian grounded QA with persistent SQLite caching."
            )

        resume_qa_items = [ex for ex in qa_examples if ex.resume_id == selected_rid]
        selected_example: QAExample | None = None
        if resume_qa_items:
            ex_idx = st.selectbox(
                "JobResQA Benchmark Question for this Résumé (or customize below)",
                options=list(range(len(resume_qa_items))),
                format_func=lambda i: f"[{resume_qa_items[i].complexity_level}] {resume_qa_items[i].question}",
                key="qa_example_select",
            )
            selected_example = resume_qa_items[ex_idx]

        qa_question = st.text_input(
            "Italian Question about the Résumé",
            value=selected_example.question
            if selected_example
            else "Quali esperienze di leadership o gestione progetti risultano dal curriculum?",
            key="qa_question_input",
        ).strip()

        resume_passages = [p for p in passages if p.resume_id == selected_rid]
        if qa_question and resume_passages:
            spinner_msg = (
                "Generating grounded Italian answer with Local LLM (or loading from SQLite cache)…"
                if qa_generator == "local_llm"
                else "Running grounded QA…"
            )
            with st.spinner(spinner_msg):
                qa_res, backend_note = _run_grounded_qa(
                    question=qa_question,
                    resume_record=resume_by_id.get(selected_rid),
                    resume_passages=resume_passages,
                    mode=qa_mode,
                    example_id=selected_example.example_id if selected_example else f"interactive_{selected_rid}",
                    selected_example=selected_example,
                    config=config,
                    qa_generator=qa_generator,
                )

            q1, q2, q3 = st.columns(3)
            q1.metric("QA Mode", qa_res.mode)
            q2.metric("Backend", qa_res.backend)
            q3.metric("Latency", f"{qa_res.latency_ms:.1f} ms")
            st.caption(backend_note)

            with st.container(border=True):
                st.markdown("##### Grounded Short Answer")
                st.write(qa_res.short_answer)
                st.markdown("##### Grounded Explanation")
                st.write(qa_res.explanation)

            if qa_res.retrieved_passage_ids:
                st.markdown("##### Supporting Retrieved Passages")
                p_map = {p.passage_id: p for p in resume_passages}
                for pid in qa_res.retrieved_passage_ids:
                    if pid in p_map:
                        with st.container(border=True):
                            st.caption(f"Passage `{pid}` · Section `{p_map[pid].section}`")
                            st.write(p_map[pid].text)

            if selected_example is not None:
                with st.expander("Reveal JobResQA Gold Reference Answer & Explanation"):
                    st.markdown(f"**Complexity Level:** `{selected_example.complexity_level}`")
                    st.markdown(f"**Gold Short Answer:** {selected_example.short_answer}")
                    st.markdown(f"**Gold Explanation:** {selected_example.explanation}")

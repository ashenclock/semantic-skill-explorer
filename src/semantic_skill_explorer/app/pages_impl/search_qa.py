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
    pick_default_cached_model,
    run_retrieval_query,
)
from semantic_skill_explorer.app.ui_kit import (
    friendly_model,
    pill_html,
    render_page_header,
    render_score_bar,
)
from semantic_skill_explorer.schemas import (
    EvidenceScore,
    PassageRecord,
    QAExample,
    QAResult,
    ResumeRecord,
    SplitManifest,
)

SHORT_SEARCH_PRESETS: dict[str, str] = {
    "Leadership & Team": "Esperienza nella gestione di team, coordinamento collaboratori e leadership",
    "Dati & Python": "Analisi dati, Python, SQL e sviluppo di dashboard di business intelligence",
    "Clienti & Problem Solving": "Gestione relazioni con clienti, trattative commerciali e problem solving",
    "Pianificazione & Autonomia": "Pianificazione progetti, rispetto delle scadenze e lavoro in autonomia",
    "Contabilità & Budget": "Competenze amministrative, contabilità, bilancio e controllo di gestione",
}

DEFAULT_QUERY = next(iter(SHORT_SEARCH_PRESETS.values()))
STOP_HIGHLIGHT_TERMS = {"esperienza", "anni", "lavoro", "attività", "ruolo", "gestione"}


def _sync_search_query_from_pill() -> None:
    chosen = st.session_state.get("search_preset_pills")
    if chosen and chosen in SHORT_SEARCH_PRESETS:
        st.session_state["search_query_input"] = SHORT_SEARCH_PRESETS[chosen]


def _highlight_terms_html(text: str, terms: list[str], query: str) -> str:
    escaped = html.escape(text)
    candidates = [
        t.strip()
        for t in terms
        if t and len(t.strip()) >= 3 and t.strip().lower() not in STOP_HIGHLIGHT_TERMS
    ]
    if not candidates:
        candidates = [
            tok
            for tok in re.findall(r"[a-zA-ZàèéìòùÀÈÉÌÒÙ0-9]{4,}", query)
            if tok.lower() not in STOP_HIGHLIGHT_TERMS
        ]
    unique_terms = sorted(set(candidates), key=len, reverse=True)[:12]
    if not unique_terms:
        return escaped
    pattern = re.compile(
        "(" + "|".join(re.escape(html.escape(term)) for term in unique_terms) + ")",
        flags=re.IGNORECASE,
    )
    return pattern.sub(
        r'<mark style="background-color:#FEF08A;color:#0F172A;padding:0 3px;border-radius:3px;">\1</mark>',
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
            resume_record.text if resume_record else "\n\n".join(p.text for p in resume_passages)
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
            hit_label = (
                "Instant SQLite cache hit (<1 ms)"
                if "[cached]" in result.backend
                else "Generated and persisted in SQLite cache"
            )
            backend_note = f"Backend LLM locale ({result.backend}) — {hit_label}."
        elif use_api and result.backend.startswith("llm:"):
            backend_note = f"Backend API esterno ({result.backend})."
        else:
            backend_note = "Baseline estrattiva deterministica attiva (zero inferenza LLM locale)."
        return result, backend_note
    except Exception as exc:
        fallback_note = f"Motore QA non disponibile ({exc}); usata baseline estrattiva TF-IDF."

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
        else "Nessuna evidenza testuale pertinente trovata."
    )
    explanation = (
        f"Estratto in modalità {mode} dai passaggi ({', '.join(top_ids)}): "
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
    """Render the polished Search & Grounded QA page."""
    del artifacts
    passages: list[PassageRecord] = data.get("passages", [])
    resumes: list[ResumeRecord] = data.get("resumes", [])
    qa_examples: list[QAExample] = data.get("qa_examples", [])
    split_manifest: SplitManifest | None = data.get("split_manifest")
    config: dict[str, Any] = data.get("config", {})

    render_page_header(
        "Search & Grounded Question Answering",
        "Recupera evidenze comportamentali con metodi lessicali, semantici e ibridi, "
        "confronta due ranking fianco a fianco e interroga i CV italiani con risposte citate.",
        badges=[
            ("Lessicale · Semantico · Ibrido", "indigo"),
            ("QA Grounded con Cache SQLite", "green"),
        ],
    )

    if not passages:
        st.warning("Nessun passaggio elaborato trovato. Esegui `make data` prima.")
        return

    split_lookup: dict[str, str] = {}
    if split_manifest is not None:
        for rid in split_manifest.test_resume_ids:
            split_lookup[rid] = "test"
        for rid in split_manifest.dev_resume_ids:
            split_lookup[rid] = "dev"

    tab_search, tab_compare, tab_qa = st.tabs(
        [
            "Ricerca Passaggi",
            "Confronto Fianco a Fianco",
            "QA Grounded su CV",
        ]
    )

    all_methods = [
        *RETRIEVAL_METHODS_BY_FAMILY["lexical"],
        *RETRIEVAL_METHODS_BY_FAMILY["semantic"],
        *RETRIEVAL_METHODS_BY_FAMILY["hybrid"],
    ]
    default_dense = pick_default_cached_model(config)
    dense_is_cached = default_dense != "tfidf_cosine"

    # ------------------------------------------------------------------
    # Tab 1: Passage Search
    # ------------------------------------------------------------------
    with tab_search:
        st.pills(
            "Query rapide in italiano",
            options=list(SHORT_SEARCH_PRESETS.keys()),
            default="Leadership & Team",
            selection_mode="single",
            key="search_preset_pills",
            on_change=_sync_search_query_from_pill,
        )
        st.session_state.setdefault("search_query_input", DEFAULT_QUERY)
        query_text = st.text_input(
            "Query di ricerca in italiano",
            key="search_query_input",
        ).strip()

        fam_col, m_col = st.columns([1.0, 2.0])
        with fam_col:
            family = st.selectbox(
                "Famiglia",
                options=["lexical", "semantic", "hybrid"],
                index=1 if dense_is_cached else 0,
                format_func=lambda f: {"lexical": "Lessicale", "semantic": "Semantico", "hybrid": "Ibrido"}[f],
                key="search_family_select",
            )
        with m_col:
            family_methods = RETRIEVAL_METHODS_BY_FAMILY[family]
            def_m_idx = family_methods.index(default_dense) if default_dense in family_methods else 0
            selected_method = st.selectbox(
                "Metodo",
                options=family_methods,
                index=def_m_idx,
                format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, friendly_model(m)),
                key="search_method_select",
            )

        with st.expander("Filtri (Top-K e ID CV)", expanded=False):
            f1, f2 = st.columns([1.0, 2.0])
            with f1:
                top_k = st.slider("Top-K Passaggi", 3, 20, 8, key="search_top_k")
            with f2:
                resume_filter = st.multiselect(
                    "Filtra per CV ID",
                    options=sorted({p.resume_id for p in passages}),
                    default=[],
                    key="search_resume_filter",
                )

        target_passages = (
            [p for p in passages if p.resume_id in set(resume_filter)] if resume_filter else passages
        )

        if query_text and target_passages:
            with st.spinner(f"Ricerca con {friendly_model(selected_method)}…"):
                ranked, latency_ms, status_note = run_retrieval_query(
                    model_name=selected_method,
                    query=query_text,
                    passages=target_passages,
                    top_k=top_k,
                    config=config,
                )

            passage_map = {p.passage_id: p for p in target_passages}
            max_sc = max((r.score for r in ranked), default=1.0) or 1.0
            score_label = "Copertura termini" if selected_method == "exact_keyword" else "Score"

            m1, m2, m3 = st.columns(3)
            m1.metric("Risultati", len(ranked))
            m2.metric("Latenza query", f"{latency_ms:.1f} ms")
            m3.metric("Corpus indicizzato", f"{len(target_passages):,} passaggi")
            if any(k in status_note.lower() for k in ("unavailable", "fell back")):
                st.info(status_note)

            for item in ranked:
                p = passage_map.get(item.passage_id)
                section = p.section if p else "GENERALE"
                full_text = p.text if p else item.text_snippet
                split_tag = split_lookup.get(item.resume_id, "dev")
                highlighted = _highlight_terms_html(full_text, item.matched_terms, query_text)
                with st.container(border=True):
                    hl, hr = st.columns([3.4, 1.35])
                    with hl:
                        badges = (
                            pill_html(f"#{item.rank}", "indigo")
                            + " "
                            + pill_html(f"CV {item.resume_id}", "slate")
                            + " "
                            + pill_html(section, "slate")
                            + " "
                            + pill_html(split_tag, "green" if split_tag == "dev" else "amber")
                        )
                        st.html(f'<div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin-bottom:0.35rem;">{badges}</div>')
                    with hr:
                        render_score_bar(float(item.score), max_score=max_sc, label=score_label)
                    st.html(
                        f'<div style="font-size:0.93rem;line-height:1.55;color:#0F172A;">{highlighted}</div>'
                    )

    # ------------------------------------------------------------------
    # Tab 2: Side-by-Side Comparison
    # ------------------------------------------------------------------
    with tab_compare:
        cmp_query = st.text_input(
            "Query di confronto (italiano)",
            value=DEFAULT_QUERY,
            key="cmp_query_input",
        ).strip()
        mc1, mc2, mc3 = st.columns([1.8, 1.8, 0.9])
        with mc1:
            method_a = st.selectbox(
                "Metodo A",
                options=all_methods,
                index=all_methods.index("bm25") if "bm25" in all_methods else 0,
                format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, friendly_model(m)),
                key="cmp_method_a",
            )
        with mc2:
            def_b = all_methods.index(default_dense) if default_dense in all_methods else 0
            method_b = st.selectbox(
                "Metodo B",
                options=all_methods,
                index=def_b,
                format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, friendly_model(m)),
                key="cmp_method_b",
            )
        with mc3:
            cmp_k = st.slider("Top-K", 3, 15, 6, key="cmp_top_k")

        if cmp_query:
            with st.spinner("Confronto metodi di retrieval…"):
                res_a, lat_a, _ = run_retrieval_query(
                    model_name=method_a, query=cmp_query, passages=passages, top_k=cmp_k, config=config
                )
                res_b, lat_b, _ = run_retrieval_query(
                    model_name=method_b, query=cmp_query, passages=passages, top_k=cmp_k, config=config
                )

            set_a = {r.passage_id for r in res_a}
            set_b = {r.passage_id for r in res_b}
            shared = set_a & set_b
            union = set_a | set_b
            jaccard = (len(shared) / len(union)) if union else 0.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Passaggi condivisi", f"{len(shared)} / {cmp_k}")
            k2.metric("Overlap Jaccard", f"{jaccard:.1%}")
            k3.metric("Latenza A", f"{lat_a:.1f} ms")
            k4.metric("Latenza B", f"{lat_b:.1f} ms")

            passage_lookup = {p.passage_id: p for p in passages}
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**{friendly_model(method_a)}**")
                for item in res_a:
                    p = passage_lookup.get(item.passage_id)
                    with st.container(border=True):
                        badge = " " + pill_html("Condiviso", "green") if item.passage_id in shared else ""
                        st.html(
                            pill_html(f"#{item.rank}", "indigo")
                            + " "
                            + pill_html(f"CV {item.resume_id}", "slate")
                            + badge
                            + f' <span style="float:right;font-size:0.8rem;font-weight:700;">{item.score:.4f}</span>'
                        )
                        st.write((p.text if p else item.text_snippet)[:260])
            with col_b:
                st.markdown(f"**{friendly_model(method_b)}**")
                for item in res_b:
                    p = passage_lookup.get(item.passage_id)
                    with st.container(border=True):
                        badge = " " + pill_html("Condiviso", "green") if item.passage_id in shared else ""
                        st.html(
                            pill_html(f"#{item.rank}", "indigo")
                            + " "
                            + pill_html(f"CV {item.resume_id}", "slate")
                            + badge
                            + f' <span style="float:right;font-size:0.8rem;font-weight:700;">{item.score:.4f}</span>'
                        )
                        st.write((p.text if p else item.text_snippet)[:260])

            with st.expander("Tabella completa differenze di rank", expanded=False):
                rank_a_map: dict[str, EvidenceScore] = {r.passage_id: r for r in res_a}
                rank_b_map: dict[str, EvidenceScore] = {r.passage_id: r for r in res_b}
                diff_rows = []
                for pid in dict.fromkeys([*(r.passage_id for r in res_a), *(r.passage_id for r in res_b)]):
                    ra, rb = rank_a_map.get(pid), rank_b_map.get(pid)
                    p = passage_lookup.get(pid)
                    diff_rows.append(
                        {
                            "CV": p.resume_id if p else "",
                            "Passaggio": pid,
                            "Rank A": ra.rank if ra else None,
                            "Rank B": rb.rank if rb else None,
                            "Score A": round(ra.score, 4) if ra else None,
                            "Score B": round(rb.score, 4) if rb else None,
                        }
                    )
                st.dataframe(pd.DataFrame(diff_rows), hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # Tab 3: Grounded Résumé QA
    # ------------------------------------------------------------------
    with tab_qa:
        from semantic_skill_explorer.models.local_llm import is_mlx_lm_available

        llm_active = bool(os.getenv("LLM_API_KEY", "").strip())
        local_mlx_ready = is_mlx_lm_available()
        gen_options = ["extractive", "local_llm"]
        if llm_active:
            gen_options.append("api_llm")
        gen_labels = {
            "extractive": "Baseline estrattiva (istantanea, zero GPU)",
            "local_llm": (
                "Qwen3.5-4B-MLX-4bit (cache SQLite)"
                if local_mlx_ready
                else "Qwen3.5-4B PyTorch (cache SQLite)"
            ),
            "api_llm": "API LLM esterna (LLM_API_KEY)",
        }

        resume_by_id = {r.resume_id: r for r in resumes}
        resume_ids = sorted({p.resume_id for p in passages})

        def _sync_qa_question_from_selection() -> None:
            rid = st.session_state.get("qa_resume_select")
            items = [ex for ex in qa_examples if ex.resume_id == rid]
            idx = int(st.session_state.get("qa_example_select") or 0)
            if items and 0 <= idx < len(items):
                st.session_state["qa_question_input"] = items[idx].question
            else:
                st.session_state["qa_question_input"] = (
                    "Quali esperienze di leadership o gestione progetti risultano dal curriculum?"
                )

        def _reset_qa_example_on_resume_change() -> None:
            st.session_state["qa_example_select"] = 0
            _sync_qa_question_from_selection()

        qa_c1, qa_c2, qa_c3 = st.columns([1.1, 1.0, 1.8])
        with qa_c1:
            selected_rid = st.selectbox(
                "CV",
                options=resume_ids,
                format_func=lambda rid: f"CV {rid} ({split_lookup.get(rid, 'dev')})",
                key="qa_resume_select",
                on_change=_reset_qa_example_on_resume_change,
            )
        with qa_c2:
            qa_mode = st.selectbox(
                "Modalità grounding",
                options=["hybrid_rag", "bm25_rag", "dense_rag", "full_context"],
                key="qa_mode_select",
            )
        with qa_c3:
            qa_generator = st.selectbox(
                "Generatore risposta",
                options=gen_options,
                index=0,
                format_func=lambda g: gen_labels.get(g, g),
                key="qa_generator_select",
            )

        resume_qa_items = [ex for ex in qa_examples if ex.resume_id == selected_rid]
        selected_example: QAExample | None = None
        if resume_qa_items:
            ex_idx = st.selectbox(
                "Domanda JobResQA",
                options=list(range(len(resume_qa_items))),
                format_func=lambda i: f"[{resume_qa_items[i].complexity_level}] {resume_qa_items[i].question}",
                key="qa_example_select",
                on_change=_sync_qa_question_from_selection,
            )
            selected_example = resume_qa_items[ex_idx]

        st.session_state.setdefault(
            "qa_question_input",
            selected_example.question
            if selected_example
            else "Quali esperienze di leadership o gestione progetti risultano dal curriculum?",
        )
        qa_question = st.text_input(
            "Domanda sul CV selezionato",
            key="qa_question_input",
        ).strip()

        resume_passages = [p for p in passages if p.resume_id == selected_rid]
        if qa_question and resume_passages:
            with st.spinner("Esecuzione QA grounded…"):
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
            q1.metric("Modalità", qa_res.mode)
            q2.metric("Backend", qa_res.backend.split(":")[0])
            q3.metric("Latenza", f"{qa_res.latency_ms:.1f} ms")
            st.caption(backend_note)

            with st.container(border=True):
                st.markdown("##### Risposta sintetica")
                st.write(qa_res.short_answer)
                st.divider()
                st.markdown("##### Spiegazione ancorata al CV")
                st.write(qa_res.explanation)

            if qa_res.retrieved_passage_ids:
                with st.expander(f"Passaggi di supporto ({len(qa_res.retrieved_passage_ids)})", expanded=True):
                    p_map = {p.passage_id: p for p in resume_passages}
                    for pid in qa_res.retrieved_passage_ids:
                        if pid in p_map:
                            st.html(
                                pill_html(pid, "indigo")
                                + " "
                                + pill_html(p_map[pid].section, "slate")
                                + f'<div class="sse-evidence-quote">{html.escape(p_map[pid].text)}</div>'
                            )

            if selected_example is not None:
                with st.expander("Mostra risposta di riferimento JobResQA"):
                    st.markdown(f"**Complessità:** {selected_example.complexity_level}")
                    st.markdown(f"**Risposta gold:** {selected_example.short_answer}")
                    st.markdown(f"**Spiegazione gold:** {selected_example.explanation}")

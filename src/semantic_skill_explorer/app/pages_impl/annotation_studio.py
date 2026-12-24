"""Page 5: Annotation Studio — Blind Priority Queue, Visual Taxonomy Editor & Inter-Rater Agreement."""

from __future__ import annotations

import hashlib
import html
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from semantic_skill_explorer.app.ui_kit import pill_html, render_page_header
from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    BehavioralIndicator,
    PassageRecord,
    SkillDefinition,
    SplitManifest,
)


def _save_taxonomy_safe(skills: list[SkillDefinition], taxonomy_path: Path) -> None:
    try:
        from semantic_skill_explorer.data.taxonomy import save_taxonomy

        save_taxonomy(skills, taxonomy_path)
    except Exception:
        taxonomy_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [s.model_dump() for s in skills]
        with taxonomy_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)


def _upsert_skill_safe(skills: list[SkillDefinition], updated: SkillDefinition) -> list[SkillDefinition]:
    try:
        from semantic_skill_explorer.data.taxonomy import upsert_skill

        return list(upsert_skill(skills, updated))
    except Exception:
        out = [s for s in skills if s.skill_id != updated.skill_id]
        out.append(updated)
        return sorted(out, key=lambda s: s.skill_id)


def _save_annotations_safe(records: list[AnnotationRecord], path: Path) -> None:
    if path.name == "silver_labels.csv":
        raise ValueError("Refusing to overwrite silver_labels.csv from Annotation Studio.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from semantic_skill_explorer.data.annotations import save_annotations_csv

        save_annotations_csv(records, path)
    except Exception:
        pd.DataFrame([r.model_dump() for r in records]).to_csv(path, index=False)


def _build_template_csv_bytes(passages: list[PassageRecord], skills: list[SkillDefinition], max_rows: int = 100) -> bytes:
    try:
        import tempfile

        from semantic_skill_explorer.data.annotations import export_annotation_template_csv

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "template.csv"
            export_annotation_template_csv(passages, skills, tmp_path, max_passages=max_rows)
            return tmp_path.read_bytes()
    except Exception:
        rows = [
            {
                "annotation_id": "",
                "passage_id": p.passage_id,
                "resume_id": p.resume_id,
                "skill_id": sk.skill_id,
                "skill_label_it": sk.preferred_label_it,
                "passage_text": p.text,
                "label": "",
                "evidence_explicitness": "",
                "relevance_grade": "",
                "label_source": "human_gold",
                "annotator_id": "",
                "rationale": "",
                "created_at": "",
            }
            for p in passages[: min(max_rows, 50)]
            for sk in skills[: min(5, len(skills))]
        ]
        buf = io.StringIO()
        pd.DataFrame(rows).to_csv(buf, index=False)
        return buf.getvalue().encode("utf-8")


def _compute_agreement_safe(records: list[AnnotationRecord]) -> dict[str, Any]:
    try:
        from semantic_skill_explorer.data.annotations import compute_inter_rater_agreement

        res = compute_inter_rater_agreement(records)
        if isinstance(res, dict):
            return res
    except Exception:
        pass

    from sklearn.metrics import cohen_kappa_score

    annotators = sorted({r.annotator_id for r in records if r.annotator_id})
    by_annotator: dict[str, dict[tuple[str, str], int]] = {a: {} for a in annotators}
    for r in records:
        if r.annotator_id:
            by_annotator[r.annotator_id][(r.passage_id, r.skill_id)] = int(r.label)

    pairwise: list[dict[str, Any]] = []
    for i in range(len(annotators)):
        for j in range(i + 1, len(annotators)):
            a1, a2 = annotators[i], annotators[j]
            common = sorted(set(by_annotator[a1].keys()) & set(by_annotator[a2].keys()))
            if not common:
                continue
            y1 = [by_annotator[a1][k] for k in common]
            y2 = [by_annotator[a2][k] for k in common]
            pct = sum(int(u == v) for u, v in zip(y1, y2)) / len(common)
            kappa = 1.0 if len(set(y1) | set(y2)) <= 1 else float(cohen_kappa_score(y1, y2))
            pairwise.append(
                {
                    "Annotatore 1": a1,
                    "Annotatore 2": a2,
                    "Casi condivisi": len(common),
                    "Accordo": round(pct, 4),
                    "Cohen's κ": round(kappa, 4),
                }
            )
    return {
        "annotator_count": len(annotators),
        "annotators": annotators,
        "shared_item_count": len(pairwise),
        "cohens_kappa_mean": round(sum(p["Cohen's κ"] for p in pairwise) / len(pairwise), 4) if pairwise else None,
        "percent_agreement_mean": round(sum(p["Accordo"] for p in pairwise) / len(pairwise), 4) if pairwise else None,
        "pairwise": pairwise,
    }


def _parse_uploaded_annotation_csv(raw_bytes: bytes) -> list[AnnotationRecord]:
    df = pd.read_csv(io.BytesIO(raw_bytes)).fillna("")
    parsed: list[AnnotationRecord] = []
    for idx, row in enumerate(df.to_dict(orient="records")):
        if str(row.get("label", "")).strip() == "":
            continue
        label_val = int(float(row["label"]))
        rel_raw = str(row.get("relevance_grade", "")).strip()
        rel_val = int(float(rel_raw)) if rel_raw != "" else (2 if label_val == 1 else 0)
        expl = str(row.get("evidence_explicitness", "")).strip().lower()
        if expl not in ("explicit", "implicit", "none"):
            expl = "explicit" if label_val == 1 else "none"
        ann_id = str(row.get("annotation_id", "")).strip()
        if not ann_id:
            seed = f"{row.get('passage_id')}|{row.get('skill_id')}|{row.get('annotator_id')}|{idx}"
            ann_id = f"gold_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:10]}"
        parsed.append(
            AnnotationRecord(
                annotation_id=ann_id,
                passage_id=str(row["passage_id"]).strip(),
                resume_id=str(row["resume_id"]).strip(),
                skill_id=str(row["skill_id"]).strip(),
                label=1 if label_val == 1 else 0,
                evidence_explicitness=expl,  # type: ignore[arg-type]
                relevance_grade=rel_val if rel_val in (0, 1, 2) else 0,  # type: ignore[arg-type]
                label_source="human_gold",
                annotator_id=str(row.get("annotator_id", "imported_annotator")).strip() or "imported_annotator",
                rationale=str(row.get("rationale", "")).strip(),
                created_at=str(row.get("created_at", "")).strip() or datetime.now(timezone.utc).isoformat(),
            )
        )
    return parsed


def _rel_display_path(path: Path) -> str:
    txt = str(path)
    for marker in ("configs/", "data/"):
        if marker in txt:
            return marker + txt.split(marker, 1)[1]
    return path.name


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render Page 5: Blind, Above-the-Fold Psychologist Annotation Studio."""
    del artifacts
    skills: list[SkillDefinition] = list(data.get("skills", []))
    passages: list[PassageRecord] = data.get("passages", [])
    split_manifest: SplitManifest | None = data.get("split_manifest")
    gold_annotations: list[AnnotationRecord] = list(data.get("human_gold_annotations", []))
    priority_queue: list[dict[str, Any]] = list(data.get("priority_review_queue", []))
    paths: dict[str, Path] = data.get("paths", {})
    taxonomy_path = paths.get("taxonomy_path", Path("configs/esco_taxonomy_it.json"))
    gold_path = paths.get("gold_annotations_path", Path("data/annotations/human_gold_annotations.csv"))

    # Surface any flash toast saved across st.rerun()
    flash_msg = st.session_state.pop("_ann_flash_msg", None)
    if flash_msg:
        st.toast(flash_msg)

    render_page_header(
        "Annotation Studio",
        "Workspace cieco per psicologi del lavoro e ricercatori: revisione prioritaria dei casi ambigui "
        "in human_gold_annotations.csv, editor visuale ESCO e accordo inter-rater.",
        badges=[
            (f"Gold umani: {len(gold_annotations)}", "amber"),
            (f"Coda prioritaria: {len(priority_queue)}", "indigo"),
            ("Separato dalle etichette silver", "green"),
        ],
    )

    split_lookup: dict[str, str] = {}
    if split_manifest is not None:
        for rid in split_manifest.test_resume_ids:
            split_lookup[rid] = "test"
        for rid in split_manifest.dev_resume_ids:
            split_lookup[rid] = "dev"

    tab_label, tab_tax, tab_irr = st.tabs(
        [
            "Priority Review Queue & Labeling",
            "ESCO Taxonomy & Indicators",
            "Export, Import & Agreement",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Blind Guided Priority Review Queue & Human Gold Labeling
    # ------------------------------------------------------------------
    with tab_label:
        skill_map = {s.skill_id: s for s in skills}
        passage_map = {p.passage_id: p for p in passages}
        reviewed_keys = {(a.passage_id, a.skill_id) for a in gold_annotations}

        mode_col, rater_col, blind_col = st.columns([1.45, 1.0, 0.9])
        with mode_col:
            queue_options = ["Sfoglia tutti i passaggi"]
            if priority_queue:
                queue_options.insert(0, f"Coda disaccordi ({len(priority_queue)})")
            labeling_mode = st.radio(
                "Flusso di lavoro",
                options=queue_options,
                horizontal=True,
                key="ann_workflow_mode",
            )
        with rater_col:
            annotator_id = st.text_input(
                "ID annotatore",
                value="",
                placeholder="es. psicologo_rossi",
                key="ann_annotator_id",
            ).strip()
        with blind_col:
            st.write("")
            show_panel_votes = st.toggle(
                "Mostra voti pannello AI",
                value=False,
                key="ann_show_panel_votes",
                help="Mantieni disattivato per un'annotazione rigorosamente cieca.",
            )

        current_passage: PassageRecord | None = None
        current_skill: SkillDefinition | None = None
        panel_hint = ""
        is_viewing_test = False
        q_idx: int | None = None

        if labeling_mode.startswith("Coda disaccordi") and priority_queue:
            reviewed_in_q = sum(
                1
                for q in priority_queue
                if (str(q.get("passage_id")), str(q.get("skill_id"))) in reviewed_keys
            )
            st.progress(
                reviewed_in_q / max(1, len(priority_queue)),
                text=f"Revisionati {reviewed_in_q} / {len(priority_queue)} casi prioritari",
            )
            st.session_state.setdefault("ann_queue_idx", 0)
            if st.session_state["ann_queue_idx"] >= len(priority_queue):
                st.session_state["ann_queue_idx"] = 0

            q_idx = st.selectbox(
                "Seleziona caso da valutare",
                options=list(range(len(priority_queue))),
                format_func=lambda i: (
                    f"{'Fatto · ' if (str(priority_queue[i].get('passage_id')), str(priority_queue[i].get('skill_id'))) in reviewed_keys else ''}"
                    f"#{i + 1} · CV {priority_queue[i].get('resume_id')} · "
                    f"{skill_map[str(priority_queue[i].get('skill_id'))].preferred_label_it if str(priority_queue[i].get('skill_id')) in skill_map else priority_queue[i].get('skill_id')}"
                    + (f" ({priority_queue[i].get('panel_pos_votes')}/3 voti AI)" if show_panel_votes else "")
                ),
                key="ann_queue_idx",
            )
            q_item = priority_queue[q_idx]
            current_passage = passage_map.get(str(q_item.get("passage_id", "")))
            current_skill = skill_map.get(str(q_item.get("skill_id", "")))
            panel_hint = str(q_item.get("panel_rationales", "")).strip()
            is_viewing_test = split_lookup.get(str(q_item.get("resume_id", "")), "dev") == "test"
        elif passages and skills:
            a1, a2, a3 = st.columns([1.0, 1.0, 1.4])
            with a1:
                split_view = st.selectbox(
                    "Split",
                    options=["dev_only", "all", "test_heldout"],
                    format_func=lambda s: {"dev_only": "Dev (Consigliato)", "all": "Tutti", "test_heldout": "Held-Out Test"}[s],
                    key="ann_split_filter",
                )
            eligible = (
                [p for p in passages if split_lookup.get(p.resume_id, "dev") != "test"]
                if split_view == "dev_only"
                else ([p for p in passages if split_lookup.get(p.resume_id, "dev") == "test"] if split_view == "test_heldout" else passages)
            )
            with a2:
                avail_rids = sorted({p.resume_id for p in eligible})
                selected_rid = st.selectbox("ID CV", options=avail_rids or ["<none>"], key="ann_resume_filter")
            with a3:
                selected_sid = st.selectbox(
                    "Competenza ESCO target",
                    options=[s.skill_id for s in skills],
                    format_func=lambda sid: skill_map[sid].preferred_label_it,
                    key="ann_skill_filter",
                )
            resume_ps = [p for p in eligible if p.resume_id == selected_rid]
            if resume_ps:
                p_idx = st.selectbox(
                    "Passaggio",
                    options=list(range(len(resume_ps))),
                    format_func=lambda i: f"{resume_ps[i].passage_id} [{resume_ps[i].section}] — {resume_ps[i].text[:70]}…",
                    key="ann_passage_select",
                )
                current_passage = resume_ps[p_idx]
            current_skill = skill_map.get(selected_sid)
            is_viewing_test = split_view == "test_heldout" or split_lookup.get(selected_rid, "dev") == "test"

        if is_viewing_test:
            st.warning(
                "Protocollo test cieco: questo passaggio appartiene ai 25 CV di test bloccati. "
                "Valuta solo in base all'evidenza testuale."
            )

        if current_passage is not None and current_skill is not None:
            left_p, right_s = st.columns([1.35, 1.0])
            with left_p:
                with st.container(border=True):
                    st.html(
                        pill_html(f"CV {current_passage.resume_id}", "indigo")
                        + " "
                        + pill_html(current_passage.section, "slate")
                        + " "
                        + pill_html(current_passage.passage_id, "slate")
                    )
                    st.html(f'<div class="sse-evidence-quote">{html.escape(current_passage.text)}</div>')
                    if show_panel_votes and panel_hint:
                        with st.expander("Note di disaccordo del pannello AI", expanded=False):
                            st.caption(panel_hint)

                # Compact form placed directly under passage so decision sits above the fold
                with st.form(key="passage_annotation_form"):
                    fc1, fc2, fc3 = st.columns(3)
                    with fc1:
                        label_val = st.radio(
                            "Evidenza presente?",
                            options=[0, 1],
                            format_func=lambda v: "0 — No" if v == 0 else "1 — Sì",
                            horizontal=True,
                        )
                    with fc2:
                        explicitness = st.selectbox(
                            "Tipo evidenza",
                            ["none", "implicit", "explicit"],
                            index=1,
                            help="Se Evidenza=0 viene salvato automaticamente 'none'.",
                        )
                    with fc3:
                        relevance = st.selectbox(
                            "Rilevanza",
                            [0, 1, 2],
                            format_func=lambda g: {0: "0 — Non rilevante", 1: "1 — Parziale", 2: "2 — Forte"}[g],
                        )
                    rationale = st.text_input(
                        "Motivazione breve (cita le parole esatte del passaggio)",
                        placeholder="es. Descrive il coordinamento operativo del reparto",
                    ).strip()
                    save_ann = st.form_submit_button("Salva etichetta human gold", type="primary", width="stretch")

                if save_ann:
                    if not annotator_id:
                        st.error("Inserisci un ID annotatore univoco prima di salvare.")
                    elif label_val == 1 and explicitness == "none":
                        st.error("Se Evidenza presente = Sì, seleziona 'implicit' oppure 'explicit'.")
                    else:
                        final_expl = "none" if label_val == 0 else explicitness
                        seed = f"{current_passage.passage_id}|{current_skill.skill_id}|{annotator_id}"
                        ann_id = f"gold_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]}"
                        new_rec = AnnotationRecord(
                            annotation_id=ann_id,
                            passage_id=current_passage.passage_id,
                            resume_id=current_passage.resume_id,
                            skill_id=current_skill.skill_id,
                            label=label_val,  # type: ignore[arg-type]
                            evidence_explicitness=final_expl,  # type: ignore[arg-type]
                            relevance_grade=relevance,  # type: ignore[arg-type]
                            label_source="human_gold",
                            annotator_id=annotator_id,
                            rationale=rationale,
                            created_at=datetime.now(timezone.utc).isoformat(),
                        )
                        merged = [
                            r
                            for r in gold_annotations
                            if not (
                                r.passage_id == new_rec.passage_id
                                and r.skill_id == new_rec.skill_id
                                and r.annotator_id == new_rec.annotator_id
                            )
                        ]
                        merged.append(new_rec)
                        _save_annotations_safe(merged, gold_path)
                        st.cache_data.clear()
                        st.session_state["_ann_flash_msg"] = f"Salvata {ann_id} in {_rel_display_path(gold_path)}"
                        if q_idx is not None and q_idx + 1 < len(priority_queue):
                            st.session_state["ann_queue_idx"] = q_idx + 1
                        st.rerun()

            with right_s:
                with st.container(border=True):
                    st.markdown(f"**{current_skill.preferred_label_it}**")
                    st.caption(current_skill.psychological_construct)
                    st.write(current_skill.custom_psychological_definition_it or current_skill.esco_description_it)
                    if current_skill.behavioral_indicators:
                        with st.expander("Rubrica indicatori comportamentali", expanded=False):
                            for ind in current_skill.behavioral_indicators:
                                st.markdown(f"- **{ind.label}**: {ind.description}")

    # ------------------------------------------------------------------
    # Tab 2: Visual ESCO Taxonomy Editor (per-skill isolated widget keys!)
    # ------------------------------------------------------------------
    with tab_tax:
        st.caption(f"Salvataggio diretto in {_rel_display_path(taxonomy_path)}.")
        skill_choices = ["new_skill", *[s.skill_id for s in skills]]
        selected_choice = st.selectbox(
            "Seleziona competenza ESCO",
            options=skill_choices,
            index=1 if len(skill_choices) > 1 else 0,
            format_func=lambda cid: (
                "Nuova competenza ESCO"
                if cid == "new_skill"
                else next(
                    (f"{'[Validata] ' if s.validated_by_researcher else ''}{s.preferred_label_it} ({s.skill_id})" for s in skills if s.skill_id == cid),
                    cid,
                )
            ),
            key="tax_skill_selector",
        )
        existing: SkillDefinition | None = next((s for s in skills if s.skill_id == selected_choice), None)
        k_sfx = selected_choice

        ind_rows = [
            {
                "indicator_id": ind.indicator_id,
                "label": ind.label,
                "description": ind.description,
                "cue_phrases_it": ", ".join(ind.cue_phrases_it),
                "evidence_type": ind.evidence_type,
            }
            for ind in (existing.behavioral_indicators if existing else [])
        ]

        with st.container(border=True):
            c1, c2 = st.columns(2)
            with c1:
                skill_id = st.text_input("Skill ID", value=existing.skill_id if existing else "", key=f"tax_id_{k_sfx}").strip()
                preferred_label_it = st.text_input("Etichetta preferita (IT)", value=existing.preferred_label_it if existing else "", key=f"tax_it_{k_sfx}").strip()
                preferred_label_en = st.text_input("Etichetta preferita (EN)", value=existing.preferred_label_en if existing else "", key=f"tax_en_{k_sfx}").strip()
                esco_uri = st.text_input("URI ESCO", value=existing.esco_uri if existing else "http://data.europa.eu/esco/skill/", key=f"tax_uri_{k_sfx}").strip()
            with c2:
                psychological_construct = st.text_input("Costrutto psicologico", value=existing.psychological_construct if existing else "", key=f"tax_psych_{k_sfx}").strip()
                validated = st.checkbox("Validata da psicologo del lavoro", value=existing.validated_by_researcher if existing else False, key=f"tax_val_{k_sfx}")
                alt_labels_raw = st.text_input("Etichette alternative IT (virgola)", value=", ".join(existing.alternative_labels_it) if existing else "", key=f"tax_alt_{k_sfx}")
                synonyms_raw = st.text_input("Sinonimi IT (virgola)", value=", ".join(existing.synonyms_it) if existing else "", key=f"tax_syn_{k_sfx}")

            esco_desc_it = st.text_area("Descrizione ESCO (IT)", value=existing.esco_description_it if existing else "", height=75, key=f"tax_desc_{k_sfx}").strip()
            custom_psych_def = st.text_area("Definizione psicologica operativa (IT)", value=existing.custom_psychological_definition_it if existing else "", height=80, key=f"tax_cdef_{k_sfx}").strip()

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                pos_examples_raw = st.text_area("Esempi positivi (uno per riga)", value="\n".join(existing.positive_examples_it) if existing else "", height=90, key=f"tax_pos_{k_sfx}")
            with p_col2:
                neg_examples_raw = st.text_area("Controesempi negativi (uno per riga)", value="\n".join(existing.negative_examples_it) if existing else "", height=90, key=f"tax_neg_{k_sfx}")

            st.markdown("**Indicatori comportamentali** *(modificabili in tabella)*")
            edited_inds_df = st.data_editor(
                pd.DataFrame(
                    ind_rows
                    or [{"indicator_id": "ind_01", "label": "", "description": "", "cue_phrases_it": "", "evidence_type": "implicit"}]
                ),
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                column_config={
                    "evidence_type": st.column_config.SelectboxColumn("Tipo", options=["explicit", "implicit", "both"]),
                },
                key=f"tax_inds_editor_{k_sfx}",
            )
            researcher_notes = st.text_area("Note ricercatore", value=existing.researcher_notes if existing else "", height=65, key=f"tax_notes_{k_sfx}").strip()

            if st.button("Salva competenza nella tassonomia ESCO", type="primary", key=f"tax_save_btn_{k_sfx}"):
                if not skill_id or not preferred_label_it:
                    st.error("Skill ID ed Etichetta preferita (IT) sono obbligatori.")
                else:
                    try:
                        parsed_inds: list[BehavioralIndicator] = []
                        for row in edited_inds_df.fillna("").to_dict(orient="records"):
                            if not str(row.get("label", "")).strip():
                                continue
                            parsed_inds.append(
                                BehavioralIndicator(
                                    indicator_id=str(row.get("indicator_id", "ind")).strip() or "ind",
                                    label=str(row["label"]).strip(),
                                    description=str(row.get("description", "")).strip(),
                                    cue_phrases_it=[x.strip() for x in str(row.get("cue_phrases_it", "")).split(",") if x.strip()],
                                    evidence_type=str(row.get("evidence_type", "implicit")) if str(row.get("evidence_type")) in ("explicit", "implicit", "both") else "implicit",  # type: ignore[arg-type]
                                )
                            )
                        updated_skill = SkillDefinition(
                            skill_id=skill_id,
                            esco_uri=esco_uri or f"http://data.europa.eu/esco/skill/{skill_id}",
                            esco_version=existing.esco_version if existing else "v1.2.0",
                            preferred_label_it=preferred_label_it,
                            preferred_label_en=preferred_label_en or preferred_label_it,
                            esco_description_it=esco_desc_it,
                            alternative_labels_it=[x.strip() for x in alt_labels_raw.split(",") if x.strip()],
                            synonyms_it=[x.strip() for x in synonyms_raw.split(",") if x.strip()],
                            psychological_construct=psychological_construct or preferred_label_it,
                            custom_psychological_definition_it=custom_psych_def,
                            behavioral_indicators=parsed_inds,
                            positive_examples_it=[ln.strip() for ln in pos_examples_raw.splitlines() if ln.strip()],
                            negative_examples_it=[ln.strip() for ln in neg_examples_raw.splitlines() if ln.strip()],
                            validated_by_researcher=validated,
                            researcher_notes=researcher_notes,
                            updated_at=datetime.now(timezone.utc).isoformat(),
                        )
                        _save_taxonomy_safe(_upsert_skill_safe(skills, updated_skill), taxonomy_path)
                        st.cache_data.clear()
                        st.session_state["_ann_flash_msg"] = f"Competenza {skill_id} salvata."
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Errore di validazione: {exc}")

    # ------------------------------------------------------------------
    # Tab 3: Export, Import & Inter-Rater Agreement (deduplicated pool!)
    # ------------------------------------------------------------------
    with tab_irr:
        ex1, ex2 = st.columns(2)
        with ex1:
            st.download_button(
                label="Scarica template vuoto CSV",
                data=_build_template_csv_bytes(passages, skills),
                file_name="human_gold_annotation_template.csv",
                mime="text/csv",
                width="stretch",
                key="download_blank_template_btn",
            )
        with ex2:
            gold_csv_bytes = (
                pd.DataFrame([r.model_dump() for r in gold_annotations]).to_csv(index=False).encode("utf-8")
                if gold_annotations
                else b"annotation_id,passage_id,resume_id,skill_id,label,evidence_explicitness,relevance_grade,label_source,annotator_id,rationale,created_at\n"
            )
            st.download_button(
                label=f"Scarica human_gold CSV ({len(gold_annotations)} righe)",
                data=gold_csv_bytes,
                file_name="human_gold_annotations.csv",
                mime="text/csv",
                width="stretch",
                key="download_human_gold_btn",
            )

        uploaded_csvs = st.file_uploader(
            "Importa CSV compilati da annotatori umani",
            type=["csv"],
            accept_multiple_files=True,
            key="irr_csv_uploader",
        )
        imported_records: list[AnnotationRecord] = []
        if uploaded_csvs:
            for up in uploaded_csvs:
                try:
                    imported_records.extend(_parse_uploaded_annotation_csv(up.getvalue()))
                except Exception as exc:
                    st.error(f"Errore lettura {up.name}: {exc}")
            if imported_records and st.button("Unisci in human_gold_annotations.csv", key="merge_imported_gold_btn"):
                dedup = {(r.passage_id, r.skill_id, r.annotator_id): r for r in gold_annotations}
                for r in imported_records:
                    dedup[(r.passage_id, r.skill_id, r.annotator_id)] = r.model_copy(update={"label_source": "human_gold"})
                _save_annotations_safe(list(dedup.values()), gold_path)
                st.cache_data.clear()
                st.session_state["_ann_flash_msg"] = f"Unite {len(dedup)} righe human_gold."
                st.rerun()

        st.markdown("### Affidabilità inter-rater")
        dedup_pool = {(r.passage_id, r.skill_id, r.annotator_id): r for r in gold_annotations}
        for r in imported_records:
            dedup_pool[(r.passage_id, r.skill_id, r.annotator_id)] = r
        pool_records = list(dedup_pool.values())

        if not pool_records:
            st.info(
                "Nessuna annotazione umana gold registrata. Annota casi condivisi con almeno 2 ID annotatore distinti "
                "(o importa i CSV) per calcolare Cohen's κ e Krippendorff's α."
            )
        else:
            irr = _compute_agreement_safe(pool_records)
            r1, r2, r3, r4 = st.columns(4)
            n_ann = irr.get("n_annotators", irr.get("annotator_count", len({r.annotator_id for r in pool_records})))
            kappa_val = irr.get("cohens_kappa", irr.get("cohens_kappa_mean"))
            alpha_nom = irr.get("krippendorff_alpha_nominal", irr.get("krippendorffs_alpha"))
            pct_val = irr.get("percent_agreement", irr.get("percent_agreement_mean"))
            r1.metric("Annotatori", n_ann)
            r2.metric("Cohen's κ", f"{kappa_val:.4f}" if isinstance(kappa_val, (int, float)) else "Servono ≥2")
            r3.metric("Krippendorff's α", f"{alpha_nom:.4f}" if isinstance(alpha_nom, (int, float)) else "Servono ≥2")
            r4.metric("Accordo %", f"{pct_val:.1%}" if isinstance(pct_val, (int, float)) else "Servono ≥2")
            pairwise = irr.get("pairwise") or irr.get("pairwise_kappa")
            if isinstance(pairwise, list) and pairwise:
                st.dataframe(pd.DataFrame(pairwise), hide_index=True, width="stretch")

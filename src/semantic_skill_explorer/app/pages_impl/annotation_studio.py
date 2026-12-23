"""Page 5: Annotation Studio — Psychologist Taxonomy Editor, Human Gold Labeling & Inter-Rater Agreement."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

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
    """Save strictly human gold annotations — NEVER touches silver_labels.csv."""
    if path.name == "silver_labels.csv":
        raise ValueError("Refusing to overwrite silver_labels.csv from Annotation Studio.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from semantic_skill_explorer.data.annotations import save_annotations_csv

        save_annotations_csv(records, path)
    except Exception:
        df = pd.DataFrame([r.model_dump() for r in records])
        df.to_csv(path, index=False)


def _build_template_csv_bytes(passages: list[PassageRecord], skills: list[SkillDefinition], max_rows: int = 100) -> bytes:
    """Generate a blank human-gold annotation template CSV."""
    try:
        import tempfile

        from semantic_skill_explorer.data.annotations import export_annotation_template_csv

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "template.csv"
            export_annotation_template_csv(passages, skills, tmp_path, max_passages=max_rows)
            return tmp_path.read_bytes()
    except Exception:
        rows = []
        for p in passages[: min(max_rows, 50)]:
            for sk in skills[: min(5, len(skills))]:
                rows.append(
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
                )
        buf = io.StringIO()
        pd.DataFrame(rows).to_csv(buf, index=False)
        return buf.getvalue().encode("utf-8")


def _compute_agreement_safe(records: list[AnnotationRecord]) -> dict[str, Any]:
    """Compute Cohen's kappa, Krippendorff's alpha, and percent agreement across independent annotators."""
    try:
        from semantic_skill_explorer.data.annotations import compute_inter_rater_agreement

        res = compute_inter_rater_agreement(records)
        if isinstance(res, dict):
            return res
    except Exception:
        pass

    # Pure local fallback implementation of pairwise Cohen's kappa, percent agreement, and nominal Krippendorff's alpha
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
            if len(set(y1) | set(y2)) <= 1:
                kappa = 1.0
            else:
                kappa = float(cohen_kappa_score(y1, y2))
            pairwise.append(
                {
                    "annotator_1": a1,
                    "annotator_2": a2,
                    "shared_items": len(common),
                    "percent_agreement": round(pct, 4),
                    "cohens_kappa": round(kappa, 4),
                }
            )

    # Nominal Krippendorff's alpha across all items with >= 2 raters
    items: dict[tuple[str, str], list[int]] = {}
    for r in records:
        if r.annotator_id:
            items.setdefault((r.passage_id, r.skill_id), []).append(int(r.label))

    multi_items = [vals for vals in items.values() if len(vals) >= 2]
    alpha: float | None = None
    if multi_items:
        total_n = sum(len(v) for v in multi_items)
        do_num = 0.0
        for vals in multi_items:
            m = len(vals)
            disagreements = sum(1 for x in vals for y in vals if x != y)
            do_num += disagreements / (m - 1)
        do = do_num / total_n

        all_vals = [x for vals in multi_items for x in vals]
        n0 = all_vals.count(0)
        n1 = all_vals.count(1)
        de = (2 * n0 * n1) / (total_n * (total_n - 1)) if total_n > 1 else 0.0
        alpha = 1.0 if de == 0.0 else round(1.0 - (do / de), 4)

    mean_kappa = (
        round(sum(p["cohens_kappa"] for p in pairwise) / len(pairwise), 4) if pairwise else None
    )
    mean_pct = (
        round(sum(p["percent_agreement"] for p in pairwise) / len(pairwise), 4) if pairwise else None
    )

    return {
        "annotator_count": len(annotators),
        "annotators": annotators,
        "shared_item_count": len(multi_items),
        "cohens_kappa_mean": mean_kappa,
        "krippendorffs_alpha": alpha,
        "percent_agreement_mean": mean_pct,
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


def render(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Render Page 5: Annotation Studio (Taxonomy Editor, Passage Labeling & Inter-Rater Agreement)."""
    del artifacts
    st.header("Annotation Studio — Psychologist & Researcher Workspace")
    st.caption(
        "Manage Italian ESCO skill constructs & behavioral indicators, create independent `human_gold` "
        "passage annotations (strictly isolated from `silver_labels.csv`), and measure inter-rater reliability."
    )

    skills: list[SkillDefinition] = list(data.get("skills", []))
    passages: list[PassageRecord] = data.get("passages", [])
    split_manifest: SplitManifest | None = data.get("split_manifest")
    gold_annotations: list[AnnotationRecord] = list(data.get("human_gold_annotations", []))
    paths: dict[str, Path] = data.get("paths", {})
    taxonomy_path = paths.get("taxonomy_path", Path("configs/esco_taxonomy_it.json"))
    gold_path = paths.get("gold_annotations_path", Path("data/annotations/human_gold_annotations.csv"))

    split_lookup: dict[str, str] = {}
    if split_manifest is not None:
        for rid in split_manifest.test_resume_ids:
            split_lookup[rid] = "test"
        for rid in split_manifest.dev_resume_ids:
            split_lookup[rid] = "dev"

    tab_tax, tab_ann, tab_irr = st.tabs(
        [
            "Tab 1 — Taxonomy Editor (Psychologist Workspace)",
            "Tab 2 — Passage Annotation (Human Gold)",
            "Tab 3 — Export, Import & Inter-Rater Agreement",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Taxonomy Editor
    # ------------------------------------------------------------------
    with tab_tax:
        st.subheader("Italian ESCO Skill & Psychological Construct Editor")
        st.caption(f"Saves directly to `{taxonomy_path}`.")

        skill_choices = ["➕ Create New ESCO Skill", *[s.skill_id for s in skills]]
        selected_choice = st.selectbox(
            "Select ESCO Skill to Edit / Validate",
            options=skill_choices,
            index=1 if len(skill_choices) > 1 else 0,
            format_func=lambda cid: (
                cid
                if cid.startswith("➕")
                else next(
                    (
                        f"{'✅' if s.validated_by_researcher else '📝'} {s.skill_id} — {s.preferred_label_it}"
                        for s in skills
                        if s.skill_id == cid
                    ),
                    cid,
                )
            ),
            key="tax_skill_selector",
        )

        existing: SkillDefinition | None = next((s for s in skills if s.skill_id == selected_choice), None)

        with st.form(key="taxonomy_editor_form"):
            c1, c2 = st.columns(2)
            with c1:
                skill_id = st.text_input(
                    "Skill ID",
                    value=existing.skill_id if existing else "",
                    placeholder="es. esco_leadership_team",
                ).strip()
                preferred_label_it = st.text_input(
                    "Preferred Label (Italian)",
                    value=existing.preferred_label_it if existing else "",
                ).strip()
                preferred_label_en = st.text_input(
                    "Preferred Label (English)",
                    value=existing.preferred_label_en if existing else "",
                ).strip()
                esco_uri = st.text_input(
                    "ESCO URI",
                    value=existing.esco_uri if existing else "http://data.europa.eu/esco/skill/",
                ).strip()
            with c2:
                psychological_construct = st.text_input(
                    "Psychological Construct",
                    value=existing.psychological_construct if existing else "",
                ).strip()
                validated = st.checkbox(
                    "Validated by Researcher / Work Psychologist (`validated_by_researcher`)",
                    value=existing.validated_by_researcher if existing else False,
                )
                alt_labels_raw = st.text_input(
                    "Alternative Labels IT (comma-separated)",
                    value=", ".join(existing.alternative_labels_it) if existing else "",
                )
                synonyms_raw = st.text_input(
                    "Synonyms IT (comma-separated)",
                    value=", ".join(existing.synonyms_it) if existing else "",
                )

            esco_desc_it = st.text_area(
                "ESCO Description (Italian)",
                value=existing.esco_description_it if existing else "",
                height=80,
            ).strip()
            custom_psych_def = st.text_area(
                "Custom Psychological Definition (Italian)",
                value=existing.custom_psychological_definition_it if existing else "",
                height=90,
            ).strip()

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                pos_examples_raw = st.text_area(
                    "Positive Examples IT (one per line)",
                    value="\n".join(existing.positive_examples_it) if existing else "",
                    height=100,
                )
            with p_col2:
                neg_examples_raw = st.text_area(
                    "Negative / Counter Examples IT (one per line)",
                    value="\n".join(existing.negative_examples_it) if existing else "",
                    height=100,
                )

            indicators_json_default = json.dumps(
                [ind.model_dump() for ind in (existing.behavioral_indicators if existing else [])],
                indent=2,
                ensure_ascii=False,
            )
            indicators_raw = st.text_area(
                "Behavioral Indicators (JSON list: indicator_id, label, description, cue_phrases_it, evidence_type)",
                value=indicators_json_default,
                height=160,
            )

            researcher_notes = st.text_area(
                "Researcher Validation Notes",
                value=existing.researcher_notes if existing else "",
                height=70,
            ).strip()

            submitted_tax = st.form_submit_button("💾 Save Skill to ESCO Italian Taxonomy", type="primary")

        if submitted_tax:
            if not skill_id or not preferred_label_it:
                st.error("Both `Skill ID` and `Preferred Label (Italian)` are required.")
            else:
                try:
                    parsed_inds_raw = json.loads(indicators_raw) if indicators_raw.strip() else []
                    parsed_inds = [BehavioralIndicator.model_validate(item) for item in parsed_inds_raw]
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
                    updated_list = _upsert_skill_safe(skills, updated_skill)
                    _save_taxonomy_safe(updated_list, taxonomy_path)
                    st.cache_data.clear()
                    st.success(f"Saved `{skill_id}` to `{taxonomy_path}`.")
                except Exception as exc:
                    st.error(f"Could not validate/save skill definition: {exc}")

        if existing is not None:
            with st.expander("Preview Controlled Ablation Query Representations"):
                for mode in ("labels", "labels_synonyms", "full_indicators"):
                    st.markdown(f"**`{mode}`**: {existing.query_text(mode)}")  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Tab 2: Passage Annotation (strictly human_gold_annotations.csv)
    # ------------------------------------------------------------------
    with tab_ann:
        st.subheader("Independent Passage-Level Human Gold Annotation")
        st.caption(
            f"All annotations created here are saved strictly to `{gold_path}` with `label_source='human_gold'`. "
            "`silver_labels.csv` is NEVER modified."
        )

        if not passages or not skills:
            st.warning("Passages and ESCO taxonomy must be loaded (`make data`) before annotating passages.")
        else:
            a1, a2, a3, a4 = st.columns([1.3, 1.2, 1.3, 1.6])
            with a1:
                annotator_id = st.text_input(
                    "Independent Annotator ID",
                    value="psychologist_01",
                    help="Use distinct IDs per rater (e.g. psychologist_01, psychologist_02) for Cohen's κ / Krippendorff's α.",
                    key="ann_annotator_id",
                ).strip()
            with a2:
                split_view = st.selectbox(
                    "Dataset Split Filter",
                    options=["dev_only", "all", "test_heldout"],
                    format_func=lambda s: {
                        "dev_only": "Dev Split (Recommended)",
                        "all": "All Splits",
                        "test_heldout": "Held-Out Test Split ⚠️",
                    }[s],
                    key="ann_split_filter",
                )
            with a3:
                if split_view == "dev_only":
                    eligible_passages = [p for p in passages if split_lookup.get(p.resume_id, "dev") != "test"]
                elif split_view == "test_heldout":
                    eligible_passages = [p for p in passages if split_lookup.get(p.resume_id, "dev") == "test"]
                else:
                    eligible_passages = list(passages)

                avail_rids = sorted({p.resume_id for p in eligible_passages})
                selected_rid = st.selectbox(
                    "Filter Résumé ID",
                    options=avail_rids if avail_rids else ["<none>"],
                    key="ann_resume_filter",
                )
            with a4:
                skill_map = {s.skill_id: s for s in skills}
                selected_sid = st.selectbox(
                    "Target ESCO Skill",
                    options=[s.skill_id for s in skills],
                    format_func=lambda sid: f"{skill_map[sid].preferred_label_it} ({sid})",
                    key="ann_skill_filter",
                )

            # Leakage warning when viewing held-out test split
            is_viewing_test = split_view == "test_heldout" or split_lookup.get(selected_rid, "dev") == "test"
            if is_viewing_test:
                st.warning(
                    "⚠️ **HELD-OUT TEST SPLIT WARNING:** You are inspecting a résumé from the locked "
                    "held-out test partition (25 résumés). Annotate strictly blindly based only on textual "
                    "behavioral evidence; NEVER tune prompts, thresholds, or features on test résumés."
                )

            resume_passages = [p for p in eligible_passages if p.resume_id == selected_rid]
            if resume_passages:
                p_idx = st.selectbox(
                    "Select Résumé Passage",
                    options=list(range(len(resume_passages))),
                    format_func=lambda i: (
                        f"{resume_passages[i].passage_id} [{resume_passages[i].section}] — "
                        f"{resume_passages[i].text[:85].replace(chr(10), ' ')}…"
                    ),
                    key="ann_passage_select",
                )
                current_passage = resume_passages[p_idx]
                current_skill = skill_map[selected_sid]

                left_p, right_s = st.columns([1.4, 1.0])
                with left_p:
                    st.markdown(f"#### Italian Passage `{current_passage.passage_id}` (`{current_passage.section}`)")
                    st.info(current_passage.text)
                with right_s:
                    st.markdown(f"#### Target Skill: {current_skill.preferred_label_it}")
                    st.caption(f"Construct: **{current_skill.psychological_construct}**")
                    st.write(current_skill.custom_psychological_definition_it or current_skill.esco_description_it)
                    if current_skill.behavioral_indicators:
                        st.markdown("**Behavioral Indicators:**")
                        for ind in current_skill.behavioral_indicators:
                            st.markdown(f"- **{ind.label}**: {ind.description}")

                with st.form(key="passage_annotation_form"):
                    fc1, fc2, fc3 = st.columns(3)
                    with fc1:
                        label_val = st.radio(
                            "Binary Evidence Label (`label`)",
                            options=[0, 1],
                            format_func=lambda v: "0 — No Behavioral Evidence" if v == 0 else "1 — Evidence Present",
                            horizontal=True,
                        )
                    with fc2:
                        explicitness = st.selectbox(
                            "Evidence Explicitness",
                            options=["none", "implicit", "explicit"],
                            index=0 if label_val == 0 else 2,
                        )
                    with fc3:
                        relevance = st.selectbox(
                            "Relevance Grade (for nDCG)",
                            options=[0, 1, 2],
                            format_func=lambda g: {
                                0: "0 — Irrelevant",
                                1: "1 — Partial / Weak",
                                2: "2 — Strong Behavioral Evidence",
                            }[g],
                        )
                    rationale = st.text_area(
                        "Annotator Rationale (cite exact behavioral phrases from the passage)",
                        height=80,
                    ).strip()
                    save_ann = st.form_submit_button("✅ Save Human Gold Annotation", type="primary")

                if save_ann:
                    if not annotator_id:
                        st.error("Please provide a non-empty Independent Annotator ID.")
                    else:
                        seed = f"{current_passage.passage_id}|{current_skill.skill_id}|{annotator_id}"
                        ann_id = f"gold_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]}"
                        new_rec = AnnotationRecord(
                            annotation_id=ann_id,
                            passage_id=current_passage.passage_id,
                            resume_id=current_passage.resume_id,
                            skill_id=current_skill.skill_id,
                            label=label_val,  # type: ignore[arg-type]
                            evidence_explicitness=explicitness,  # type: ignore[arg-type]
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
                        st.success(
                            f"Saved human gold annotation `{ann_id}` by `{annotator_id}` to `{gold_path}`."
                        )

                existing_for_pair = [
                    r
                    for r in gold_annotations
                    if r.passage_id == current_passage.passage_id and r.skill_id == current_skill.skill_id
                ]
                if existing_for_pair:
                    st.markdown("##### Existing Human Gold Annotations for this Passage × Skill")
                    st.dataframe(
                        pd.DataFrame([r.model_dump() for r in existing_for_pair]),
                        hide_index=True,
                        width="stretch",
                    )

    # ------------------------------------------------------------------
    # Tab 3: Export, Import & Inter-Rater Agreement
    # ------------------------------------------------------------------
    with tab_irr:
        st.subheader("Export Templates, Import Annotator CSVs & Inter-Rater Agreement")

        ex1, ex2 = st.columns(2)
        with ex1:
            template_bytes = _build_template_csv_bytes(passages, skills)
            st.download_button(
                label="⬇️ Download Blank Annotation Template CSV",
                data=template_bytes,
                file_name="human_gold_annotation_template.csv",
                mime="text/csv",
                key="download_blank_template_btn",
            )
        with ex2:
            gold_csv_bytes = (
                pd.DataFrame([r.model_dump() for r in gold_annotations]).to_csv(index=False).encode("utf-8")
                if gold_annotations
                else b"annotation_id,passage_id,resume_id,skill_id,label,evidence_explicitness,relevance_grade,label_source,annotator_id,rationale,created_at\n"
            )
            st.download_button(
                label=f"⬇️ Download Human Gold CSV ({len(gold_annotations)} rows)",
                data=gold_csv_bytes,
                file_name="human_gold_annotations.csv",
                mime="text/csv",
                key="download_human_gold_btn",
            )

        st.markdown("#### Import External Annotator CSV(s)")
        uploaded_csvs = st.file_uploader(
            "Upload one or more completed annotator CSV files to inspect or merge into `human_gold_annotations.csv`",
            type=["csv"],
            accept_multiple_files=True,
            key="irr_csv_uploader",
        )

        imported_records: list[AnnotationRecord] = []
        if uploaded_csvs:
            for up in uploaded_csvs:
                try:
                    recs = _parse_uploaded_annotation_csv(up.getvalue())
                    imported_records.extend(recs)
                except Exception as exc:
                    st.error(f"Failed to parse `{up.name}`: {exc}")

            if imported_records:
                st.success(f"Parsed **{len(imported_records)}** valid human gold annotation row(s) from uploaded CSV(s).")
                if st.button("Merge Imported Rows into `human_gold_annotations.csv`", key="merge_imported_gold_btn"):
                    dedup: dict[tuple[str, str, str], AnnotationRecord] = {
                        (r.passage_id, r.skill_id, r.annotator_id): r for r in gold_annotations
                    }
                    for r in imported_records:
                        dedup[(r.passage_id, r.skill_id, r.annotator_id)] = r.model_copy(
                            update={"label_source": "human_gold"}
                        )
                    _save_annotations_safe(list(dedup.values()), gold_path)
                    st.cache_data.clear()
                    st.success(f"Merged into `{gold_path}` ({len(dedup)} total human gold rows).")

        # Live Inter-Rater Agreement
        st.markdown("#### Live Inter-Rater Reliability (Cohen's κ, Krippendorff's α & Percent Agreement)")
        pool_records = [*gold_annotations, *imported_records]
        if not pool_records:
            st.info(
                "No human gold annotations available yet. Annotate overlapping passage×skill pairs "
                "with at least 2 distinct `annotator_id`s (or upload annotator CSVs above) to compute agreement."
            )
        else:
            irr = _compute_agreement_safe(pool_records)
            r1, r2, r3, r4, r5 = st.columns(5)
            n_ann = irr.get("n_annotators", irr.get("annotator_count", len({r.annotator_id for r in pool_records})))
            n_shared = irr.get("n_doubly_annotated_items", irr.get("shared_item_count", 0))
            kappa_val = irr.get("cohens_kappa", irr.get("cohens_kappa_mean"))
            alpha_nom = irr.get("krippendorff_alpha_nominal", irr.get("krippendorffs_alpha"))
            alpha_ord = irr.get("krippendorff_alpha_ordinal")
            pct_val = irr.get("percent_agreement", irr.get("percent_agreement_mean"))

            r1.metric("Distinct Annotators", f"{n_ann} ({n_shared} shared)")
            r2.metric("Cohen's κ", f"{kappa_val:.4f}" if isinstance(kappa_val, (int, float)) else "Need 2 raters")
            r3.metric(
                "Krippendorff's α (nom.)",
                f"{alpha_nom:.4f}" if isinstance(alpha_nom, (int, float)) else "Need ≥2 raters",
            )
            r4.metric(
                "Krippendorff's α (ord.)",
                f"{alpha_ord:.4f}" if isinstance(alpha_ord, (int, float)) else "Need ≥2 raters",
            )
            r5.metric(
                "Percent Agreement",
                f"{pct_val:.1%}" if isinstance(pct_val, (int, float)) else "Need ≥2 raters",
            )

            fleiss_val = irr.get("fleiss_kappa")
            if isinstance(fleiss_val, (int, float)):
                st.caption(f"Multi-rater Fleiss' κ = **{fleiss_val:.4f}** across annotators: {', '.join(irr.get('annotators', []))}")
            if irr.get("reason"):
                st.info(str(irr["reason"]))

            pairwise = irr.get("pairwise") or irr.get("pairwise_kappa")
            if isinstance(pairwise, list) and pairwise:
                st.dataframe(pd.DataFrame(pairwise), hide_index=True, width="stretch")
            elif isinstance(pairwise, dict) and pairwise:
                st.dataframe(
                    pd.DataFrame([{"Pair": k, "Value": v} for k, v in pairwise.items()]),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption(
                    "Annotate the same `(passage_id, skill_id)` items using at least two different `annotator_id` values "
                    "to unlock pairwise Cohen's κ and multi-rater Krippendorff's α."
                )

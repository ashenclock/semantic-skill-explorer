"""Tests for ESCO Italian taxonomy management, query ablations, silver/gold separation, CSV IO, and IAA."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import httpx
import pytest

from semantic_skill_explorer.data.annotations import (
    TEMPLATE_COLUMNS,
    compute_inter_rater_agreement,
    export_annotation_template_csv,
    generate_silver_annotations,
    load_annotations_csv,
    save_annotations_csv,
    split_gold_and_silver,
)
from semantic_skill_explorer.data.preprocessing import normalize_italian_text
from semantic_skill_explorer.data.taxonomy import (
    fetch_esco_skill_it,
    get_skill_by_id,
    load_taxonomy,
    save_taxonomy,
    upsert_skill,
)
from semantic_skill_explorer.schemas import AnnotationRecord, PassageRecord


def _make_passage(pid: str, text: str, section: str = "ESPERIENZA") -> PassageRecord:
    return PassageRecord(
        passage_id=pid,
        resume_id="res_001",
        group_id="grp_000",
        section=section,
        passage_index=0,
        text=text,
        normalized_text=normalize_italian_text(text),
        char_start=0,
        char_end=len(text),
        word_count=len(text.split()),
        source="synthetic",
    )


def test_esco_taxonomy_load_validate_edit_save_and_query_modes(tmp_path: Path) -> None:
    skills = load_taxonomy()
    assert len(skills) == 3
    ids = [s.skill_id for s in skills]
    assert ids == ["leadership", "teamwork", "problem_solving"]

    lead = get_skill_by_id(skills, "leadership")
    assert lead.esco_uri == "http://data.europa.eu/esco/skill/75d8e5d9-bef3-418b-9011-01bff9f27207"
    assert lead.preferred_label_it == "dirigere gli altri"
    assert lead.preferred_label_en == "lead others"

    team = get_skill_by_id(skills, "teamwork")
    assert team.esco_uri == "http://data.europa.eu/esco/skill/60c78287-22eb-4103-9c8c-28deaa460da0"
    assert team.preferred_label_it == "lavorare in gruppo"

    ps = get_skill_by_id(skills, "problem_solving")
    assert ps.esco_uri == "http://data.europa.eu/esco/skill/adc6dc11-3376-467b-96c5-9b0a21edc869"
    assert ps.preferred_label_it == "risolvere problemi"
    assert len(ps.alternative_labels_it) == 6
    assert "dimostrare capacità di problem solving" in ps.alternative_labels_it

    for skill in skills:
        ev_types = {ind.evidence_type for ind in skill.behavioral_indicators}
        assert "explicit" in ev_types
        assert "implicit" in ev_types
        assert len(skill.positive_examples_it) >= 4
        assert len(skill.negative_examples_it) >= 3

        q_labels = skill.query_text("labels")
        q_syns = skill.query_text("labels_synonyms")
        q_full = skill.query_text("full_indicators")
        assert skill.preferred_label_it in q_labels
        assert len(q_syns) > len(q_labels)
        assert len(q_full) > len(q_syns)
        assert skill.custom_psychological_definition_it in q_full

    with pytest.raises(KeyError):
        get_skill_by_id(skills, "nonexistent_skill")

    # Upsert edit & persistence roundtrip
    edited = lead.model_copy(
        update={
            "validated_by_researcher": True,
            "researcher_notes": "Validated by Dr. Rossi",
        }
    )
    updated_list = upsert_skill(skills, edited)
    assert len(updated_list) == 3
    assert get_skill_by_id(updated_list, "leadership").validated_by_researcher is True

    out_path = tmp_path / "custom_taxonomy.json"
    save_taxonomy(updated_list, out_path)
    reloaded = load_taxonomy(out_path)
    assert len(reloaded) == 3
    assert get_skill_by_id(reloaded, "leadership").researcher_notes == "Validated by Dr. Rossi"


def test_fetch_esco_skill_it_parses_api_response(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "uri": "http://data.europa.eu/esco/skill/adc6dc11-3376-467b-96c5-9b0a21edc869",
                "preferredLabel": {"it": "risolvere problemi", "en": "solve problems"},
                "alternativeLabel": {"it": ["gestire i problemi", "risolvere i problemi"]},
                "description": {"it": {"literal": "Trovare soluzioni pratiche.\n"}},
            }

    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: _FakeResponse())
    parsed = fetch_esco_skill_it("http://data.europa.eu/esco/skill/adc6dc11-3376-467b-96c5-9b0a21edc869")
    assert parsed["preferred_label_it"] == "risolvere problemi"
    assert parsed["preferred_label_en"] == "solve problems"
    assert parsed["esco_description_it"] == "Trovare soluzioni pratiche."
    assert parsed["alternative_labels_it"] == ["gestire i problemi", "risolvere i problemi"]


def test_silver_annotations_distinguish_explicit_implicit_negatives_and_never_tag_gold() -> None:
    skills = load_taxonomy()
    passages = [
        _make_passage(
            "p_exp_lead",
            "Comprovata leadership di team in ambito retail ad alta complessità.",
        ),
        _make_passage(
            "p_imp_lead",
            "Gestione di team di progetto e mentoring continuo di avvocati junior.",
        ),
        _make_passage(
            "p_neg_lead",
            "Ho lavorato presso un'azienda leader nel settore chimico seguendo le indicazioni del team leader.",
        ),
        _make_passage(
            "p_imp_team",
            "Collaborazione con un team interfunzionale per progettare un sistema efficiente.",
        ),
        _make_passage(
            "p_neg_team",
            "Utilizzo quotidiano di Microsoft Teams per webinar aziendali in gestione autonoma e indipendente.",
        ),
        _make_passage(
            "p_imp_ps",
            "Conduzione di debugging sistematico e identificazione di errori nei dati fiscali riducendo gli sprechi del 20%.",
        ),
    ]

    silver = generate_silver_annotations(passages, skills)
    assert len(silver) == len(passages) * len(skills)
    assert all(r.label_source == "silver_weak" for r in silver)

    by_key = {(r.passage_id, r.skill_id): r for r in silver}
    assert by_key[("p_exp_lead", "leadership")].label == 1
    assert by_key[("p_exp_lead", "leadership")].evidence_explicitness == "explicit"

    assert by_key[("p_imp_lead", "leadership")].label == 1
    assert by_key[("p_imp_lead", "leadership")].evidence_explicitness == "implicit"

    assert by_key[("p_neg_lead", "leadership")].label == 0
    assert by_key[("p_neg_lead", "leadership")].evidence_explicitness == "none"

    assert by_key[("p_imp_team", "teamwork")].label == 1
    assert by_key[("p_imp_team", "teamwork")].evidence_explicitness == "implicit"

    assert by_key[("p_neg_team", "teamwork")].label == 0

    assert by_key[("p_imp_ps", "problem_solving")].label == 1
    assert by_key[("p_imp_ps", "problem_solving")].evidence_explicitness == "implicit"
    assert by_key[("p_imp_ps", "problem_solving")].relevance_grade == 2

    # Strict gold vs silver separation
    gold_rec = AnnotationRecord(
        annotation_id="g1",
        passage_id="p_imp_lead",
        resume_id="res_001",
        skill_id="leadership",
        label=1,
        evidence_explicitness="implicit",
        relevance_grade=2,
        label_source="human_gold",
        annotator_id="psychologist_1",
        rationale="Clear mentoring and project team management.",
    )
    gold_part, silver_part = split_gold_and_silver([*silver, gold_rec])
    assert len(gold_part) == 1
    assert len(silver_part) == len(silver)
    assert all(r.label_source == "human_gold" for r in gold_part)
    assert all(r.label_source == "silver_weak" for r in silver_part)


def test_annotation_csv_template_and_roundtrip_io(tmp_path: Path) -> None:
    skills = load_taxonomy()
    passages = [
        _make_passage("p1", "Coordinamento del personale di sala."),
        _make_passage("p2", "Collaborazione con il reparto IT per il debugging."),
    ]
    template_path = tmp_path / "template.csv"
    export_annotation_template_csv(passages, skills, template_path)

    with template_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        assert list(rows[0].keys()) == TEMPLATE_COLUMNS
    assert len(rows) == 6

    # Unfilled template loads as empty list cleanly
    assert load_annotations_csv(template_path) == []

    # Simulate psychologist filling 2 rows of the template
    rows[0]["label"] = "1"
    rows[0]["evidence_explicitness"] = "implicit"
    rows[0]["relevance_grade"] = "2"
    rows[0]["annotator_id"] = "dr_bianchi"
    rows[0]["rationale"] = "Staff coordination"

    rows[1]["label"] = "0"
    rows[1]["evidence_explicitness"] = "none"
    rows[1]["relevance_grade"] = "0"
    rows[1]["annotator_id"] = "dr_bianchi"

    filled_path = tmp_path / "filled_template.csv"
    with filled_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TEMPLATE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    loaded = load_annotations_csv(filled_path)
    assert len(loaded) == 2
    assert loaded[0].label == 1
    assert loaded[0].label_source == "human_gold"
    assert loaded[1].label == 0

    # Standard AnnotationRecord CSV roundtrip (including empty header-only file)
    std_path = tmp_path / "gold.csv"
    save_annotations_csv(loaded, std_path)
    reloaded = load_annotations_csv(std_path)
    assert [(r.annotation_id, r.label, r.relevance_grade) for r in reloaded] == [
        (r.annotation_id, r.label, r.relevance_grade) for r in loaded
    ]

    empty_path = tmp_path / "empty_gold.csv"
    save_annotations_csv([], empty_path)
    assert load_annotations_csv(empty_path) == []


def test_inter_rater_agreement_cohen_fleiss_and_krippendorff() -> None:
    def _rec(pid: str, ann: str, label: int, grade: int, skill: str = "leadership") -> AnnotationRecord:
        return AnnotationRecord(
            annotation_id=f"{ann}_{pid}_{skill}",
            passage_id=pid,
            resume_id="res_001",
            skill_id=skill,
            label=label,  # type: ignore[arg-type]
            evidence_explicitness="implicit" if label == 1 else "none",
            relevance_grade=grade,  # type: ignore[arg-type]
            label_source="human_gold",
            annotator_id=ann,
        )

    # Single annotator -> cleanly returns None with reason
    single = [_rec("p1", "a1", 1, 2), _rec("p2", "a1", 0, 0)]
    res_single = compute_inter_rater_agreement(single)
    assert res_single["cohens_kappa"] is None
    assert res_single["krippendorff_alpha_nominal"] is None
    assert res_single["n_doubly_annotated_items"] == 0
    assert res_single["reason"] is not None

    # Known 2-annotator contingency table over 10 items:
    # a1: [1, 1, 1, 1, 0, 0, 0, 0, 1, 0] (5 pos, 5 neg)
    # a2: [1, 1, 1, 1, 0, 0, 0, 0, 0, 1] (5 pos, 5 neg)
    # p_o = 8/10 = 0.8, p_e = 0.5*0.5 + 0.5*0.5 = 0.5 -> Cohen's kappa = (0.8 - 0.5)/(1 - 0.5) = 0.6
    y1 = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    y2 = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
    two_rater_recs: list[AnnotationRecord] = []
    for i, (v1, v2) in enumerate(zip(y1, y2)):
        two_rater_recs.append(_rec(f"p{i}", "a1", v1, 2 if v1 else 0))
        two_rater_recs.append(_rec(f"p{i}", "a2", v2, 2 if v2 else 0))

    res2 = compute_inter_rater_agreement(two_rater_recs, skill_id="leadership")
    assert res2["n_doubly_annotated_items"] == 10
    assert res2["percent_agreement"] == pytest.approx(0.8, abs=1e-6)
    assert res2["cohens_kappa"] == pytest.approx(0.6, abs=1e-6)
    assert res2["fleiss_kappa"] == pytest.approx(0.6, abs=1e-6)
    # Nominal Krippendorff's alpha for N=20, 10 pos / 10 neg, 2 disagreements:
    # D_o = 4/20 = 0.2, D_e = (2*10*10)/(20*19) = 200/380 = 0.5263158 -> alpha = 1 - 0.38 = 0.62
    assert res2["krippendorff_alpha_nominal"] == pytest.approx(0.62, abs=1e-5)

    # 3 annotators with ordinal adjacent disagreements (grades 1 vs 2) vs extreme (0 vs 2):
    # All agree on binary label (1,1,1) for p1..p3 and (0,0,0) for p4..p6,
    # while on ordinal grade raters differ only slightly between 1 and 2 on p1.
    three_recs = [
        _rec("p1", "a1", 1, 2), _rec("p1", "a2", 1, 2), _rec("p1", "a3", 1, 1),
        _rec("p2", "a1", 1, 2), _rec("p2", "a2", 1, 2), _rec("p2", "a3", 1, 2),
        _rec("p3", "a1", 1, 1), _rec("p3", "a2", 1, 1), _rec("p3", "a3", 1, 1),
        _rec("p4", "a1", 0, 0), _rec("p4", "a2", 0, 0), _rec("p4", "a3", 0, 0),
        _rec("p5", "a1", 0, 0), _rec("p5", "a2", 0, 0), _rec("p5", "a3", 0, 0),
    ]
    res3 = compute_inter_rater_agreement(three_recs)
    assert res3["n_annotators"] == 3
    assert res3["cohens_kappa"] is None  # strictly defined for 2 raters
    assert res3["percent_agreement"] == pytest.approx(1.0, abs=1e-6)
    assert res3["fleiss_kappa"] == pytest.approx(1.0, abs=1e-6)
    assert res3["krippendorff_alpha_nominal"] == pytest.approx(1.0, abs=1e-6)
    assert 0.85 < res3["krippendorff_alpha_ordinal"] < 1.0

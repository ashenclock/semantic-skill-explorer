"""Tests for JobResQA Italian schema validation, deduplication, preprocessing, and zero-leakage splits."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from semantic_skill_explorer.config import resolve_path
from semantic_skill_explorer.data.loader import (
    REQUIRED_COLUMNS,
    compute_dataset_statistics,
    deduplicate_resumes,
    load_raw_qa_examples,
)
from semantic_skill_explorer.data.preprocessing import (
    ITALIAN_STOPWORDS,
    PLACEHOLDER_PATTERN,
    normalize_italian_text,
    segment_resume,
    tokenize_italian,
)
from semantic_skill_explorer.data.splits import (
    create_leakage_free_splits,
    load_split_manifest,
    save_split_manifest,
    verify_zero_leakage,
)
from semantic_skill_explorer.schemas import PassageRecord, QAExample, ResumeRecord


def _write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path


def _valid_row(idx: int = 1, **overrides: str) -> dict[str, str]:
    base = {
        "example_id": f"ex_{idx}",
        "resume_id": f"res_{idx}",
        "resume": f"[NOME]\nESPERIENZA PROFESSIONALE\nCoordinato un team di {idx + 2} persone presso [AZIENDA].",
        "jd_id": f"jd_{idx}",
        "jd": f"Cerchiamo un/a responsabile per [AZIENDA] a [CITTÀ] ({idx}).",
        "question": "Il candidato ha esperienza di coordinamento?",
        "short_answer": "Sì",
        "explanation": "Il CV indica coordinamento di un team.",
        "notes": "",
        "complexity_level": "Basic",
        "language": "it",
    }
    base.update(overrides)
    return base


def test_should_reject_tsv_with_missing_required_columns(tmp_path: Path) -> None:
    cols = [c for c in REQUIRED_COLUMNS if c != "complexity_level"]
    row = {k: v for k, v in _valid_row().items() if k != "complexity_level"}
    tsv = _write_tsv(tmp_path / "bad_cols.tsv", cols, [row])
    with pytest.raises(ValueError, match="Missing required TSV columns"):
        load_raw_qa_examples(tsv)


@pytest.mark.parametrize(
    ("overrides", "err_match"),
    [
        ({"language": "en"}, "expected language=='it'"),
        ({"complexity_level": "Extreme"}, "invalid complexity_level"),
        ({"resume_id": "   "}, "empty required ID field"),
        ({"question": ""}, "empty 'question'"),
    ],
)
def test_should_reject_invalid_tsv_rows(
    tmp_path: Path,
    overrides: dict[str, str],
    err_match: str,
) -> None:
    tsv = _write_tsv(tmp_path / "bad_row.tsv", REQUIRED_COLUMNS, [_valid_row(1, **overrides)])
    with pytest.raises(ValueError, match=err_match):
        load_raw_qa_examples(tsv)


def test_should_reject_duplicate_example_ids(tmp_path: Path) -> None:
    tsv = _write_tsv(
        tmp_path / "dup_id.tsv",
        REQUIRED_COLUMNS,
        [_valid_row(1), _valid_row(2, example_id="ex_1")],
    )
    with pytest.raises(ValueError, match="duplicate example_id"):
        load_raw_qa_examples(tsv)


def test_should_group_shared_jds_and_identical_resume_hashes_into_same_component() -> None:
    identical_text = (
        "[NOME]\nESPERIENZA PROFESSIONALE\n"
        "Collaborazione con un team interfunzionale per ottimizzare i processi operativi."
    )
    examples = [
        # r1 and r2 share jd_shared
        QAExample(
            example_id="e1",
            resume_id="r1",
            jd_id="jd_shared",
            resume="Resume 1 testo unico con esperienza in gestione di team.",
            jd="JD shared",
            question="Q1",
            short_answer="Sì",
            explanation="Exp1",
            complexity_level="Complex",
            language="it",
        ),
        QAExample(
            example_id="e2",
            resume_id="r2",
            jd_id="jd_shared",
            resume="Resume 2 testo unico con lavoro di squadra.",
            jd="JD shared",
            question="Q2",
            short_answer="Sì",
            explanation="Exp2",
            complexity_level="Intermediate",
            language="it",
        ),
        # r3 and r4 have distinct IDs and distinct JDs, but identical résumé text!
        QAExample(
            example_id="e3",
            resume_id="r3",
            jd_id="jd_3",
            resume=identical_text,
            jd="JD 3",
            question="Q3",
            short_answer="Sì",
            explanation="Exp3",
            complexity_level="Basic",
            language="it",
        ),
        QAExample(
            example_id="e4",
            resume_id="r4",
            jd_id="jd_4",
            resume=identical_text,
            jd="JD 4",
            question="Q4",
            short_answer="Sì",
            explanation="Exp4",
            complexity_level="Basic",
            language="it",
        ),
    ]
    resumes = deduplicate_resumes(examples)
    by_id = {r.resume_id: r for r in resumes}
    assert by_id["r1"].group_id == by_id["r2"].group_id
    assert by_id["r3"].group_id == by_id["r4"].group_id
    assert by_id["r1"].group_id != by_id["r3"].group_id

    stats = compute_dataset_statistics(examples, resumes)
    assert stats["unique_resume_ids"] == 4
    assert stats["unique_resume_text_hashes"] == 3
    assert len(stats["duplicate_resume_hash_groups"]) == 1


def test_should_normalize_and_tokenize_italian_preserving_placeholders() -> None:
    raw = "L’esperienza presso [AZIENDA] a [CITTÀ]: gestione dell'efficienza e [NOME]!"
    kept = normalize_italian_text(raw, lowercase=True, strip_placeholders=False)
    assert "[AZIENDA]" in kept
    assert "[CITTÀ]" in kept
    assert "[NOME]" in kept
    assert "l'esperienza" in kept
    assert PLACEHOLDER_PATTERN.findall(kept) == ["[AZIENDA]", "[CITTÀ]", "[NOME]"]

    stripped = normalize_italian_text(raw, lowercase=True, strip_placeholders=True)
    assert "[AZIENDA]" not in stripped
    assert "[CITTÀ]" not in stripped

    tokens = tokenize_italian(raw, remove_stopwords=True, min_len=2)
    assert "esperienza" in tokens
    assert "gestione" in tokens
    assert "efficienza" in tokens
    assert "azienda" not in tokens
    assert "città" not in tokens
    assert all(tok not in ITALIAN_STOPWORDS for tok in tokens)


def test_should_segment_italian_resume_preserving_exact_offsets_and_word_bounds() -> None:
    long_sentence = " ".join(f"parola{i}" for i in range(150))
    resume_text = (
        "[NOME]\n[EMAIL] | [CITTÀ]\n\n"
        "SINTESI O OBIETTIVO\n"
        "Professionista con esperienza nella guida di team interfunzionali e miglioramento dei processi.\n\n"
        "ESPERIENZA PROFESSIONALE\n"
        "[AZIENDA] | Responsabile di Reparto | 2020 - Presente\n"
        "- Coordinamento del personale e gestione dei turni settimanali in negozio.\n"
        "- Risoluzione dei problemi operativi e riduzione degli sprechi del 15%.\n"
        f"- {long_sentence}.\n\n"
        "COMPETENZE\n"
        "- Leadership\n"
        "- Lavoro di squadra\n"
        "- Analisi dati\n\n"
        "ISTRUZIONE\n"
        "Laurea Triennale in Ingegneria Gestionale presso [SCUOLA], [CITTÀ].\n"
    )
    passages = segment_resume("res_demo", resume_text, group_id="grp_000", min_words=8, max_words=60)
    assert len(passages) >= 5
    sections_found = {p.section for p in passages}
    assert {"SINTESI", "ESPERIENZA", "COMPETENZE", "ISTRUZIONE"}.issubset(sections_found)

    for p in passages:
        assert resume_text[p.char_start : p.char_end] == p.text
        assert p.word_count <= 60
        assert p.resume_id == "res_demo"
        assert p.group_id == "grp_000"


def test_real_italian_jobresqa_ingestion_stats_and_zero_leakage_splits(tmp_path: Path) -> None:
    raw_path = resolve_path("data/raw/jobresqa.it.tsv")
    if not raw_path.exists():
        pytest.skip("data/raw/jobresqa.it.tsv not present")

    examples = load_raw_qa_examples(raw_path)
    assert len(examples) == 581

    resumes = deduplicate_resumes(examples)
    assert len(resumes) == 105

    passages: list[PassageRecord] = []
    for res in resumes:
        res_passages = segment_resume(res.resume_id, res.text, group_id=res.group_id)
        assert len(res_passages) >= 1
        for p in res_passages:
            assert res.text[p.char_start : p.char_end] == p.text
        passages.extend(res_passages)

    stats = compute_dataset_statistics(examples, resumes, passages=passages)
    assert stats["total_qa_examples"] == 581
    assert stats["unique_resume_ids"] == 105
    assert stats["unique_resume_text_hashes"] == 105
    assert stats["unique_jd_ids"] == 101
    assert stats["unique_jd_text_hashes"] == 103
    assert set(stats["jd_id_hash_anomalies"].keys()) == {"14301", "9073"}
    assert stats["connected_components_count"] == 101
    assert stats["multi_resume_groups_count"] == 4

    manifest = create_leakage_free_splits(resumes, test_resume_count=25, n_folds=5, seed=42)
    assert len(manifest.test_resume_ids) == 25
    assert len(manifest.dev_resume_ids) == 80
    assert len(set(manifest.dev_folds.values())) == 5

    # Reproducibility check
    manifest_repeat = create_leakage_free_splits(resumes, test_resume_count=25, n_folds=5, seed=42)
    assert manifest_repeat.test_resume_ids == manifest.test_resume_ids
    assert manifest_repeat.dev_folds == manifest.dev_folds

    report = verify_zero_leakage(manifest, examples, passages=passages)
    assert report["passed"] is True
    assert all(v == 0 for v in report["overlaps"].values())

    # Roundtrip save/load manifest
    out_path = tmp_path / "splits.json"
    save_split_manifest(manifest, out_path)
    loaded = load_split_manifest(out_path)
    assert loaded == manifest


def test_verify_zero_leakage_should_raise_on_injected_leakage() -> None:
    # Build 12 synthetic resumes, 1 shared JD pair
    examples: list[QAExample] = []
    for i in range(12):
        jid = "jd_shared" if i in (0, 1) else f"jd_{i}"
        examples.append(
            QAExample(
                example_id=f"e_{i}",
                resume_id=f"r_{i:02d}",
                jd_id=jid,
                resume=f"Resume unico numero {i} con descrizione esperienza professionale.",
                jd=f"Job description {jid}",
                question="Domanda?",
                short_answer="Sì",
                explanation="Spiegazione.",
                complexity_level=["Basic", "Intermediate", "Complex"][i % 3],  # type: ignore[arg-type]
                language="it",
            )
        )
    resumes: list[ResumeRecord] = deduplicate_resumes(examples)
    manifest = create_leakage_free_splits(resumes, test_resume_count=3, n_folds=3, seed=7)
    verify_zero_leakage(manifest, examples)

    # Inject dev/test resume overlap
    bad_resume_leak = manifest.model_copy(
        update={"test_resume_ids": [*manifest.test_resume_ids, manifest.dev_resume_ids[0]]}
    )
    with pytest.raises(AssertionError, match="Resume ID leakage"):
        verify_zero_leakage(bad_resume_leak, examples)

    # Inject cross-fold group leakage (put r_00 and r_01 in different folds if both in dev,
    # or force a shared group across folds directly).
    bad_folds = dict(manifest.dev_folds)
    first_dev = manifest.dev_resume_ids[0]
    second_dev = manifest.dev_resume_ids[1]
    bad_group_map = dict(manifest.resume_to_group)
    bad_group_map[second_dev] = bad_group_map[first_dev]
    bad_folds[first_dev] = 0
    bad_folds[second_dev] = 1
    bad_fold_leak = manifest.model_copy(
        update={"dev_folds": bad_folds, "resume_to_group": bad_group_map}
    )
    with pytest.raises(AssertionError, match="Group leakage between dev folds"):
        verify_zero_leakage(bad_fold_leak, examples)

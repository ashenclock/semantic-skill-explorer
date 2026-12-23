"""Unit tests for the Streamlit-free application service layer and security/secret hygiene."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from semantic_skill_explorer.app.state import (
    GRAPH_NODE_TYPES,
    EmbeddingSpaceProjector,
    build_skill_evidence_graph,
    extract_text_from_pdf_bytes,
    extract_text_from_upload,
    graph_edge_records,
    graph_summary,
    load_experiment_artifacts,
    load_processed_data,
    parse_uploaded_resume,
)
from semantic_skill_explorer.config import REPO_ROOT
from semantic_skill_explorer.schemas import (
    BehavioralIndicator,
    EvidenceScore,
    PassageRecord,
    SkillDefinition,
)


def _make_italian_pdf_bytes(pages: list[str]) -> bytes:
    """Create a genuine multi-page PDF document in memory using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 540, 780), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# ---------------------------------------------------------------------------
# PDF & TXT Upload / Parsing Tests
# ---------------------------------------------------------------------------


def test_extract_text_from_pdf_bytes_and_parse_uploaded_resume() -> None:
    page1 = (
        "ESPERIENZE\n\n"
        "Responsabile di team presso Azienda Innovativa a Milano. "
        "Ho coordinato otto sviluppatori Python, gestito i conflitti interni "
        "e migliorato la qualità delle consegne trimestrali."
    )
    page2 = (
        "FORMAZIONE\n\n"
        "Laurea magistrale in Psicologia del Lavoro presso l'Università degli Studi di Padova. "
        "Competenze avanzate in analisi statistica, problem solving e comunicazione."
    )
    pdf_bytes = _make_italian_pdf_bytes([page1, page2])

    extracted = extract_text_from_pdf_bytes(pdf_bytes)
    assert "Responsabile di team" in extracted
    assert "Università degli Studi di Padova" in extracted

    passages = parse_uploaded_resume("cv_mario_rossi.pdf", pdf_bytes)
    assert len(passages) >= 1
    assert all(isinstance(p, PassageRecord) for p in passages)
    assert all(p.source == "uploaded" for p in passages)
    assert any("coordinato otto sviluppatori" in p.text for p in passages)


def test_pdf_bytes_rejects_empty_and_corrupt_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract_text_from_pdf_bytes(b"")

    with pytest.raises(ValueError, match="corrupt|invalid|parse"):
        extract_text_from_pdf_bytes(b"not-a-valid-pdf-stream-12345")

    # Blank single-page PDF with zero extractable text
    doc = pymupdf.open()
    doc.new_page()
    blank_pdf = doc.tobytes()
    doc.close()
    with pytest.raises(ValueError, match="No extractable text"):
        extract_text_from_pdf_bytes(blank_pdf)


def test_txt_upload_and_unsupported_extension_rejection() -> None:
    content = (
        "ESPERIENZE\n\n"
        "Analista dati con esperienza in dashboard KPI, SQL e collaborazione interfunzionale.\n\n"
        "COMPETENZE\n\n"
        "Python, comunicazione efficace, gestione delle priorità."
    ).encode("utf-8")

    extracted = extract_text_from_upload("curriculum_anna.txt", content)
    assert "Analista dati" in extracted

    passages = parse_uploaded_resume("curriculum_anna.txt", content, resume_id="cv_anna_custom")
    assert len(passages) >= 1
    assert all(p.source == "uploaded" for p in passages)
    assert all(p.resume_id == "cv_anna_custom" for p in passages)

    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_upload("cv_invalid.docx", b"binary content")

    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_upload("malware.exe", b"MZ...")

    with pytest.raises(ValueError, match="empty"):
        extract_text_from_upload("empty.txt", b"")


# ---------------------------------------------------------------------------
# EmbeddingSpaceProjector (2D/3D PCA & UMAP + Original-Space Neighbors)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_components", [2, 3])
def test_projector_pca_fit_and_out_of_sample_transform(n_components: int) -> None:
    rng = np.random.default_rng(42)
    corpus = rng.normal(size=(24, 16))
    new_points = rng.normal(size=(3, 16))

    projector = EmbeddingSpaceProjector()
    fitted = projector.fit_transform(corpus, method="pca", n_components=n_components, random_state=42)
    assert projector.is_fitted
    assert projector.method == "pca"
    assert fitted.shape == (24, n_components)
    assert np.all(np.isfinite(fitted))

    projected_new = projector.transform(new_points)
    assert projected_new.shape == (3, n_components)
    assert np.all(np.isfinite(projected_new))

    # Re-transforming a corpus vector must land on the exact same coordinate in the fitted PCA space
    reprojected = projector.transform(corpus[:2])
    np.testing.assert_allclose(reprojected, fitted[:2], atol=1e-6)


@pytest.mark.parametrize("n_components", [2, 3])
def test_projector_umap_fit_transform_and_small_n_fallback(n_components: int) -> None:
    rng = np.random.default_rng(7)
    # Two clear clusters in 12D so UMAP fits cleanly
    cluster_a = rng.normal(loc=2.0, scale=0.25, size=(12, 12))
    cluster_b = rng.normal(loc=-2.0, scale=0.25, size=(12, 12))
    corpus = np.vstack([cluster_a, cluster_b])
    query_pts = rng.normal(loc=2.0, scale=0.2, size=(2, 12))

    projector = EmbeddingSpaceProjector()
    coords = projector.fit_transform(corpus, method="umap", n_components=n_components, random_state=42)
    assert projector.method == "umap"
    assert coords.shape == (24, n_components)
    assert np.all(np.isfinite(coords))

    projected_q = projector.transform(query_pts)
    assert projected_q.shape == (2, n_components)
    assert np.all(np.isfinite(projected_q))

    # Safe PCA fallback when too few points for UMAP
    tiny_corpus = rng.normal(size=(4, 8))
    tiny_proj = EmbeddingSpaceProjector()
    tiny_coords = tiny_proj.fit_transform(tiny_corpus, method="umap", n_components=n_components, random_state=42)
    assert tiny_proj.method == "pca"
    assert tiny_proj.fallback_reason is not None
    assert tiny_coords.shape == (4, n_components)
    assert tiny_proj.transform(rng.normal(size=(1, 8))).shape == (1, n_components)


def test_projector_dimension_mismatch_and_unfitted_errors() -> None:
    proj = EmbeddingSpaceProjector()
    with pytest.raises(RuntimeError, match="fitted"):
        proj.transform(np.ones((1, 4)))

    proj.fit(np.eye(5), method="pca", n_components=2)
    with pytest.raises(ValueError, match="dimension"):
        proj.transform(np.ones((2, 7)))


def test_find_original_space_neighbors_exact_cosine_math() -> None:
    # Construct high-dimensional corpus where cosine similarity is analytically known
    corpus = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],   # cos = 1.0 with query [2, 0, 0, 0, 0]
            [1.0, 1.0, 0.0, 0.0, 0.0],   # cos = 1/sqrt(2) ~= 0.70710678
            [0.0, 1.0, 0.0, 0.0, 0.0],   # cos = 0.0
            [-1.0, 0.0, 0.0, 0.0, 0.0],  # cos = -1.0
            [0.0, 0.0, 0.0, 0.0, 0.0],   # zero vector -> cos = 0.0 safely (no NaN)
        ],
        dtype=np.float64,
    )
    query = np.array([2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    neighbors = EmbeddingSpaceProjector.find_original_space_neighbors(query, corpus, top_k=5)
    assert [idx for idx, _ in neighbors[:2]] == [0, 1]
    assert neighbors[0][1] == pytest.approx(1.0, abs=1e-6)
    assert neighbors[1][1] == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-6)
    assert neighbors[-1][0] == 3
    assert neighbors[-1][1] == pytest.approx(-1.0, abs=1e-6)
    assert all(np.isfinite(score) for _, score in neighbors)


# ---------------------------------------------------------------------------
# Skill Evidence Knowledge Graph
# ---------------------------------------------------------------------------


def test_build_skill_evidence_graph_all_6_node_types_and_edge_provenance() -> None:
    passages = [
        PassageRecord(
            passage_id="cv01_p001",
            resume_id="cv01",
            group_id="g1",
            section="ESPERIENZE",
            passage_index=0,
            text="Ho guidato un team di 6 ingegneri gestendo le priorità e risolvendo conflitti operativi.",
            normalized_text="ho guidato un team di 6 ingegneri gestendo le priorita e risolvendo conflitti operativi",
            char_start=0,
            char_end=88,
            word_count=14,
            source="jobresqa",
        ),
        PassageRecord(
            passage_id="cv02_p001",
            resume_id="cv02",
            group_id="g2",
            section="COMPETENZE",
            passage_index=0,
            text="Sviluppo modelli predittivi e analisi statistica con Python e SQL.",
            normalized_text="sviluppo modelli predittivi e analisi statistica con python e sql",
            char_start=0,
            char_end=66,
            word_count=10,
            source="jobresqa",
        ),
    ]
    skills = [
        SkillDefinition(
            skill_id="esco_leadership",
            esco_uri="http://data.europa.eu/esco/skill/leadership",
            preferred_label_it="Guidare un gruppo di lavoro",
            preferred_label_en="Lead a team",
            esco_description_it="Coordinare e motivare un team per raggiungere obiettivi condivisi.",
            psychological_construct="Leadership Trasformazionale e Coordinamento",
            custom_psychological_definition_it="Capacità comportamentale di orientare, delegare e mediare conflitti.",
            behavioral_indicators=[
                BehavioralIndicator(
                    indicator_id="ind_lead_01",
                    label="Gestione e coordinamento team",
                    description="Guida diretta di collaboratori e risoluzione conflitti.",
                    cue_phrases_it=["guidato un team", "conflitti", "coordinato"],
                    evidence_type="explicit",
                )
            ],
        ),
        SkillDefinition(
            skill_id="esco_data_analysis",
            esco_uri="http://data.europa.eu/esco/skill/data-analysis",
            preferred_label_it="Analizzare dati",
            preferred_label_en="Analyse data",
            esco_description_it="Esaminare dati quantitativi con metodi statistici.",
            psychological_construct="Pensiero Analitico Quantitativo",
            custom_psychological_definition_it="Uso sistematico di dati e modelli per supportare decisioni.",
            behavioral_indicators=[
                BehavioralIndicator(
                    indicator_id="ind_data_01",
                    label="Modellazione statistica",
                    description="Costruzione di analisi quantitative e modelli.",
                    cue_phrases_it=["analisi statistica", "modelli predittivi"],
                    evidence_type="explicit",
                )
            ],
        ),
    ]
    predictions = [
        EvidenceScore(
            passage_id="cv01_p001",
            resume_id="cv01",
            skill_id="esco_leadership",
            score=0.84,
            rank=1,
            matched_terms=["guidato un team", "conflitti"],
            model_name="hybrid_rrf",
            track="research",
            text_snippet=passages[0].text,
        ),
        EvidenceScore(
            passage_id="cv02_p001",
            resume_id="cv02",
            skill_id="esco_data_analysis",
            score=0.77,
            rank=1,
            matched_terms=["analisi statistica"],
            model_name="hybrid_rrf",
            track="research",
            text_snippet=passages[1].text,
        ),
        EvidenceScore(
            passage_id="cv02_p001",
            resume_id="cv02",
            skill_id="esco_leadership",
            score=0.05,  # Below min_score=0.2 -> must be excluded
            rank=2,
            matched_terms=[],
            model_name="hybrid_rrf",
            track="research",
            text_snippet=passages[1].text,
        ),
    ]

    graph = build_skill_evidence_graph(
        passages=passages,
        skills=skills,
        predictions=predictions,
        min_score=0.2,
        max_resumes=10,
    )
    summary = graph_summary(graph)

    # Every one of the 6 node types must exist in the graph
    for ntype in GRAPH_NODE_TYPES:
        assert summary["node_counts_by_type"][ntype] >= 1, f"Missing node type: {ntype}"

    # Every single edge must carry verbatim supporting passage provenance
    passage_texts = {p.passage_id: p.text for p in passages}
    assert graph.number_of_edges() >= 10
    for _, _, edge_data in graph.edges(data=True):
        assert edge_data["supporting_passage_id"] in passage_texts
        assert edge_data["supporting_text"] == passage_texts[edge_data["supporting_passage_id"]]
        assert edge_data["score"] >= 0.2
        assert edge_data["model_name"] == "hybrid_rrf"
        assert edge_data["relation"] in {
            "contains_passage",
            "exhibits_evidence",
            "manifests_indicator",
            "operationalizes_construct",
            "maps_to_esco_skill",
        }

    # Verify max_resumes limit works cleanly
    graph_limited = build_skill_evidence_graph(
        passages=passages,
        skills=skills,
        predictions=predictions,
        min_score=0.2,
        max_resumes=1,
    )
    assert graph_summary(graph_limited)["node_counts_by_type"]["resume"] == 1
    assert len(graph_edge_records(graph_limited)) == graph_limited.number_of_edges()


# ---------------------------------------------------------------------------
# Graceful Loaders & Secret / Dependency Hygiene
# ---------------------------------------------------------------------------


def test_loaders_gracefully_handle_missing_artifacts_without_fabricating(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "default.yaml"
    cfg_file.write_text(
        "dataset:\n"
        "  processed_dir: data/processed\n"
        "  annotations_dir: data/annotations\n"
        "taxonomy:\n"
        "  path: configs/esco_taxonomy_it.json\n"
        "evaluation:\n"
        "  results_dir: results/experiments\n",
        encoding="utf-8",
    )

    data = load_processed_data(config_path=cfg_file, repo_root=tmp_path)
    assert data["resumes"] == []
    assert data["passages"] == []
    assert data["human_gold_annotations"] == []
    assert data["silver_annotations"] == []
    assert len(data["missing_notices"]) >= 1

    artifacts = load_experiment_artifacts(config_path=cfg_file, repo_root=tmp_path)
    assert artifacts["experiment_records"] == []
    assert artifacts["ats_reports"] == []
    assert artifacts["training_runs"] == []
    assert len(artifacts["missing_notices"]) >= 1


def test_secret_and_gitignore_hygiene() -> None:
    gitignore_path = REPO_ROOT / ".gitignore"
    assert gitignore_path.exists()
    gitignore_text = gitignore_path.read_text(encoding="utf-8")
    assert ".env" in gitignore_text

    # Unconditional real-provider token signatures
    hard_secret_patterns = [
        re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    ]
    # Generic credential assignment (excluding explicit mock/dummy/example test tokens)
    assignment_pat = re.compile(
        r"(?i)(api_key|api_secret|access_token)\s*[:=]\s*['\"]([A-Za-z0-9_\-]{12,})['\"]"
    )
    mock_markers = ("mock", "dummy", "placeholder", "example", "fake", "test_only")

    scan_roots = [REPO_ROOT / "src", REPO_ROOT / "configs"]
    offenders: list[str] = []
    for root in scan_roots:
        if not root.exists():
            continue
        for file_path in root.rglob("*"):
            if not file_path.is_file() or file_path.suffix in {".pyc", ".png", ".jpg", ".bin"}:
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            for pat in hard_secret_patterns:
                if pat.search(text):
                    offenders.append(f"{file_path}: matched {pat.pattern}")
            for match in assignment_pat.finditer(text):
                val = match.group(2).lower()
                if not any(marker in val for marker in mock_markers):
                    offenders.append(f"{file_path}: suspicious hardcoded credential '{match.group(1)}'")

    assert offenders == [], f"Potential hardcoded secret(s) detected: {offenders}"


def test_real_repo_processed_data_loader_integration() -> None:
    """Verify load_processed_data reads real JobResQA processed artifacts and ESCO taxonomy cleanly."""
    data = load_processed_data()
    if data["availability"]["split_manifest"]:
        manifest = data["split_manifest"]
        assert manifest is not None
        assert manifest.total_resumes == 105
        assert len(manifest.test_resume_ids) == 25
        assert len(manifest.dev_resume_ids) == 80
        assert manifest.zero_leakage_verified is True
    if data["availability"]["taxonomy"]:
        assert len(data["skills"]) >= 3

    artifacts = load_experiment_artifacts()
    if "ats_benchmark.json" in artifacts["discovered_files"]:
        assert len(artifacts["ats_reports"]) == 4
    if "training_smoke_summary.json" in artifacts["discovered_files"]:
        assert len(artifacts["training_runs"]) >= 1
    if "qa_benchmark.json" in artifacts["discovered_files"]:
        assert any(r.task == "task_c_qa" for r in artifacts["experiment_records"])

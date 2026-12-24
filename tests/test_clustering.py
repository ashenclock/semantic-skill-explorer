"""Unit and disk-cache integration tests for original-space clustering & medoid CV analysis."""

from __future__ import annotations

import numpy as np

from semantic_skill_explorer.app.clustering import (
    compare_pretrained_vs_sota_clustering,
    compute_cluster_analysis,
    compute_cluster_analysis_from_matrices,
    extract_ctfidf_keywords,
    find_medoid,
    project_uploaded_resume_into_clusters,
    spherical_kmeans_original_space,
)
from semantic_skill_explorer.app.state import load_processed_data
from semantic_skill_explorer.schemas import PassageRecord, SkillDefinition


def _make_synthetic_skills() -> list[SkillDefinition]:
    return [
        SkillDefinition(
            skill_id="leadership",
            esco_uri="http://data.europa.eu/esco/skill/1",
            preferred_label_it="dirigere gli altri",
            preferred_label_en="lead others",
            esco_description_it="Guidare e coordinare un team",
            psychological_construct="Leadership",
            custom_psychological_definition_it="Capacità di guidare gruppi verso obiettivi condivisi",
        ),
        SkillDefinition(
            skill_id="teamwork",
            esco_uri="http://data.europa.eu/esco/skill/2",
            preferred_label_it="lavorare in gruppo",
            preferred_label_en="work in teams",
            esco_description_it="Collaborare efficacemente con i colleghi",
            psychological_construct="Teamwork",
            custom_psychological_definition_it="Capacità di cooperare in modo costruttivo",
        ),
        SkillDefinition(
            skill_id="problem_solving",
            esco_uri="http://data.europa.eu/esco/skill/3",
            preferred_label_it="risolvere problemi",
            preferred_label_en="solve problems",
            esco_description_it="Analizzare e risolvere criticità operative",
            psychological_construct="Problem Solving",
            custom_psychological_definition_it="Capacità di analizzare cause e trovare soluzioni",
        ),
    ]


def test_spherical_kmeans_and_medoid_on_separated_clusters() -> None:
    rng = np.random.default_rng(7)
    centers = np.eye(6, 3).T  # 3 orthogonal centers in 6D
    vecs = []
    for c in centers:
        vecs.append(c + rng.normal(scale=0.05, size=(6, 6)))
    mat = np.vstack(vecs)

    labels, centroids = spherical_kmeans_original_space(mat, n_clusters=3, random_state=42)
    assert labels.shape == (18,)
    assert centroids.shape == (3, 6)
    # Each block of 6 must share the exact same cluster label
    assert len(set(labels[0:6].tolist())) == 1
    assert len(set(labels[6:12].tolist())) == 1
    assert len(set(labels[12:18].tolist())) == 1
    assert len(set(labels.tolist())) == 3

    c0 = int(labels[0])
    m_idx, m_sim, top3 = find_medoid(mat, centroids[c0], list(range(6)), top_n=3)
    assert 0 <= m_idx < 6
    assert m_sim > 0.95
    assert len(top3) == 3
    assert top3[0][0] == m_idx


def test_extract_ctfidf_keywords_distinguishes_topics() -> None:
    kws = extract_ctfidf_keywords(
        {
            0: ["python fastapi kubernetes docker cloud api", "sviluppo backend microservizi python"],
            1: ["bilancio contabilità budget audit fiscale", "controllo gestione finanza reportistica"],
            2: ["vendite clienti negoziazione commerciale crm", "sviluppo business trattative clienti"],
        },
        top_n=3,
    )
    assert any("python" in k for k in kws[0])
    assert any("bilancio" in k or "budget" in k or "audit" in k for k in kws[1])
    assert any("clienti" in k or "vendite" in k or "negoziazione" in k for k in kws[2])


def test_compute_cluster_analysis_synthetic_both_modes() -> None:
    skills = _make_synthetic_skills()
    passages: list[PassageRecord] = []
    p_vecs = []
    rng = np.random.default_rng(42)
    skill_mat = np.eye(3, 6)

    for r_i in range(9):
        dom = r_i // 3
        rid = f"cv_{r_i:02d}"
        for p_i in range(2):
            topic_words = [
                "coordinato team sviluppatori budget leadership",
                "collaborazione colleghi supporto gruppo reparto",
                "risolto anomalie analisi causa radice bug",
            ][dom]
            passages.append(
                PassageRecord(
                    passage_id=f"{rid}_p{p_i}",
                    resume_id=rid,
                    group_id=rid,
                    section="ESPERIENZE",
                    passage_index=p_i,
                    text=f"Ho {topic_words} nel progetto {r_i}.",
                    normalized_text=topic_words,
                    char_start=0,
                    char_end=40,
                    word_count=6,
                )
            )
            p_vecs.append(skill_mat[dom] + rng.normal(scale=0.05, size=6))
    p_mat = np.vstack(p_vecs)

    res_cv = compute_cluster_analysis_from_matrices(
        passages=passages,
        passage_matrix=p_mat,
        skills=skills,
        skill_matrix=skill_mat,
        mode="resumes",
        n_clusters=3,
        projection="pca",
        n_components=2,
    )
    assert res_cv["n_items"] == 9
    assert res_cv["n_clusters"] == 3
    assert res_cv["metrics"]["silhouette_cosine"] > 0.7
    assert res_cv["metrics"]["ari_vs_dominant_skill"] == 1.0
    assert sum(1 for pt in res_cv["points"] if pt["is_global_medoid"]) == 1
    assert sum(1 for pt in res_cv["points"] if pt["is_cluster_medoid"]) == 3

    res_ev = compute_cluster_analysis_from_matrices(
        passages=passages,
        passage_matrix=p_mat,
        skills=skills,
        skill_matrix=skill_mat,
        mode="evidence_passages",
        n_clusters=3,
        projection="pca",
        n_components=3,
        per_skill_k=6,
    )
    assert res_ev["n_clusters"] == 3
    assert res_ev["n_components"] == 3
    assert res_ev["metrics"]["ari_vs_dominant_skill"] == 1.0


def test_real_cached_models_clustering_and_upload_projection() -> None:
    data = load_processed_data()
    passages = data["passages"]
    skills = data["skills"]
    manifest = data["split_manifest"]
    if not passages or not skills:
        return

    res = compute_cluster_analysis(
        passages=passages,
        skills=skills,
        split_manifest=manifest,
        model_name="best_small_sota",
        mode="resumes",
        n_clusters=3,
        projection="pca",
        n_components=2,
    )
    assert res["matrix_source"] == "disk_npz_cache"
    assert res["skill_vector_source"] == "sqlite_cache"
    assert res["n_items"] == 105
    assert res["n_clusters"] == 3
    assert len(res["points"]) == 105
    assert res["global_medoid"]["resume_id"] in {p["resume_id"] for p in res["points"]}
    assert all(c["medoid"]["resume_id"] for c in res["clusters"])

    cmp_rows = compare_pretrained_vs_sota_clustering(
        passages=passages,
        skills=skills,
        split_manifest=manifest,
        mode="evidence_passages",
        n_clusters=3,
    )
    assert len(cmp_rows) == 2
    assert {r["model_name"] for r in cmp_rows} == {"italian_biencoder", "best_small_sota"}

    sample_cv = (
        "ESPERIENZE\n\n"
        "Coordinamento di un team di 5 sviluppatori Python, gestione backlog e risoluzione problemi in produzione."
    ).encode("utf-8")
    up = project_uploaded_resume_into_clusters(
        filename="synthetic_cv.txt",
        content=sample_cv,
        passages=passages,
        skills=skills,
        split_manifest=manifest,
    )
    assert 0 <= up["assigned_cluster"]["cluster_id"] < 3
    assert len(up["similar_cvs"]) == 5
    assert len(up["skill_evidence"]) == len(skills)

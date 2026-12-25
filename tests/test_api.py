"""Contract tests for the zero-inference FastAPI backend."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from semantic_skill_explorer.app.api import create_app
from semantic_skill_explorer.config import REPO_ROOT


def _make_isolated_client(tmp_path: Path) -> TestClient:
    gold_tmp = tmp_path / "human_gold_annotations.csv"
    tax_src = REPO_ROOT / "configs" / "esco_taxonomy_it.json"
    tax_tmp = tmp_path / "esco_taxonomy_it.json"
    shutil.copy2(tax_src, tax_tmp)
    app = create_app(gold_annotations_path=gold_tmp, taxonomy_path=tax_tmp)
    return TestClient(app)


def test_health_overview_presets_and_benchmarks(tmp_path: Path) -> None:
    client = _make_isolated_client(tmp_path)

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    h = r_h.json()
    assert h["status"] == "ok"
    assert h["resumes"] == 105
    assert h["passages"] == 3342
    assert "best_small_sota" in h["cached_models"]
    assert h["zero_local_neural_inference"] is True

    r_o = client.get("/api/overview")
    assert r_o.status_code == 200
    ov = r_o.json()
    assert len(ov["clusters_summary"]) == 3
    assert ov["global_medoid_cv"]["resume_id"]

    r_p = client.get("/api/presets")
    assert r_p.status_code == 200
    assert len(r_p.json()["queries"]) == 5

    r_b = client.get("/api/benchmarks")
    assert r_b.status_code == 200
    assert len(r_b.json()["sota_leaderboard"]) >= 18
    assert len(r_b.json()["real_ai_ats_guide"]) >= 5


def test_clusters_resumes_evidence_and_resume_detail(tmp_path: Path) -> None:
    client = _make_isolated_client(tmp_path)

    r_cv = client.get("/api/clusters?model=best_small_sota&mode=resumes&k=3&projection=pca&dims=2")
    assert r_cv.status_code == 200
    payload = r_cv.json()
    assert payload["n_items"] == 105
    assert payload["n_clusters"] == 3
    assert len(payload["pretrained_vs_sota_comparison"]) == 2
    medoid_rid = payload["global_medoid"]["resume_id"]

    r_ev = client.get("/api/clusters?model=italian_biencoder&mode=evidence_passages&k=3&projection=pca&dims=3")
    assert r_ev.status_code == 200
    assert r_ev.json()["n_components"] == 3

    r_det = client.get(f"/api/resumes/{medoid_rid}?model=best_small_sota")
    assert r_det.status_code == 200
    det = r_det.json()
    assert det["resume_id"] == medoid_rid
    assert len(det["passages"]) >= 1
    assert len(det["skill_summary"]) == 3

    assert client.get("/api/clusters?model=nonexistent_model").status_code == 400
    assert client.get("/api/resumes/does_not_exist").status_code == 404


def test_analyze_jd_product_endpoint(tmp_path: Path) -> None:
    client = _make_isolated_client(tmp_path)
    r = client.post(
        "/api/analyze-jd",
        json={
            "job_description": "Cerchiamo un coordinatore logistica con esperienza in gestione team, organizzazione turni, riduzione ritardi e collaborazione fornitori.",
            "top_k": 5,
        },
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["zero_local_neural_inference"] is True
    assert len(payload["results"]) == 5
    first = payload["results"][0]
    assert first["resume_id"]
    assert len(first["top_evidence"]) >= 1
    assert "text" in first["top_evidence"][0]
    assert client.post("/api/analyze-jd", json={"job_description": "short"}).status_code == 422


def test_upload_cv_search_compare_and_graph(tmp_path: Path) -> None:
    client = _make_isolated_client(tmp_path)

    cv_bytes = (
        "ESPERIENZE\n\n"
        "Team leader su progetti backend Python e cloud. Ho coordinato 6 sviluppatori e risolto blocchi di rilascio."
    ).encode("utf-8")
    r_up = client.post("/api/upload-cv", files={"file": ("test_cv.txt", cv_bytes, "text/plain")})
    assert r_up.status_code == 200
    up = r_up.json()
    assert 0 <= up["assigned_cluster"]["cluster_id"] < 3
    assert len(up["similar_cvs"]) == 5

    r_bad = client.post("/api/upload-cv", files={"file": ("bad.exe", b"MZ", "application/octet-stream")})
    assert r_bad.status_code == 400

    # Preset query hits SQLite best_small_sota cache
    r_s = client.post(
        "/api/search",
        json={"query": "Gestione conflitti e leadership di team interfunzionali", "method": "compare", "top_k": 5, "include_qa": True},
    )
    assert r_s.status_code == 200
    sr = r_s.json()
    assert sr["used_sota_cache"] is True
    assert len(sr["semantic_results"]) == 5
    assert len(sr["lexical_results"]) == 5
    assert sr["qa_answer"] is not None

    r_g = client.get("/api/graph?skill_ids=leadership,teamwork,problem_solving&min_score=0.20&max_resumes=8")
    assert r_g.status_code == 200
    g = r_g.json()
    assert len(g["nodes"]) > 0
    assert len(g["edges"]) > 0
    assert g["edges"][0]["supporting_text"]


def test_isolated_annotations_and_taxonomy_updates(tmp_path: Path) -> None:
    client = _make_isolated_client(tmp_path)

    r_q = client.get("/api/annotations/queue")
    assert r_q.status_code == 200
    q = r_q.json()
    assert q["total_queue"] == 61
    assert q["human_gold_count"] == 0
    first = q["items"][0]

    r_post = client.post(
        "/api/annotations",
        json={
            "passage_id": first["passage_id"],
            "resume_id": first["resume_id"],
            "skill_id": first["skill_id"],
            "label": 1,
            "evidence_explicitness": "implicit",
            "annotator_id": "pytest_human",
            "rationale": "Verifica isolata su tmp_path",
        },
    )
    assert r_post.status_code == 200
    assert r_post.json()["human_gold_count"] == 1

    r_exp = client.get("/api/annotations/export")
    assert r_exp.status_code == 200
    assert "pytest_human" in r_exp.text

    r_tax = client.get("/api/taxonomy")
    assert r_tax.status_code == 200
    assert len(r_tax.json()["skills"]) == 3

    r_upd = client.put(
        "/api/taxonomy/leadership",
        json={"custom_psychological_definition_it": "Definizione aggiornata di test."},
    )
    assert r_upd.status_code == 200
    saved = json.loads((tmp_path / "esco_taxonomy_it.json").read_text(encoding="utf-8"))
    items = saved if isinstance(saved, list) else saved["skills"]
    lead = next(s for s in items if s["skill_id"] == "leadership")
    assert lead["custom_psychological_definition_it"] == "Definizione aggiornata di test."

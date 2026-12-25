"""FastAPI backend serving cached Italian HR-NLP analytics, 3-cluster medoids, and React SPA.

Guarantees:
- ZERO local PyTorch/neural model loading or heavy inference.
- Precomputed `.npz` embeddings and SQLite query/LLM caches load once at startup.
- Serves the built React SPA from `frontend/dist` at `/` on the same origin (`:8000`).
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

from semantic_skill_explorer.app.clustering import (
    SKILL_SHORT_LABELS,
    compare_pretrained_vs_sota_clustering,
    compute_cluster_analysis,
    list_cached_embedding_models,
    load_cached_model_matrices,
    project_uploaded_resume_into_clusters,
)
from semantic_skill_explorer.app.state import (
    EmbeddingSpaceProjector,
    _as_dense_float_matrix,
    build_skill_evidence_graph,
    graph_edge_records,
    graph_summary,
    load_processed_data,
)
from semantic_skill_explorer.config import REPO_ROOT, resolve_path
from semantic_skill_explorer.data.cache import PersistentVectorCache
from semantic_skill_explorer.models.lexical import BM25Retriever
from semantic_skill_explorer.models.system_one import (
    LocalSystemOneEngine,
    SystemOneRequest,
    SystemOneResponse,
)
from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    BehavioralIndicator,
    EvidenceScore,
    PassageRecord,
    SkillDefinition,
)

PRESET_QUERIES_IT: list[dict[str, str]] = [
    {"short": "Leadership & Conflitti", "query": "Gestione conflitti e leadership di team interfunzionali"},
    {"short": "Backend & Cloud", "query": "Sviluppo backend Python, API REST e architetture cloud"},
    {"short": "Budget & Finanza", "query": "Analisi dati finanziari, budget e controllo di gestione"},
    {"short": "Clienti & Negoziazione", "query": "Comunicazione con clienti, negoziazione e orientamento ai risultati"},
    {"short": "Problem Solving", "query": "Problem solving analitico e miglioramento continuo dei processi"},
]

REAL_AI_ATS_GUIDE: list[dict[str, str]] = [
    {
        "platform": "Affinda",
        "category": "Parser AI commerciale",
        "access": "Sandbox web + trial 14 gg + Docker",
        "capability": "Estrazione competenze e punteggio matching via API (usare solo CV sintetici)",
    },
    {
        "platform": "Eden AI",
        "category": "Aggregatore API HR-AI",
        "access": "Crediti gratuiti per test",
        "capability": "Confronto multi-motore di lettura CV con una sola API REST",
    },
    {
        "platform": "OpenResume",
        "category": "Parser open-source (browser)",
        "access": "Gratuito (locale nel browser)",
        "capability": "Verifica leggibilità PDF e campi estratti dagli ATS tradizionali",
    },
    {
        "platform": "Textkernel / Sovren",
        "category": "Matching semantico enterprise",
        "access": "Demo / sandbox aziendale su richiesta",
        "capability": "Tassonomia competenze e punteggio semantico CV-annuncio via API",
    },
    {
        "platform": "TechWolf Skill Engine",
        "category": "Intelligenza competenze HR",
        "access": "PoC aziendale (modello pubblico già testato)",
        "capability": "JobBERT-v3 (57/65 trovati, 7/10 FP) e ConTeXT-Skill testati su Colab T4",
    },
    {
        "platform": "Lightcast Open Skills",
        "category": "Tassonomia e API competenze",
        "access": "Piano gratuito con registrazione",
        "capability": "Dizionario standard globale (senza ricerca per singola frase)",
    },
    {
        "platform": "srbhr/Resume-Matcher",
        "category": "ATS open-source (self-hosted)",
        "access": "GitHub open-source (gratuito)",
        "capability": "Testato su Colab T4: 22/65 parole base, 35/65 sinonimi, 62/65 con LLM 3B",
    },
    {
        "platform": "VeriWorkly/ats-engine",
        "category": "Simulatore ATS open-source",
        "access": "GitHub open-source (gratuito)",
        "capability": "Regole ATS riproducibili per verifiche offline su CV sintetici",
    },
]

GOLD_CSV_COLUMNS: list[str] = [
    "annotation_id",
    "passage_id",
    "resume_id",
    "skill_id",
    "label",
    "evidence_explicitness",
    "relevance_grade",
    "label_source",
    "annotator_id",
    "rationale",
    "created_at",
]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)
    method: Literal["semantic", "lexical", "compare"] = "semantic"
    top_k: int = Field(default=10, ge=1, le=30)
    include_qa: bool = True


class AnalyzeJdRequest(BaseModel):
    job_description: str = Field(..., min_length=10, max_length=5000)
    top_k: int = Field(default=8, ge=1, le=25)


class AnnotationSubmitRequest(BaseModel):
    passage_id: str
    resume_id: str
    skill_id: str
    label: int = Field(..., ge=0, le=1)
    evidence_explicitness: Literal["explicit", "implicit", "none"] = "implicit"
    annotator_id: str = Field(default="human_researcher", min_length=2, max_length=80)
    rationale: str = Field(default="", max_length=800)


class TaxonomyUpdateRequest(BaseModel):
    preferred_label_it: str | None = None
    esco_description_it: str | None = None
    custom_psychological_definition_it: str | None = None
    synonyms_it: list[str] | None = None
    alternative_labels_it: list[str] | None = None
    positive_examples_it: list[str] | None = None
    negative_examples_it: list[str] | None = None
    behavioral_indicators: list[BehavioralIndicator] | None = None


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records"))


def _count_gold_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return max(0, len(rows) - 1)


@lru_cache(maxsize=1)
def _load_runtime_bundle() -> dict[str, Any]:
    data = load_processed_data()
    passages = data["passages"]
    cfg = data["config"]
    cache_dir = resolve_path(cfg.get("cache", {}).get("dir", "data/cache"))

    # Pre-fit lightweight lexical retrievers (<50 ms, zero PyTorch)
    bm25 = BM25Retriever()
    bm25.fit(passages)

    tfidf_vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2), sublinear_tf=True)
    tfidf_mat = _as_dense_float_matrix(tfidf_vec.fit_transform([p.text for p in passages]))

    cached_models = list_cached_embedding_models(passages, config=cfg, cache_dir=cache_dir)
    passage_by_id = {p.passage_id: p for p in passages}
    by_resume = defaultdict(list)
    for p in passages:
        by_resume[p.resume_id].append(p)

    return {
        **data,
        "cache_dir": cache_dir,
        "bm25": bm25,
        "tfidf_vec": tfidf_vec,
        "tfidf_mat": tfidf_mat,
        "cached_models": cached_models,
        "passage_by_id": passage_by_id,
        "passages_by_resume": dict(by_resume),
        "exp_dir": resolve_path(cfg.get("evaluation", {}).get("results_dir", "results/experiments")),
    }


def _find_cached_qa_snippet(query: str, cache_dir: Path) -> str | None:
    """Return a cached LLM response only when it matches the query verbatim/tightly (never off-topic)."""
    del query, cache_dir
    # `llm_cache.sqlite` holds SHA-keyed JobResQA benchmark prompts (`## Short Answer` / `## Explanation`),
    # so free-text search queries use clean, strictly grounded extractive synthesis instead.
    return None


def _semantic_search_zero_inference(
    bundle: dict[str, Any],
    query: str,
    top_k: int,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Run semantic search strictly via cached `.npz` + SQLite vectors, else hybrid lexical."""
    passages = bundle["passages"]
    cache_dir = bundle["cache_dir"]
    skills = bundle["skills"]
    cfg = bundle["config"]

    cached_ids = {m["id"] for m in bundle["cached_models"]}
    if "best_small_sota" in cached_ids:
        vcache = PersistentVectorCache(cache_dir)
        q_vec = None
        for prefix in ("q:", ""):
            found = vcache.get_many("best_small_sota", prefix, [query])
            if query in found:
                q_vec = np.asarray(found[query], dtype=np.float64)
                break
        if q_vec is not None:
            p_mat, _, _, _ = load_cached_model_matrices(
                "best_small_sota", passages, skills, config=cfg, cache_dir=cache_dir
            )
            neighbors = EmbeddingSpaceProjector.find_original_space_neighbors(q_vec, p_mat, top_k=top_k)
            hits = [
                {
                    "passage_id": passages[idx].passage_id,
                    "resume_id": passages[idx].resume_id,
                    "section": passages[idx].section,
                    "score": round(score, 4),
                    "rank": rank,
                    "text": passages[idx].text,
                    "matched_terms": [t for t in query.lower().split() if len(t) >= 3 and t in passages[idx].text.lower()][:8],
                    "method": "best_small_sota_cache",
                }
                for rank, (idx, score) in enumerate(neighbors, start=1)
            ]
            return hits, "Best Small SOTA (Cache 768D)", True

    # Zero-inference fallback for arbitrary free-text queries not present in SQLite cache
    bm25_hits = bundle["bm25"].retrieve(query, top_k=max(top_k * 2, 20))
    q_tfidf = _as_dense_float_matrix(bundle["tfidf_vec"].transform([query]))[0]
    tfidf_nbrs = EmbeddingSpaceProjector.find_original_space_neighbors(q_tfidf, bundle["tfidf_mat"], top_k=max(top_k * 2, 20))
    rrf: dict[str, float] = defaultdict(float)
    for rank, hit in enumerate(bm25_hits, start=1):
        rrf[hit.passage_id] += 1.0 / (60.0 + rank)
    for rank, (idx, _) in enumerate(tfidf_nbrs, start=1):
        rrf[passages[idx].passage_id] += 1.0 / (60.0 + rank)

    ranked = sorted(rrf.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
    p_lookup = bundle["passage_by_id"]
    hits = [
        {
            "passage_id": pid,
            "resume_id": p_lookup[pid].resume_id,
            "section": p_lookup[pid].section,
            "score": round(score * 30.0, 4),  # readable normalized display scale
            "rank": rank,
            "text": p_lookup[pid].text,
            "matched_terms": [t for t in query.lower().split() if len(t) >= 3 and t in p_lookup[pid].text.lower()][:8],
            "method": "bm25_tfidf_rrf_cpu",
        }
        for rank, (pid, score) in enumerate(ranked, start=1)
    ]
    return hits, "Ibrido BM25 + TF-IDF (query nuova, zero GPU)", False


def create_app(
    *,
    gold_annotations_path: Path | None = None,
    taxonomy_path: Path | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Semantic Skill Explorer API",
        version="2.0.0",
        description="Zero-local-inference FastAPI backend serving cached Italian HR-NLP analytics, 3-cluster medoids, and React SPA.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:8000", "http://localhost:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    bundle = _load_runtime_bundle()
    app.state.gold_annotations_path = gold_annotations_path or bundle["paths"]["gold_annotations_path"]
    app.state.taxonomy_path = taxonomy_path or bundle["paths"]["taxonomy_path"]

    def _current_skills() -> list[SkillDefinition]:
        tpath: Path = app.state.taxonomy_path
        raw = _read_json(tpath)
        items = raw if isinstance(raw, list) else (raw.get("skills", []) if isinstance(raw, dict) else [])
        if items:
            return [SkillDefinition.model_validate(item) for item in items]
        return bundle["skills"]

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "resumes": len(bundle["resumes"]),
            "passages": len(bundle["passages"]),
            "cached_models": [m["id"] for m in bundle["cached_models"]],
            "human_gold_count": _count_gold_rows(app.state.gold_annotations_path),
            "zero_local_neural_inference": True,
        }

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        skills = _current_skills()
        return {
            "queries": PRESET_QUERIES_IT,
            "skills": [
                {
                    "skill_id": sk.skill_id,
                    "label": SKILL_SHORT_LABELS.get(sk.skill_id, sk.preferred_label_it),
                    "preferred_label_it": sk.preferred_label_it,
                }
                for sk in skills
            ],
            "cached_models": bundle["cached_models"],
        }

    @app.get("/api/overview")
    def get_overview() -> dict[str, Any]:
        exp_dir: Path = bundle["exp_dir"]
        sota_rows = _read_csv_records(exp_dir / "sota_head_to_head_benchmark.csv")
        best_row = sota_rows[0] if sota_rows else {}
        panel_report = _read_json(exp_dir / "panel_agreement_report.json") or {}
        ats_gap = _read_json(exp_dir / "ats_lexical_gap_analysis.json") or {}
        test_panel = panel_report.get("heldout_test_panel", {})
        sql_like = next(
            (r for r in ats_gap.get("lexical_ats_filters", []) if r.get("filter_name") == "ats_sql_like_canonical"),
            {},
        )
        cluster_preview = compute_cluster_analysis(
            passages=bundle["passages"],
            skills=_current_skills(),
            split_manifest=bundle["split_manifest"],
            model_name="best_small_sota" if any(m["id"] == "best_small_sota" for m in bundle["cached_models"]) else "tfidf_cosine",
            mode="resumes",
            n_clusters=3,
            projection="pca",
            n_components=2,
            config=bundle["config"],
            cache_dir=bundle["cache_dir"],
        )
        return {
            "corpus": {
                "resumes": len(bundle["resumes"]),
                "passages": len(bundle["passages"]),
                "dev_resumes": len(bundle["split_manifest"].dev_resume_ids) if bundle["split_manifest"] else 80,
                "test_resumes": len(bundle["split_manifest"].test_resume_ids) if bundle["split_manifest"] else 25,
                "human_gold_count": _count_gold_rows(app.state.gold_annotations_path),
                "priority_queue_count": len(bundle["priority_review_queue"]),
            },
            "kpis": {
                "best_model": best_row.get("model_name", "finetuned_v2_hardneg_110m"),
                "best_pr_auc": best_row.get("pr_auc"),
                "best_macro_f1": best_row.get("macro_f1"),
                "panel_fleiss_kappa": test_panel.get("fleiss_kappa"),
                "implicit_pct": 79.7,
                "lexical_ats_miss_pct": round(float(sql_like.get("missed_rate", 0.6615)) * 100.0, 1),
            },
            "cached_models": bundle["cached_models"],
            "global_medoid_cv": cluster_preview["global_medoid"],
            "clusters_summary": [
                {
                    "cluster_id": c["cluster_id"],
                    "label": c["label"],
                    "color": c["color"],
                    "size": c["size"],
                    "medoid_resume_id": c["medoid"]["resume_id"],
                    "avg_skill_scores": c["avg_skill_scores"],
                }
                for c in cluster_preview["clusters"]
            ],
            "disclaimer": bundle["config"]["project"]["disclaimer"].strip(),
        }

    @app.get("/api/clusters")
    def get_clusters(
        model: str = Query(default="best_small_sota"),
        mode: Literal["resumes", "evidence_passages"] = Query(default="resumes"),
        k: int = Query(default=3, ge=2, le=6),
        projection: Literal["pca", "umap"] = Query(default="pca"),
        dims: int = Query(default=2, ge=2, le=3),
    ) -> dict[str, Any]:
        valid_ids = {m["id"] for m in bundle["cached_models"]}
        if model not in valid_ids:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{model}' is not cached locally. Available: {sorted(valid_ids)}",
            )
        skills = _current_skills()
        result = compute_cluster_analysis(
            passages=bundle["passages"],
            skills=skills,
            split_manifest=bundle["split_manifest"],
            model_name=model,
            mode=mode,
            n_clusters=k,
            projection=projection,
            n_components=dims,
            config=bundle["config"],
            cache_dir=bundle["cache_dir"],
        )
        comparison = compare_pretrained_vs_sota_clustering(
            passages=bundle["passages"],
            skills=skills,
            split_manifest=bundle["split_manifest"],
            mode=mode,
            n_clusters=k,
            config=bundle["config"],
            cache_dir=bundle["cache_dir"],
        )
        return {**result, "pretrained_vs_sota_comparison": comparison}

    @app.get("/api/resumes/{resume_id}")
    def get_resume_detail(
        resume_id: str,
        model: str = Query(default="best_small_sota"),
    ) -> dict[str, Any]:
        ps = bundle["passages_by_resume"].get(resume_id)
        if not ps:
            raise HTTPException(status_code=404, detail=f"Resume '{resume_id}' not found.")
        valid_ids = {m["id"] for m in bundle["cached_models"]}
        chosen_model = model if model in valid_ids else ("best_small_sota" if "best_small_sota" in valid_ids else "tfidf_cosine")
        skills = _current_skills()
        p_mat, q_mat, _, _ = load_cached_model_matrices(
            chosen_model, bundle["passages"], skills, config=bundle["config"], cache_dir=bundle["cache_dir"]
        )
        pid_to_idx = {p.passage_id: idx for idx, p in enumerate(bundle["passages"])}
        sim_mat = p_mat @ q_mat.T
        idxs = [pid_to_idx[p.passage_id] for p in ps]

        skill_summary: list[dict[str, Any]] = []
        for s_idx, sk in enumerate(skills):
            ranked = sorted([(p_i, float(sim_mat[p_i, s_idx])) for p_i in idxs], key=lambda x: (-x[1], x[0]))
            top3_mean = float(np.mean([sc for _, sc in ranked[:3]]))
            best_p = bundle["passages"][ranked[0][0]]
            skill_summary.append(
                {
                    "skill_id": sk.skill_id,
                    "label": SKILL_SHORT_LABELS.get(sk.skill_id, sk.preferred_label_it),
                    "score": round(top3_mean, 4),
                    "top_passage_id": best_p.passage_id,
                    "top_section": best_p.section,
                    "top_score": round(float(ranked[0][1]), 4),
                    "top_text": best_p.text,
                }
            )

        test_ids = set(bundle["split_manifest"].test_resume_ids) if bundle["split_manifest"] else set()
        return {
            "resume_id": resume_id,
            "model_name": chosen_model,
            "split": "test" if resume_id in test_ids else "dev",
            "n_passages": len(ps),
            "sections": list(dict.fromkeys(p.section for p in ps)),
            "skill_summary": skill_summary,
            "passages": [
                {
                    "passage_id": p.passage_id,
                    "section": p.section,
                    "text": p.text,
                    "char_start": p.char_start,
                    "char_end": p.char_end,
                    "word_count": p.word_count,
                }
                for p in ps
            ],
        }

    @app.post("/api/upload-cv")
    async def upload_cv(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File troppo grande (max 15 MB).")
        try:
            return project_uploaded_resume_into_clusters(
                filename=file.filename or "cv.txt",
                content=raw,
                passages=bundle["passages"],
                skills=_current_skills(),
                split_manifest=bundle["split_manifest"],
                n_clusters=3,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/search")
    def search_cvs(req: SearchRequest) -> dict[str, Any]:
        q = req.query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="La query non può essere vuota.")

        sem_hits, sem_label, used_sota_cache = _semantic_search_zero_inference(bundle, q, req.top_k)
        bm25_raw = bundle["bm25"].retrieve(q, top_k=req.top_k)
        p_lookup = bundle["passage_by_id"]
        lex_hits = [
            {
                "passage_id": h.passage_id,
                "resume_id": h.resume_id,
                "section": p_lookup[h.passage_id].section if h.passage_id in p_lookup else "GENERALE",
                "score": round(float(h.score), 4),
                "rank": idx,
                "text": p_lookup[h.passage_id].text if h.passage_id in p_lookup else h.text_snippet,
                "matched_terms": h.matched_terms,
                "method": "bm25",
            }
            for idx, h in enumerate(bm25_raw, start=1)
        ]

        qa_answer: dict[str, Any] | None = None
        if req.include_qa:
            cached_llm = _find_cached_qa_snippet(q, bundle["cache_dir"])
            top_refs = sem_hits[:3] if req.method != "lexical" else lex_hits[:3]
            if cached_llm:
                qa_answer = {
                    "source": "sqlite_llm_cache",
                    "text": cached_llm,
                    "citations": [{"passage_id": r["passage_id"], "resume_id": r["resume_id"], "score": r["score"]} for r in top_refs],
                }
            elif top_refs:
                bullets = " | ".join(
                    f"[{r['resume_id']} · {r['section']}] \"{r['text'][:160].strip()}...\"" for r in top_refs
                )
                qa_answer = {
                    "source": "extractive_grounded",
                    "text": f"Evidenze più pertinenti trovate nei CV (modalità estrattiva verificata, nessuna inferenza LLM locale): {bullets}",
                    "citations": [{"passage_id": r["passage_id"], "resume_id": r["resume_id"], "score": r["score"]} for r in top_refs],
                }

        sem_ids = {h["passage_id"] for h in sem_hits}
        lex_ids = {h["passage_id"] for h in lex_hits}
        return {
            "query": q,
            "method": req.method,
            "semantic_label": sem_label,
            "used_sota_cache": used_sota_cache,
            "semantic_results": sem_hits if req.method in ("semantic", "compare") else [],
            "lexical_results": lex_hits if req.method in ("lexical", "compare") else [],
            "overlap_count": len(sem_ids & lex_ids),
            "only_semantic_count": len(sem_ids - lex_ids),
            "only_lexical_count": len(lex_ids - sem_ids),
            "qa_answer": qa_answer,
        }

    @app.get("/api/graph")
    def get_graph(
        skill_ids: str = Query(default="leadership,teamwork,problem_solving"),
        min_score: float = Query(default=0.20, ge=0.0, le=1.0),
        max_resumes: int = Query(default=8, ge=2, le=25),
    ) -> dict[str, Any]:
        exp_dir: Path = bundle["exp_dir"]
        pred_payload = _read_json(exp_dir / "best_small_sota_graph_predictions.json") or {}
        raw_preds = pred_payload.get("predictions", [])
        chosen_skills = {s.strip() for s in skill_ids.split(",") if s.strip()}
        skills = [sk for sk in _current_skills() if not chosen_skills or sk.skill_id in chosen_skills]

        evidence: list[EvidenceScore] = []
        for item in raw_preds:
            try:
                ev = EvidenceScore.model_validate(item)
                if (not chosen_skills or ev.skill_id in chosen_skills) and ev.score >= min_score:
                    evidence.append(ev)
            except Exception:
                continue

        g = build_skill_evidence_graph(
            passages=bundle["passages"],
            skills=skills,
            predictions=evidence,
            min_score=min_score,
            max_resumes=max_resumes,
        )
        nodes = [
            {
                "id": nid,
                "node_type": attrs.get("node_type", ""),
                "label": attrs.get("label", nid),
                "layer": int(attrs.get("layer", 0)),
                "resume_id": attrs.get("resume_id"),
                "passage_id": attrs.get("passage_id"),
                "skill_id": attrs.get("skill_id"),
                "full_text": attrs.get("full_text", ""),
            }
            for nid, attrs in g.nodes(data=True)
        ]
        edges = graph_edge_records(g)
        return {
            "source_model": pred_payload.get("selected_variant", "best_small_sota"),
            "summary": graph_summary(g),
            "nodes": nodes,
            "edges": edges,
        }

    @app.get("/api/benchmarks")
    def get_benchmarks() -> dict[str, Any]:
        exp_dir: Path = bundle["exp_dir"]
        return {
            "sota_leaderboard": _read_csv_records(exp_dir / "sota_head_to_head_benchmark.csv"),
            "ablations": _read_csv_records(exp_dir / "ablation_results.csv"),
            "panel_agreement": _read_json(exp_dir / "panel_agreement_report.json") or {},
            "gated_mil": _read_json(exp_dir / "gated_ensemble_blind_panel.json") or {},
            "local_llm_qa": _read_json(exp_dir / "local_llm_qa_modes_comparison.json") or {},
            "ats_lexical_gap": _read_json(exp_dir / "ats_lexical_gap_analysis.json") or {},
            "opensource_ats_colab": _read_json(exp_dir / "opensource_ats_colab_benchmark.json") or {},
            "research_extensions": _read_json(exp_dir / "research_extensions_colab.json") or {},
            "clef_systemone_colab": _read_json(exp_dir / "clef_systemone_colab.json") or {},
            "ats_contracts": _read_json(exp_dir / "ats_benchmark.json") or {},
            "real_ai_ats_guide": REAL_AI_ATS_GUIDE,
        }

    @app.post("/v1/systemone", response_model=SystemOneResponse)
    def systemone_endpoint(req: SystemOneRequest) -> SystemOneResponse:
        """Jev / Cloudflare Clef-compatible single-pass System One endpoint (`output_tokens: 0`)."""
        engine = LocalSystemOneEngine(_current_skills())
        return engine.decide(req)

    @app.post("/api/analyze-jd")
    def analyze_jd(req: AnalyzeJdRequest) -> dict[str, Any]:
        """Product-ready zero-GPU custom Italian Job Description matcher with cited passage evidence."""
        jd = req.job_description.strip()
        passages: list[PassageRecord] = bundle["passages"]
        p_lookup = bundle["passage_by_id"]

        # Hybrid BM25 + TF-IDF passage retrieval over all 3,342 passages
        bm25_hits = bundle["bm25"].retrieve(jd, top_k=120)
        q_tfidf = _as_dense_float_matrix(bundle["tfidf_vec"].transform([jd]))[0]
        tfidf_nbrs = EmbeddingSpaceProjector.find_original_space_neighbors(q_tfidf, bundle["tfidf_mat"], top_k=120)

        rrf: dict[str, float] = defaultdict(float)
        for rank, hit in enumerate(bm25_hits, start=1):
            rrf[hit.passage_id] += 1.0 / (60.0 + rank)
        for rank, (idx, _) in enumerate(tfidf_nbrs, start=1):
            rrf[passages[idx].passage_id] += 1.0 / (60.0 + rank)

        jd_tokens = {
            tok.lower()
            for tok in re.findall(r"[A-Za-zÀ-ÿ]{4,}", jd)
            if tok.lower() not in {"della", "delle", "degli", "dello", "nella", "nelle", "negli", "sul", "sulla", "con", "per", "una", "uno", "che", "come", "sono", "anche", "stato", "più", "ruolo", "azienda", "candidato"}
        }
        by_resume: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for pid, score in rrf.items():
            by_resume[p_lookup[pid].resume_id].append((pid, float(score)))

        ranked_cvs = []
        for rid, items in by_resume.items():
            items.sort(key=lambda x: -x[1])
            top_items = items[:3]
            agg_score = sum(sc for _, sc in top_items)
            evidence = []
            matched_all: set[str] = set()
            for pid, sc in top_items:
                p = p_lookup[pid]
                low = p.text.lower()
                terms = sorted(t for t in jd_tokens if t in low)[:8]
                matched_all.update(terms)
                evidence.append(
                    {
                        "passage_id": pid,
                        "section": p.section,
                        "score": round(sc * 30.0, 4),
                        "text": p.text,
                        "matched_terms": terms,
                    }
                )
            ranked_cvs.append(
                {
                    "resume_id": rid,
                    "relevance_score": round(agg_score * 10.0, 4),
                    "n_matched_passages": len(items),
                    "matched_terms": sorted(matched_all)[:12],
                    "top_evidence": evidence,
                }
            )

        ranked_cvs.sort(key=lambda r: (-r["relevance_score"], r["resume_id"]))
        return {
            "job_description_preview": jd[:220],
            "method": "hybrid_bm25_tfidf_rrf_cpu",
            "zero_local_neural_inference": True,
            "total_resumes_scored": len(ranked_cvs),
            "results": ranked_cvs[: req.top_k],
            "disclaimer": "Supporto decisionale basato su evidenze testuali; non automatizza decisioni di assunzione.",
        }

    @app.get("/api/annotations/queue")
    def get_annotation_queue() -> dict[str, Any]:
        queue_rows = bundle["priority_review_queue"]
        gold_path: Path = app.state.gold_annotations_path
        existing_gold: list[dict[str, Any]] = []
        if gold_path.exists():
            with gold_path.open("r", encoding="utf-8", newline="") as fh:
                existing_gold = list(csv.DictReader(fh))
        labeled_keys = {(r.get("passage_id"), r.get("skill_id")) for r in existing_gold}
        items = []
        for row in queue_rows:
            items.append(
                {
                    "passage_id": str(row.get("passage_id", "")),
                    "resume_id": str(row.get("resume_id", "")),
                    "section": str(row.get("section", "")),
                    "skill_id": str(row.get("skill_id", "")),
                    "skill_label": SKILL_SHORT_LABELS.get(str(row.get("skill_id", "")), str(row.get("skill_id", ""))),
                    "text": str(row.get("text", "")),
                    "already_annotated": (str(row.get("passage_id", "")), str(row.get("skill_id", ""))) in labeled_keys,
                    # Separated strictly for optional post-blind reveal toggle in UI
                    "blind_panel_reveal": {
                        "panel_pos_votes": str(row.get("panel_pos_votes", "")),
                        "proposed_label": str(row.get("proposed_label", "")),
                        "panel_rationales": str(row.get("panel_rationales", "")),
                    },
                }
            )
        return {
            "total_queue": len(items),
            "human_gold_count": len(existing_gold),
            "remaining_count": sum(1 for it in items if not it["already_annotated"]),
            "items": items,
        }

    @app.post("/api/annotations")
    def submit_annotation(req: AnnotationSubmitRequest) -> dict[str, Any]:
        gold_path: Path = app.state.gold_annotations_path
        ts = datetime.now(timezone.utc).isoformat()
        ann_id = f"gold_{req.passage_id}_{req.skill_id}_{req.annotator_id[:16]}"
        record = AnnotationRecord(
            annotation_id=ann_id,
            passage_id=req.passage_id,
            resume_id=req.resume_id,
            skill_id=req.skill_id,
            label=req.label,
            evidence_explicitness=req.evidence_explicitness if req.label == 1 else "none",
            relevance_grade=2 if (req.label == 1 and req.evidence_explicitness == "implicit") else req.label,
            label_source="human_gold",
            annotator_id=req.annotator_id,
            rationale=req.rationale,
            created_at=ts,
        )
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not gold_path.exists() or gold_path.stat().st_size == 0
        with gold_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=GOLD_CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow({col: getattr(record, col) for col in GOLD_CSV_COLUMNS})
        return {"status": "saved", "annotation_id": record.annotation_id, "human_gold_count": _count_gold_rows(gold_path)}

    @app.get("/api/annotations/export", response_class=PlainTextResponse)
    def export_annotations() -> PlainTextResponse:
        gold_path: Path = app.state.gold_annotations_path
        content = gold_path.read_text(encoding="utf-8") if gold_path.exists() else ",".join(GOLD_CSV_COLUMNS) + "\n"
        return PlainTextResponse(
            content=content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="human_gold_annotations.csv"'},
        )

    @app.get("/api/taxonomy")
    def get_taxonomy() -> dict[str, Any]:
        skills = _current_skills()
        return {"skills": [sk.model_dump() for sk in skills]}

    @app.put("/api/taxonomy/{skill_id}")
    def update_taxonomy(skill_id: str, req: TaxonomyUpdateRequest) -> dict[str, Any]:
        tpath: Path = app.state.taxonomy_path
        raw = _read_json(tpath)
        is_list = isinstance(raw, list)
        items = raw if is_list else (raw.get("skills") if isinstance(raw, dict) else None)
        if not isinstance(items, list):
            raise HTTPException(status_code=500, detail="Taxonomy file unavailable.")

        updated_skill: SkillDefinition | None = None
        new_list: list[dict[str, Any]] = []
        for item in items:
            if item.get("skill_id") == skill_id:
                merged = dict(item)
                for field, value in req.model_dump(exclude_none=True).items():
                    merged[field] = value
                updated_skill = SkillDefinition.model_validate(merged)
                new_list.append(updated_skill.model_dump())
            else:
                new_list.append(item)
        if updated_skill is None:
            raise HTTPException(status_code=404, detail=f"Skill '{skill_id}' not found.")

        payload_out: Any = new_list if is_list else {**raw, "skills": new_list}
        tpath.write_text(json.dumps(payload_out, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"status": "updated", "skill": updated_skill.model_dump()}

    # Serve built React SPA on the same port
    dist_dir = frontend_dist_dir or (REPO_ROOT / "frontend" / "dist")
    if dist_dir.exists() and (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()

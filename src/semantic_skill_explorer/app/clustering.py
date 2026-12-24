"""Pure original-space clustering, c-TF-IDF labeling, and medoid CV/passage explorer.

Design guarantees:
- Clustering and medoid selection ALWAYS operate in the ORIGINAL vector space (L2-normalized
  spherical K-Means with exact cosine reassignment), never on 2D/3D PCA/UMAP coordinates.
- Zero local PyTorch/neural inference: cached dense matrices load strictly from
  `data/cache/embeddings/*.npz` and cached query/skill vectors from `data/cache/query_vectors.sqlite`.
- Free-text queries and uploaded PDF/TXT résumés use fast local TF-IDF cosine alignment.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from semantic_skill_explorer.app.state import (
    EmbeddingSpaceProjector,
    _as_dense_float_matrix,
    parse_uploaded_resume,
)
from semantic_skill_explorer.config import REPO_ROOT, load_config
from semantic_skill_explorer.data.cache import PersistentEmbeddingCache, PersistentVectorCache
from semantic_skill_explorer.schemas import PassageRecord, SkillDefinition, SplitManifest

CLUSTER_PALETTE: tuple[str, ...] = (
    "#4F46E5",  # Indigo
    "#10B981",  # Emerald
    "#D97706",  # Amber
    "#0EA5E9",  # Sky
    "#E11D48",  # Rose
    "#7C3AED",  # Violet
)

ITALIAN_CLUSTER_STOPWORDS: frozenset[str] = frozenset(
    {
        # Function words
        "a", "ad", "ai", "al", "alla", "alle", "allo", "anche", "avere", "che", "chi", "ci",
        "con", "cui", "da", "dagli", "dai", "dal", "dalla", "dalle", "dallo", "degli", "dei",
        "del", "della", "delle", "dello", "di", "e", "ed", "era", "essere", "fra", "gli", "ha",
        "hanno", "ho", "i", "il", "in", "la", "le", "li", "lo", "ma", "me", "mi", "ne", "negli",
        "nei", "nel", "nella", "nelle", "nello", "no", "noi", "non", "o", "per", "più", "piu",
        "può", "puo", "se", "sei", "si", "sia", "siamo", "sono", "su", "sugli", "sui", "sul",
        "sulla", "sulle", "sullo", "tra", "un", "una", "uno", "vi", "voi",
        # Extra connectors & English residue
        "all", "and", "come", "dopo", "due", "durante", "fino", "for", "from", "inoltre",
        "loro", "molto", "ogni", "oltre", "ottima", "ottimo", "parte", "primo", "prima",
        "quando", "quanto", "questa", "queste", "questi", "questo", "quindi", "senza",
        "solo", "stato", "stata", "stati", "state", "suo", "sua", "suoi", "sue", "the", "to",
        "tutti", "tutte", "tutto", "with", "of", "on", "or",
        # CV boilerplate & redaction placeholders
        "anno", "anni", "azienda", "aziende", "citta", "città", "competenze", "competenza",
        "curriculum", "corso", "dall", "data", "dell", "email", "esperienza", "esperienze", "formazione",
        "indirizzo", "italiano", "inglese", "lavorato", "lavoro", "laurea", "lingue", "luogo",
        "mese", "mesi", "nell", "nome", "numero", "organizzazione", "persona", "persone", "profilo",
        "presso", "professionale", "professionali", "ruolo", "sezione", "contesto", "societa",
        "società", "sull", "telefono", "titolo", "tore", "trice", "universita", "università", "vita", "volto",
    }
)

CACHED_MODEL_SPEC: dict[str, dict[str, str]] = {
    "best_small_sota": {
        "label": "Best Small SOTA (Fine-Tuned IT 110M)",
        "model_id_key": "__best_small_sota__",
        "short": "Fine-Tuned v2",
    },
    "italian_biencoder": {
        "label": "SBERT-IT Pretrained (110M)",
        "model_id_key": "pretrained_italian_model",
        "short": "Pretrained IT",
    },
    "multilingual_biencoder": {
        "label": "MiniLM Multilingual (118M)",
        "model_id_key": "pretrained_multilingual_model",
        "short": "MiniLM Multi",
    },
    "mlx_embedding": {
        "label": "MLX E5-Small (Apple Silicon)",
        "model_id_key": "mlx_embedding_model",
        "short": "MLX E5-Small",
    },
}

SKILL_SHORT_LABELS: dict[str, str] = {
    "leadership": "Leadership",
    "teamwork": "Teamwork",
    "problem_solving": "Problem solving",
}


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return arr / safe


def _resolve_model_id(model_name: str, cfg: dict[str, Any]) -> str:
    spec = CACHED_MODEL_SPEC.get(model_name)
    if not spec:
        return model_name
    key = spec["model_id_key"]
    if key == "__best_small_sota__":
        return "best_small_sota"
    return str(cfg.get("models", {}).get(key, model_name))


def list_cached_embedding_models(
    passages: list[PassageRecord],
    config: dict[str, Any] | None = None,
    cache_dir: str | Path = "data/cache",
) -> list[dict[str, str]]:
    """Return models with an exact valid `.npz` passage cache on disk (zero model loading)."""
    cfg = config if config is not None else load_config()
    emb_cache = PersistentEmbeddingCache(cache_dir)
    use_ctx = bool(cfg.get("cache", {}).get("use_contextual_chunks", True))
    available: list[dict[str, str]] = []
    for mname, spec in CACHED_MODEL_SPEC.items():
        model_id = _resolve_model_id(mname, cfg)
        if emb_cache.load_embeddings(passages, model_name=mname, model_id=model_id, use_contextual=use_ctx) is not None:
            available.append(
                {
                    "id": mname,
                    "label": spec["label"],
                    "short": spec["short"],
                    "source": "disk_npz_cache",
                }
            )
    available.append(
        {
            "id": "tfidf_cosine",
            "label": "TF-IDF Cosine (Lessicale, CPU)",
            "short": "TF-IDF",
            "source": "local_tfidf",
        }
    )
    return available


def _tokenize_clean_it(text: str) -> list[str]:
    cleaned = re.sub(r"\b[a-zàèéìòù]+/trice\b", lambda m: m.group(0).split("/")[0], text.lower())
    cleaned = re.sub(r"\b(?:dell|dall|nell|sull|all|quest|quell|anch)'", " ", cleaned)
    return [
        tok
        for tok in re.findall(r"[a-zàèéìòù]{4,}", cleaned)
        if tok not in ITALIAN_CLUSTER_STOPWORDS
    ]


def extract_ctfidf_keywords(
    cluster_texts: dict[int, list[str]],
    top_n: int = 6,
) -> dict[int, list[str]]:
    """Compute class-based TF-IDF keywords distinguishing each cluster in Italian."""
    ordered_ids = sorted(cluster_texts.keys())
    if not ordered_ids:
        return {}

    docs = [" ".join(cluster_texts[cid]) for cid in ordered_ids]
    if all(not d.strip() for d in docs):
        return {cid: [] for cid in ordered_ids}

    vectorizer = CountVectorizer(
        tokenizer=_tokenize_clean_it,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=1,
        max_features=4000,
    )
    try:
        counts = np.asarray(vectorizer.fit_transform(docs).toarray(), dtype=np.float64)
    except ValueError:
        return {cid: [] for cid in ordered_ids}

    terms = np.asarray(vectorizer.get_feature_names_out())
    total_per_class = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    tf = counts / total_per_class
    total_per_term = np.maximum(counts.sum(axis=0), 1.0)
    avg_words = float(counts.sum()) / max(1, len(ordered_ids))
    idf = np.log1p(avg_words / total_per_term)
    ctfidf = tf * idf

    keywords: dict[int, list[str]] = {}
    for row_idx, cid in enumerate(ordered_ids):
        scores = ctfidf[row_idx]
        order = np.argsort(-scores, kind="mergesort")
        picked: list[str] = []
        seen_roots: set[str] = set()
        for t_idx in order:
            if scores[t_idx] <= 0.0:
                break
            term = str(terms[t_idx])
            if " " in term and any(part in ITALIAN_CLUSTER_STOPWORDS for part in term.split()):
                continue
            root = term.split()[0][:5]
            if root in seen_roots and len(picked) >= 3:
                continue
            picked.append(term)
            seen_roots.add(root)
            if len(picked) >= top_n:
                break
        keywords[cid] = picked
    return keywords


def _build_cluster_label(keywords: list[str], cluster_idx: int) -> str:
    if not keywords:
        return f"Cluster {cluster_idx + 1}"
    picked: list[str] = []
    seen_words: set[str] = set()
    for kw in keywords:
        words = kw.lower().split()
        if any(w in seen_words for w in words):
            continue
        picked.append(kw.capitalize())
        seen_words.update(words)
        if len(picked) >= 3:
            break
    return " · ".join(picked) if picked else f"Cluster {cluster_idx + 1}"


def spherical_kmeans_original_space(
    vectors: np.ndarray,
    n_clusters: int = 3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run spherical K-Means strictly on L2-normalized vectors in original space."""
    normed = _l2_normalize_rows(vectors)
    n_samples = normed.shape[0]
    k = max(1, min(int(n_clusters), n_samples))
    if k == 1:
        centroid = _l2_normalize_rows(normed.mean(axis=0, keepdims=True))
        return np.zeros(n_samples, dtype=np.int64), centroid

    km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    raw_labels = km.fit_predict(normed)
    centroids = np.zeros((k, normed.shape[1]), dtype=np.float64)
    for cid in range(k):
        mask = raw_labels == cid
        if np.any(mask):
            centroids[cid] = _l2_normalize_rows(normed[mask].mean(axis=0))
        else:
            centroids[cid] = _l2_normalize_rows(km.cluster_centers_[cid])

    # Final exact cosine assignment against normalized centroids
    sims = normed @ centroids.T
    labels = np.argmax(sims, axis=1).astype(np.int64)
    for cid in range(k):
        mask = labels == cid
        if np.any(mask):
            centroids[cid] = _l2_normalize_rows(normed[mask].mean(axis=0))

    # Deterministic cluster ordering: sort clusters descending by size, then by first member index
    sizes = [(int(np.sum(labels == cid)), -int(np.argmax(labels == cid)) if np.any(labels == cid) else 0, cid) for cid in range(k)]
    sizes.sort(reverse=True)
    remap = {old_cid: new_cid for new_cid, (_, _, old_cid) in enumerate(sizes)}
    remapped_labels = np.asarray([remap[int(c)] for c in labels], dtype=np.int64)
    remapped_centroids = np.vstack([centroids[old_cid] for _, _, old_cid in sizes])
    return remapped_labels, remapped_centroids


def find_medoid(
    vectors: np.ndarray,
    centroid: np.ndarray,
    indices: list[int],
    top_n: int = 3,
) -> tuple[int, float, list[tuple[int, float]]]:
    """Return `(medoid_idx, cosine_to_centroid, top_representatives)` in original vector space."""
    if not indices:
        raise ValueError("indices must not be empty when computing a medoid.")
    normed = _l2_normalize_rows(vectors)
    c_norm = _l2_normalize_rows(centroid)
    scored = [(int(idx), float(np.dot(normed[idx], c_norm))) for idx in indices]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    best_idx, best_sim = scored[0]
    return best_idx, best_sim, scored[:top_n]


def _load_skill_vectors_for_model(
    model_name: str,
    passages: list[PassageRecord],
    passage_matrix: np.ndarray,
    skills: list[SkillDefinition],
    cfg: dict[str, Any],
    cache_dir: str | Path,
) -> tuple[np.ndarray, str]:
    """Load exact cached skill query vectors from SQLite, falling back to passage prototypes."""
    model_id = _resolve_model_id(model_name, cfg)
    q_texts = [sk.query_text("full_indicators") for sk in skills]
    if model_name != "tfidf_cosine":
        vcache = PersistentVectorCache(cache_dir)
        for prefix in ("q:", ""):
            found = vcache.get_many(model_id, prefix, q_texts)
            if len(found) == len(skills):
                mat = np.vstack([np.asarray(found[qt], dtype=np.float64) for qt in q_texts])
                return _l2_normalize_rows(mat), "sqlite_cache"
            if model_name != "best_small_sota":
                found_name = vcache.get_many(model_name, prefix, q_texts)
                if len(found_name) == len(skills):
                    mat = np.vstack([np.asarray(found_name[qt], dtype=np.float64) for qt in q_texts])
                    return _l2_normalize_rows(mat), "sqlite_cache"

    # Zero-inference fallback: TF-IDF match top passages per skill inside the SAME cached space
    tfidf = TfidfVectorizer(
        tokenizer=_tokenize_clean_it,
        token_pattern=None,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=4096,
    )
    corpus_texts = [p.text for p in passages]
    p_tfidf = _l2_normalize_rows(np.asarray(tfidf.fit_transform(corpus_texts).toarray(), dtype=np.float64))
    q_tfidf = _l2_normalize_rows(np.asarray(tfidf.transform(q_texts).toarray(), dtype=np.float64))

    if model_name == "tfidf_cosine":
        return q_tfidf, "local_tfidf"

    norm_p = _l2_normalize_rows(passage_matrix)
    proto_rows: list[np.ndarray] = []
    for s_idx in range(len(skills)):
        sims = p_tfidf @ q_tfidf[s_idx]
        top_ix = np.argsort(-sims)[:15]
        weights = np.maximum(sims[top_ix], 1e-4)
        proto = np.average(norm_p[top_ix], axis=0, weights=weights)
        proto_rows.append(_l2_normalize_rows(proto))
    return np.vstack(proto_rows), "passage_prototype_fallback"


def load_cached_model_matrices(
    model_name: str,
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    config: dict[str, Any] | None = None,
    cache_dir: str | Path = "data/cache",
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Load `(passage_matrix, skill_matrix, matrix_source, skill_vector_source)` with zero PyTorch."""
    cfg = config if config is not None else load_config()
    if model_name == "tfidf_cosine":
        tfidf = TfidfVectorizer(
            tokenizer=_tokenize_clean_it,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=4096,
        )
        p_mat = _l2_normalize_rows(_as_dense_float_matrix(tfidf.fit_transform([p.text for p in passages])))
        q_mat = _l2_normalize_rows(
            _as_dense_float_matrix(tfidf.transform([sk.query_text("full_indicators") for sk in skills]))
        )
        return p_mat, q_mat, "local_tfidf", "local_tfidf"

    emb_cache = PersistentEmbeddingCache(cache_dir)
    use_ctx = bool(cfg.get("cache", {}).get("use_contextual_chunks", True))
    model_id = _resolve_model_id(model_name, cfg)
    cached = emb_cache.load_embeddings(passages, model_name=model_name, model_id=model_id, use_contextual=use_ctx)
    if cached is None:
        raise FileNotFoundError(
            f"No precomputed NPZ embedding cache found for model '{model_name}' (model_id='{model_id}')."
        )
    _, raw_mat = cached
    p_mat = _l2_normalize_rows(np.asarray(raw_mat, dtype=np.float64))
    q_mat, q_src = _load_skill_vectors_for_model(model_name, passages, p_mat, skills, cfg, cache_dir)
    return p_mat, q_mat, "disk_npz_cache", q_src


def _safe_clustering_metrics(
    vectors: np.ndarray,
    labels: np.ndarray,
    reference_labels: np.ndarray | None = None,
) -> dict[str, float | None]:
    unique = set(int(x) for x in labels.tolist())
    sil: float | None = None
    if len(unique) >= 2 and len(unique) < len(labels):
        try:
            sil = round(float(silhouette_score(vectors, labels, metric="cosine")), 4)
        except Exception:
            sil = None
    ari: float | None = None
    nmi: float | None = None
    if reference_labels is not None and len(set(int(x) for x in reference_labels.tolist())) >= 2:
        try:
            ari = round(float(adjusted_rand_score(reference_labels, labels)), 4)
            nmi = round(float(normalized_mutual_info_score(reference_labels, labels)), 4)
        except Exception:
            ari, nmi = None, None
    return {"silhouette_cosine": sil, "ari": ari, "nmi": nmi}


def _compute_blind_panel_separation(
    passages: list[PassageRecord],
    passage_matrix: np.ndarray,
    skills: list[SkillDefinition],
    repo_root: Path,
    random_state: int = 42,
) -> dict[str, Any] | None:
    """Measure 3-cluster separation on single-skill positive passages from the 25 held-out CVs."""
    csv_path = repo_root / "data" / "annotations" / "llm_panel_silver_test.csv"
    if not csv_path.exists():
        return None
    import csv

    pos_skills_by_pid: dict[str, set[str]] = defaultdict(set)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("label", "0")) == "1":
                pos_skills_by_pid[str(row["passage_id"])].add(str(row["skill_id"]))

    skill_to_idx = {sk.skill_id: i for i, sk in enumerate(skills)}
    pid_to_idx = {p.passage_id: i for i, p in enumerate(passages)}
    sel_indices: list[int] = []
    true_labels: list[int] = []
    for pid, sks in sorted(pos_skills_by_pid.items()):
        if len(sks) == 1 and pid in pid_to_idx:
            sk_id = next(iter(sks))
            if sk_id in skill_to_idx:
                sel_indices.append(pid_to_idx[pid])
                true_labels.append(skill_to_idx[sk_id])

    if len(sel_indices) < 6 or len(set(true_labels)) < 2:
        return None

    sub_mat = _l2_normalize_rows(passage_matrix[sel_indices])
    true_arr = np.asarray(true_labels, dtype=np.int64)
    pred_labels, _ = spherical_kmeans_original_space(sub_mat, n_clusters=len(set(true_labels)), random_state=random_state)
    metrics = _safe_clustering_metrics(sub_mat, pred_labels, reference_labels=true_arr)
    true_sil = round(float(silhouette_score(sub_mat, true_arr, metric="cosine")), 4)
    return {
        "n_passages": len(sel_indices),
        "true_label_silhouette_cosine": true_sil,
        **metrics,
    }


def _aggregate_resume_vectors_and_skills(
    passages: list[PassageRecord],
    passage_matrix: np.ndarray,
    skills: list[SkillDefinition],
    skill_matrix: np.ndarray,
    split_manifest: SplitManifest | None = None,
) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
    """Aggregate passages into per-CV unit vectors and top-3 skill evidence summaries."""
    by_resume: dict[str, list[int]] = defaultdict(list)
    for idx, p in enumerate(passages):
        by_resume[p.resume_id].append(idx)

    sim_matrix = passage_matrix @ skill_matrix.T  # (N_passages, N_skills)
    test_ids = set(split_manifest.test_resume_ids) if split_manifest else set()

    resume_ids = sorted(by_resume.keys())
    resume_vecs: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    for rid in resume_ids:
        p_idxs = by_resume[rid]
        cv_vec = _l2_normalize_rows(passage_matrix[p_idxs].mean(axis=0))
        resume_vecs.append(cv_vec)

        skill_scores: dict[str, float] = {}
        top_evidence: dict[str, dict[str, Any]] = {}
        for s_idx, sk in enumerate(skills):
            ranked = sorted(
                [(p_i, float(sim_matrix[p_i, s_idx])) for p_i in p_idxs],
                key=lambda pair: (-pair[1], pair[0]),
            )
            top3 = [score for _, score in ranked[:3]]
            skill_scores[sk.skill_id] = round(float(np.mean(top3)), 4)
            best_p = passages[ranked[0][0]]
            top_evidence[sk.skill_id] = {
                "passage_id": best_p.passage_id,
                "section": best_p.section,
                "score": round(float(ranked[0][1]), 4),
                "text": best_p.text,
            }

        dominant_skill = max(skills, key=lambda sk: skill_scores[sk.skill_id]).skill_id
        full_text = "\n\n".join(passages[i].text for i in p_idxs)
        sections = list(dict.fromkeys(passages[i].section for i in p_idxs))
        meta_rows.append(
            {
                "resume_id": rid,
                "split": "test" if rid in test_ids else "dev",
                "n_passages": len(p_idxs),
                "sections": sections,
                "skill_scores": skill_scores,
                "dominant_skill": dominant_skill,
                "top_evidence": top_evidence,
                "preview_text": full_text[:280],
                "cluster_text": full_text,
            }
        )

    return resume_ids, np.vstack(resume_vecs), meta_rows


def _run_cluster_core(
    *,
    items_matrix: np.ndarray,
    item_records: list[dict[str, Any]],
    skills: list[SkillDefinition],
    n_clusters: int,
    projection: Literal["pca", "umap"],
    n_components: int,
    random_state: int,
    mode: Literal["resumes", "evidence_passages"],
    model_name: str,
    model_label: str,
    matrix_source: str,
    skill_vector_source: str,
    blind_panel_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    norm_mat = _l2_normalize_rows(items_matrix)
    labels, centroids = spherical_kmeans_original_space(norm_mat, n_clusters=n_clusters, random_state=random_state)
    global_centroid = _l2_normalize_rows(norm_mat.mean(axis=0))
    g_medoid_idx, g_medoid_sim, g_top3 = find_medoid(norm_mat, global_centroid, list(range(len(item_records))), top_n=3)

    # Mean cosine similarity to rest of corpus (classic medoid intuition)
    sim_all = norm_mat @ norm_mat.T
    denom = max(1, len(item_records) - 1)
    g_mean_sim = float((np.sum(sim_all[g_medoid_idx]) - 1.0) / denom)

    # Projection strictly for visualization
    proj_method: Literal["pca", "umap"] = "umap" if (projection == "umap" and n_components in (2, 3)) else "pca"
    projector = EmbeddingSpaceProjector()
    coords = projector.fit_transform(norm_mat, method=proj_method, n_components=n_components, random_state=random_state)
    centroid_coords = projector.transform(centroids)
    global_centroid_coord = projector.transform(global_centroid.reshape(1, -1))[0]

    # Cluster grouping + c-TF-IDF
    cluster_indices: dict[int, list[int]] = defaultdict(list)
    cluster_texts: dict[int, list[str]] = defaultdict(list)
    for idx, cid in enumerate(labels.tolist()):
        cluster_indices[cid].append(idx)
        cluster_texts[cid].append(str(item_records[idx]["cluster_text"]))

    keywords_by_c = extract_ctfidf_keywords(cluster_texts, top_n=6)

    # Medoid flags lookup
    cluster_medoid_map: dict[int, int] = {}
    clusters_payload: list[dict[str, Any]] = []

    for cid in sorted(cluster_indices.keys()):
        idxs = cluster_indices[cid]
        m_idx, m_sim, top_reps = find_medoid(norm_mat, centroids[cid], idxs, top_n=3)
        cluster_medoid_map[m_idx] = cid
        kws = keywords_by_c.get(cid, [])
        skill_profile = {
            sk.skill_id: round(float(np.mean([item_records[i]["skill_scores"][sk.skill_id] for i in idxs])), 4)
            for sk in skills
        }
        dom_counts: dict[str, int] = {sk.skill_id: 0 for sk in skills}
        for i in idxs:
            dom = str(item_records[i]["dominant_skill"])
            dom_counts[dom] = dom_counts.get(dom, 0) + 1
        dom_pct = {k: round((v / max(1, len(idxs))) * 100.0, 1) for k, v in dom_counts.items()}

        dev_count = sum(1 for i in idxs if item_records[i].get("split") == "dev")
        test_count = sum(1 for i in idxs if item_records[i].get("split") == "test")

        rep_list: list[dict[str, Any]] = []
        for r_idx, r_sim in top_reps:
            rec = item_records[r_idx]
            rep_list.append(
                {
                    "id": rec["item_id"],
                    "resume_id": rec["resume_id"],
                    "cosine_to_centroid": round(r_sim, 4),
                    "preview_text": rec["preview_text"],
                    "dominant_skill": rec["dominant_skill"],
                    "section": rec.get("section"),
                }
            )

        m_rec = item_records[m_idx]
        clusters_payload.append(
            {
                "cluster_id": cid,
                "label": _build_cluster_label(kws, cid),
                "color": CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
                "size": len(idxs),
                "dev_count": dev_count,
                "test_count": test_count,
                "keywords": kws,
                "avg_skill_scores": skill_profile,
                "dominant_skill_counts": dom_counts,
                "dominant_skill_pct": dom_pct,
                "centroid_coords": [round(float(x), 5) for x in centroid_coords[cid].tolist()],
                "medoid": {
                    "id": m_rec["item_id"],
                    "resume_id": m_rec["resume_id"],
                    "cosine_to_centroid": round(m_sim, 4),
                    "preview_text": m_rec["preview_text"],
                    "dominant_skill": m_rec["dominant_skill"],
                    "skill_scores": m_rec["skill_scores"],
                    "section": m_rec.get("section"),
                },
                "top_representatives": rep_list,
            }
        )

    # Points list for Plotly 2D/3D
    points: list[dict[str, Any]] = []
    for idx, rec in enumerate(item_records):
        cid = int(labels[idx])
        c_sim = float(np.dot(norm_mat[idx], centroids[cid]))
        g_sim = float(np.dot(norm_mat[idx], global_centroid))
        pt: dict[str, Any] = {
            "id": rec["item_id"],
            "resume_id": rec["resume_id"],
            "cluster_id": cid,
            "color": CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
            "coords": [round(float(x), 5) for x in coords[idx].tolist()],
            "split": rec.get("split", "dev"),
            "dominant_skill": rec["dominant_skill"],
            "skill_scores": rec["skill_scores"],
            "cosine_to_cluster_centroid": round(c_sim, 4),
            "cosine_to_global_centroid": round(g_sim, 4),
            "is_cluster_medoid": idx in cluster_medoid_map,
            "is_global_medoid": idx == g_medoid_idx,
            "preview_text": rec["preview_text"],
        }
        if mode == "evidence_passages":
            pt["section"] = rec.get("section", "GENERALE")
            pt["text"] = rec.get("cluster_text", rec["preview_text"])
        else:
            pt["n_passages"] = rec.get("n_passages", 0)
            pt["sections"] = rec.get("sections", [])
            pt["top_evidence"] = rec.get("top_evidence", {})
        points.append(pt)

    ref_arr = np.asarray(
        [[sk.skill_id for sk in skills].index(str(rec["dominant_skill"])) for rec in item_records],
        dtype=np.int64,
    )
    cluster_metrics = _safe_clustering_metrics(norm_mat, labels, reference_labels=ref_arr)

    g_rec = item_records[g_medoid_idx]
    global_avg_skills = {
        sk.skill_id: round(float(np.mean([rec["skill_scores"][sk.skill_id] for rec in item_records])), 4)
        for sk in skills
    }
    global_medoid_payload = {
        "id": g_rec["item_id"],
        "resume_id": g_rec["resume_id"],
        "cluster_id": int(labels[g_medoid_idx]),
        "cosine_to_global_centroid": round(g_medoid_sim, 4),
        "mean_corpus_similarity": round(g_mean_sim, 4),
        "dominant_skill": g_rec["dominant_skill"],
        "skill_scores": g_rec["skill_scores"],
        "global_avg_skill_scores": global_avg_skills,
        "preview_text": g_rec["preview_text"],
        "coords": [round(float(x), 5) for x in global_centroid_coord.tolist()],
        "top_global_representatives": [
            {
                "id": item_records[i]["item_id"],
                "resume_id": item_records[i]["resume_id"],
                "cosine_to_global_centroid": round(s, 4),
            }
            for i, s in g_top3
        ],
    }

    evr = (
        [round(float(v), 4) for v in projector.explained_variance_ratio_.tolist()]
        if projector.explained_variance_ratio_ is not None
        else None
    )

    return {
        "mode": mode,
        "model_name": model_name,
        "model_label": model_label,
        "matrix_source": matrix_source,
        "skill_vector_source": skill_vector_source,
        "projection_method": projector.method,
        "n_components": n_components,
        "explained_variance_ratio": evr,
        "fallback_reason": projector.fallback_reason,
        "n_items": len(item_records),
        "n_clusters": len(clusters_payload),
        "embedding_dim": int(norm_mat.shape[1]),
        "metrics": {
            "silhouette_cosine": cluster_metrics["silhouette_cosine"],
            "ari_vs_dominant_skill": cluster_metrics["ari"],
            "nmi_vs_dominant_skill": cluster_metrics["nmi"],
            "blind_panel_validation": blind_panel_metrics,
        },
        "skills": [
            {
                "skill_id": sk.skill_id,
                "label": SKILL_SHORT_LABELS.get(sk.skill_id, sk.preferred_label_it),
                "preferred_label_it": sk.preferred_label_it,
            }
            for sk in skills
        ],
        "global_medoid": global_medoid_payload,
        "clusters": clusters_payload,
        "points": points,
    }


def compute_cluster_analysis_from_matrices(
    *,
    passages: list[PassageRecord],
    passage_matrix: np.ndarray,
    skills: list[SkillDefinition],
    skill_matrix: np.ndarray,
    split_manifest: SplitManifest | None = None,
    mode: Literal["resumes", "evidence_passages"] = "resumes",
    n_clusters: int = 3,
    projection: Literal["pca", "umap"] = "pca",
    n_components: int = 2,
    per_skill_k: int = 90,
    random_state: int = 42,
    model_name: str = "best_small_sota",
    model_label: str = "Best Small SOTA",
    matrix_source: str = "disk_npz_cache",
    skill_vector_source: str = "sqlite_cache",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Compute original-space clustering & exact medoids directly from precomputed matrices."""
    base = Path(repo_root) if repo_root else REPO_ROOT
    norm_p = _l2_normalize_rows(passage_matrix)
    norm_q = _l2_normalize_rows(skill_matrix)
    blind_metrics = _compute_blind_panel_separation(passages, norm_p, skills, base, random_state=random_state)

    if mode == "resumes":
        resume_ids, cv_mat, meta_rows = _aggregate_resume_vectors_and_skills(
            passages, norm_p, skills, norm_q, split_manifest=split_manifest
        )
        records = []
        for rid, row in zip(resume_ids, meta_rows, strict=True):
            records.append({"item_id": rid, **row})
        return _run_cluster_core(
            items_matrix=cv_mat,
            item_records=records,
            skills=skills,
            n_clusters=n_clusters,
            projection=projection,
            n_components=n_components,
            random_state=random_state,
            mode="resumes",
            model_name=model_name,
            model_label=model_label,
            matrix_source=matrix_source,
            skill_vector_source=skill_vector_source,
            blind_panel_metrics=blind_metrics,
        )

    # Evidence passages mode: union of top-K passages per ESCO skill
    sim_mat = norm_p @ norm_q.T
    test_ids = set(split_manifest.test_resume_ids) if split_manifest else set()
    chosen_set: set[int] = set()
    cap = max(3, min(int(per_skill_k), len(passages)))
    for s_idx in range(len(skills)):
        top_ix = np.argsort(-sim_mat[:, s_idx], kind="mergesort")[:cap]
        chosen_set.update(int(i) for i in top_ix.tolist())
    chosen = sorted(chosen_set)

    records = []
    for p_idx in chosen:
        p = passages[p_idx]
        scores = {sk.skill_id: round(float(sim_mat[p_idx, s_i]), 4) for s_i, sk in enumerate(skills)}
        dom_skill = max(skills, key=lambda sk: scores[sk.skill_id]).skill_id
        records.append(
            {
                "item_id": p.passage_id,
                "resume_id": p.resume_id,
                "split": "test" if p.resume_id in test_ids else "dev",
                "section": p.section,
                "skill_scores": scores,
                "dominant_skill": dom_skill,
                "preview_text": p.text[:240],
                "cluster_text": p.text,
            }
        )
    return _run_cluster_core(
        items_matrix=norm_p[chosen],
        item_records=records,
        skills=skills,
        n_clusters=n_clusters,
        projection=projection,
        n_components=n_components,
        random_state=random_state,
        mode="evidence_passages",
        model_name=model_name,
        model_label=model_label,
        matrix_source=matrix_source,
        skill_vector_source=skill_vector_source,
        blind_panel_metrics=blind_metrics,
    )


def compute_cluster_analysis(
    *,
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    split_manifest: SplitManifest | None = None,
    model_name: str = "best_small_sota",
    mode: Literal["resumes", "evidence_passages"] = "resumes",
    n_clusters: int = 3,
    projection: Literal["pca", "umap"] = "pca",
    n_components: int = 2,
    per_skill_k: int = 90,
    random_state: int = 42,
    config: dict[str, Any] | None = None,
    cache_dir: str | Path = "data/cache",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load precomputed embeddings strictly from disk cache and compute clusters + medoids."""
    cfg = config if config is not None else load_config()
    p_mat, q_mat, p_src, q_src = load_cached_model_matrices(model_name, passages, skills, config=cfg, cache_dir=cache_dir)
    label = CACHED_MODEL_SPEC.get(model_name, {}).get("label", "TF-IDF Cosine (Lessicale, CPU)")
    return compute_cluster_analysis_from_matrices(
        passages=passages,
        passage_matrix=p_mat,
        skills=skills,
        skill_matrix=q_mat,
        split_manifest=split_manifest,
        mode=mode,
        n_clusters=n_clusters,
        projection=projection,
        n_components=n_components,
        per_skill_k=per_skill_k,
        random_state=random_state,
        model_name=model_name,
        model_label=label,
        matrix_source=p_src,
        skill_vector_source=q_src,
        repo_root=repo_root,
    )


def compare_pretrained_vs_sota_clustering(
    *,
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    split_manifest: SplitManifest | None = None,
    mode: Literal["resumes", "evidence_passages"] = "resumes",
    n_clusters: int = 3,
    config: dict[str, Any] | None = None,
    cache_dir: str | Path = "data/cache",
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Compare cached Pretrained SBERT-IT vs Fine-Tuned Best Small SOTA clustering metrics."""
    rows: list[dict[str, Any]] = []
    for mname in ("italian_biencoder", "best_small_sota"):
        try:
            res = compute_cluster_analysis(
                passages=passages,
                skills=skills,
                split_manifest=split_manifest,
                model_name=mname,
                mode=mode,
                n_clusters=n_clusters,
                projection="pca",
                n_components=2,
                config=config,
                cache_dir=cache_dir,
                repo_root=repo_root,
            )
            bp = res["metrics"].get("blind_panel_validation") or {}
            rows.append(
                {
                    "model_name": mname,
                    "label": CACHED_MODEL_SPEC[mname]["short"],
                    "full_label": res["model_label"],
                    "silhouette_cosine": res["metrics"]["silhouette_cosine"],
                    "ari_vs_dominant_skill": res["metrics"]["ari_vs_dominant_skill"],
                    "nmi_vs_dominant_skill": res["metrics"]["nmi_vs_dominant_skill"],
                    "blind_panel_n": bp.get("n_passages"),
                    "blind_panel_silhouette_cosine": bp.get("silhouette_cosine"),
                    "blind_panel_true_silhouette": bp.get("true_label_silhouette_cosine"),
                    "blind_panel_ari": bp.get("ari"),
                    "blind_panel_nmi": bp.get("nmi"),
                }
            )
        except FileNotFoundError:
            continue
    return rows


def project_uploaded_resume_into_clusters(
    *,
    filename: str,
    content: bytes,
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    split_manifest: SplitManifest | None = None,
    n_clusters: int = 3,
    top_similar: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Assign an uploaded PDF/TXT résumé to one of the 3 CV clusters using fast local TF-IDF.

    Guarantees ZERO local PyTorch inference and never persists uploaded files to disk.
    """
    uploaded_passages = parse_uploaded_resume(filename, content)
    if not uploaded_passages:
        raise ValueError("Nessun passaggio di testo estratto dal file caricato.")

    by_resume: dict[str, list[PassageRecord]] = defaultdict(list)
    for p in passages:
        by_resume[p.resume_id].append(p)
    resume_ids = sorted(by_resume.keys())
    cv_texts = ["\n\n".join(p.text for p in by_resume[rid]) for rid in resume_ids]
    uploaded_full = "\n\n".join(p.text for p in uploaded_passages)

    tfidf = TfidfVectorizer(
        tokenizer=_tokenize_clean_it,
        token_pattern=None,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=4096,
    )
    corpus_cv_mat = _l2_normalize_rows(_as_dense_float_matrix(tfidf.fit_transform(cv_texts)))
    uploaded_vec = _l2_normalize_rows(_as_dense_float_matrix(tfidf.transform([uploaded_full])))[0]
    skill_vecs = _l2_normalize_rows(
        _as_dense_float_matrix(tfidf.transform([sk.query_text("full_indicators") for sk in skills]))
    )
    up_passage_vecs = _l2_normalize_rows(
        _as_dense_float_matrix(tfidf.transform([p.text for p in uploaded_passages]))
    )

    # Align uploaded CV with the 3 TF-IDF CV clusters
    labels, centroids = spherical_kmeans_original_space(corpus_cv_mat, n_clusters=n_clusters, random_state=random_state)
    cluster_sims = centroids @ uploaded_vec
    assigned_cid = int(np.argmax(cluster_sims))
    cluster_texts: dict[int, list[str]] = defaultdict(list)
    cluster_indices: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(labels.tolist()):
        cluster_indices[cid].append(idx)
        cluster_texts[cid].append(cv_texts[idx])
    kws = extract_ctfidf_keywords(cluster_texts, top_n=6)
    m_idx, m_sim, _ = find_medoid(corpus_cv_mat, centroids[assigned_cid], cluster_indices[assigned_cid], top_n=1)

    # Top-5 similar real CVs in original cosine space
    neighbors = EmbeddingSpaceProjector.find_original_space_neighbors(uploaded_vec, corpus_cv_mat, top_k=top_similar)
    similar_cvs = [
        {
            "resume_id": resume_ids[idx],
            "cluster_id": int(labels[idx]),
            "cosine_similarity": round(sim, 4),
            "preview_text": cv_texts[idx][:220],
        }
        for idx, sim in neighbors
    ]

    # Per-skill evidence snippets inside the uploaded CV
    p_skill_sims = up_passage_vecs @ skill_vecs.T
    skill_matches: list[dict[str, Any]] = []
    for s_idx, sk in enumerate(skills):
        best_i = int(np.argmax(p_skill_sims[:, s_idx]))
        best_p = uploaded_passages[best_i]
        skill_matches.append(
            {
                "skill_id": sk.skill_id,
                "label": SKILL_SHORT_LABELS.get(sk.skill_id, sk.preferred_label_it),
                "score": round(float(p_skill_sims[best_i, s_idx]), 4),
                "section": best_p.section,
                "text": best_p.text[:320],
            }
        )

    del split_manifest
    return {
        "filename": filename,
        "n_passages_extracted": len(uploaded_passages),
        "alignment_method": "local_tfidf_cosine (zero inferenza neurale locale)",
        "assigned_cluster": {
            "cluster_id": assigned_cid,
            "label": _build_cluster_label(kws.get(assigned_cid, []), assigned_cid),
            "color": CLUSTER_PALETTE[assigned_cid % len(CLUSTER_PALETTE)],
            "keywords": kws.get(assigned_cid, []),
            "similarity_to_centroid": round(float(cluster_sims[assigned_cid]), 4),
        },
        "nearest_cluster_medoid": {
            "resume_id": resume_ids[m_idx],
            "cosine_to_cluster_centroid": round(m_sim, 4),
            "similarity_to_uploaded": round(float(np.dot(uploaded_vec, corpus_cv_mat[m_idx])), 4),
            "preview_text": cv_texts[m_idx][:260],
        },
        "all_cluster_similarities": [
            {
                "cluster_id": cid,
                "label": _build_cluster_label(kws.get(cid, []), cid),
                "similarity": round(float(cluster_sims[cid]), 4),
            }
            for cid in range(len(centroids))
        ],
        "similar_cvs": similar_cvs,
        "skill_evidence": skill_matches,
        "note": (
            f"Il tuo CV ({len(uploaded_passages)} passaggi estratti) è stato assegnato al cluster "
            f"'{_build_cluster_label(kws.get(assigned_cid, []), assigned_cid)}' usando TF-IDF locale "
            "senza salvare il file su disco."
        ),
    }


def _ensure_finite_float(value: Any) -> float | None:
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except Exception:
        return None

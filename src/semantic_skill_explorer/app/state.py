"""Pure, Streamlit-free application service layer for Semantic Skill Explorer.

Provides:
- PDF/TXT résumé ingestion and segmentation into PassageRecord(source="uploaded")
- EmbeddingSpaceProjector (2D/3D PCA & UMAP with out-of-sample .transform() and exact original-space cosine neighbors)
- Typed 6-layer NetworkX Skill Evidence Knowledge Graph with verbatim passage provenance on every edge
- Graceful loaders for processed datasets, ESCO taxonomy, human/silver annotations, and real experiment artifacts
- Model/retriever adapters bridging University Track and Research Track embeddings & retrieval
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
import pymupdf
from scipy import sparse
from sklearn.decomposition import PCA

from semantic_skill_explorer.config import REPO_ROOT, load_config, resolve_path
from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    ATSCapabilityReport,
    EvidenceScore,
    ExperimentRecord,
    PassageRecord,
    QAExample,
    QAResult,
    ResumeRecord,
    SkillDefinition,
    SplitManifest,
    TrainingRunSummary,
)

SUPPORTED_UPLOAD_EXTENSIONS = {".pdf", ".txt"}

GRAPH_NODE_TYPES: tuple[str, ...] = (
    "resume",
    "passage",
    "candidate_evidence",
    "behavioral_indicator",
    "psychological_construct",
    "esco_skill",
)

NODE_LAYER_MAP: dict[str, int] = {
    "resume": 0,
    "passage": 1,
    "candidate_evidence": 2,
    "behavioral_indicator": 3,
    "psychological_construct": 4,
    "esco_skill": 5,
}

EMBEDDING_MODELS_BY_TRACK: dict[str, list[str]] = {
    "university": ["tfidf_cosine", "word2vec_cbow", "word2vec_skipgram"],
    "research": ["best_small_sota", "italian_biencoder", "multilingual_biencoder", "mlx_embedding"],
}

RETRIEVAL_METHODS_BY_FAMILY: dict[str, list[str]] = {
    "lexical": ["exact_keyword", "tfidf_cosine", "bm25"],
    "semantic": ["best_small_sota", "italian_biencoder", "multilingual_biencoder", "mlx_embedding"],
    "hybrid": ["hybrid_rrf", "hybrid_rrf_rerank"],
}

MODEL_DISPLAY_LABELS: dict[str, str] = {
    "best_small_sota": "Best Small SOTA (Fine-Tuned, Colab Cache)",
    "exact_keyword": "Exact Keyword (Baseline Lessicale)",
    "tfidf_cosine": "TF-IDF Cosine (Baseline Lessicale)",
    "word2vec_cbow": "Word2Vec CBOW (Corso LC)",
    "word2vec_skipgram": "Word2Vec Skip-gram (Corso LC)",
    "bm25": "BM25 Okapi (Retrieval Lessicale)",
    "italian_biencoder": "SBERT-IT Pretrained (Dense IT)",
    "multilingual_biencoder": "MiniLM Multilingual (Dense)",
    "finetuned_italian_biencoder": "Fine-Tuned IT BERT (110M)",
    "hybrid_rrf": "Hybrid RRF (BM25 + Dense)",
    "hybrid_rrf_rerank": "Hybrid RRF + Cross-Encoder Rerank",
    "mlx_embedding": "MLX E5-Small (Apple Silicon)",
}


# ---------------------------------------------------------------------------
# PDF / TXT Upload & Segmentation
# ---------------------------------------------------------------------------


def _sanitize_identifier(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_").lower()
    return cleaned[:40] or "resume"


def _basic_normalize_italian(text: str) -> str:
    try:
        from semantic_skill_explorer.data.preprocessing import normalize_italian_text

        return str(normalize_italian_text(text))
    except Exception:
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        return normalized


def _fallback_segment_resume(
    text: str,
    resume_id: str,
    group_id: str,
    source: Literal["jobresqa", "uploaded", "synthetic"] = "uploaded",
) -> list[PassageRecord]:
    """Fallback paragraph/section-aware segmenter if Agent 1 preprocessing is unavailable."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    section_pattern = re.compile(
        r"^(esperienz[ae]|formazione|istruzione|competenze|skill|profilo|sommario|"
        r"lingue|certificazioni|progetti|obiettivi|interessi|pubblicazioni)\b[:\s-]*$",
        flags=re.IGNORECASE,
    )
    current_section = "GENERALE"
    blocks: list[tuple[str, str, int, int]] = []
    cursor = 0
    for raw_block in re.split(r"\n{2,}", cleaned):
        block = raw_block.strip()
        if not block:
            continue
        start = cleaned.find(block, cursor)
        if start < 0:
            start = cursor
        end = start + len(block)
        cursor = end

        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if len(lines) == 1 and section_pattern.match(lines[0]):
            current_section = lines[0].rstrip(":").upper()
            continue
        if len(lines) > 1 and section_pattern.match(lines[0]):
            current_section = lines[0].rstrip(":").upper()
            body = "\n".join(lines[1:]).strip()
            if body:
                blocks.append((current_section, body, start, end))
            continue
        blocks.append((current_section, block, start, end))

    if not blocks:
        blocks = [("GENERALE", cleaned, 0, len(cleaned))]

    passages: list[PassageRecord] = []
    for idx, (section, block_text, start, end) in enumerate(blocks):
        words = block_text.split()
        passages.append(
            PassageRecord(
                passage_id=f"{resume_id}_p{idx:03d}",
                resume_id=resume_id,
                group_id=group_id,
                section=section,
                passage_index=idx,
                text=block_text,
                normalized_text=_basic_normalize_italian(block_text),
                char_start=start,
                char_end=end,
                word_count=len(words),
                source=source,
            )
        )
    return passages


def _call_segment_resume(text: str, resume_id: str, group_id: str) -> list[PassageRecord]:
    """Call semantic_skill_explorer.data.preprocessing.segment_resume cleanly regardless of signature."""
    try:
        from semantic_skill_explorer.data.preprocessing import segment_resume
    except Exception:
        return _fallback_segment_resume(text, resume_id=resume_id, group_id=group_id, source="uploaded")

    sig = inspect.signature(segment_resume)
    params = list(sig.parameters.values())
    param_names = [p.name for p in params]

    # Build kwargs matching the exact public contract implemented by Agent 1
    kwargs: dict[str, Any] = {}
    if "resume" in param_names and "text" not in param_names:
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        rec = ResumeRecord(
            resume_id=resume_id,
            text=text,
            text_sha256=sha,
            char_count=len(text),
            word_count=len(text.split()),
            group_id=group_id,
        )
        kwargs["resume"] = rec
        if "source" in param_names:
            kwargs["source"] = "uploaded"
    else:
        if "resume_id" in param_names:
            kwargs["resume_id"] = resume_id
        if "text" in param_names:
            kwargs["text"] = text
        elif "resume_text" in param_names:
            kwargs["resume_text"] = text
        if "group_id" in param_names:
            kwargs["group_id"] = group_id
        if "source" in param_names:
            kwargs["source"] = "uploaded"

    try:
        raw_passages = segment_resume(**kwargs) if kwargs else segment_resume(resume_id, text)
    except TypeError:
        raw_passages = _fallback_segment_resume(text, resume_id=resume_id, group_id=group_id, source="uploaded")

    normalized_passages: list[PassageRecord] = []
    for idx, item in enumerate(raw_passages or []):
        if isinstance(item, PassageRecord):
            normalized_passages.append(item.model_copy(update={"source": "uploaded"}))
        elif isinstance(item, dict):
            payload = dict(item)
            payload["source"] = "uploaded"
            payload.setdefault("passage_id", f"{resume_id}_p{idx:03d}")
            payload.setdefault("resume_id", resume_id)
            payload.setdefault("group_id", group_id)
            normalized_passages.append(PassageRecord.model_validate(payload))

    if not normalized_passages and text.strip():
        normalized_passages = _fallback_segment_resume(text, resume_id=resume_id, group_id=group_id, source="uploaded")
    return normalized_passages


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract clean UTF-8 text from PDF bytes via PyMuPDF, raising ValueError on empty/corrupt files."""
    if not isinstance(pdf_bytes, (bytes, bytearray)) or len(pdf_bytes) == 0:
        raise ValueError("PDF payload is empty. Please upload a non-empty PDF file.")

    try:
        doc = pymupdf.open(stream=bytes(pdf_bytes), filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not parse PDF document (corrupt or invalid PDF): {exc}") from exc

    try:
        if doc.page_count == 0:
            raise ValueError("PDF document has zero pages.")
        pages_text: list[str] = []
        for page in doc:
            extracted = (page.get_text("text") or "").strip()
            if extracted:
                pages_text.append(extracted)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Error while reading text from PDF pages: {exc}") from exc
    finally:
        doc.close()

    combined = "\n\n".join(pages_text).strip()
    if not combined:
        raise ValueError(
            "No extractable text found in PDF. Scanned image-only PDFs require OCR before upload."
        )
    return combined


def extract_text_from_upload(filename: str, content: bytes) -> str:
    """Extract résumé text from uploaded `.pdf` or `.txt` bytes; reject unsupported formats cleanly."""
    if not filename or not filename.strip():
        raise ValueError("Filename must be provided for uploaded résumé.")
    if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        raise ValueError(
            f"Unsupported file format '{ext or '<none>'}' for '{filename}'. Supported formats: {supported}."
        )

    if ext == ".pdf":
        return extract_text_from_pdf_bytes(bytes(content))

    # Handle .txt uploads gracefully across UTF-8 (with optional BOM) and Italian Latin-1 fallback
    raw_bytes = bytes(content)
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Could not decode text file '{filename}' as UTF-8 or CP1252.") from exc

    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"Uploaded text file '{filename}' contains only whitespace.")
    return cleaned


def parse_uploaded_resume(
    filename: str,
    content: bytes,
    resume_id: str | None = None,
) -> list[PassageRecord]:
    """Extract text from an uploaded PDF/TXT résumé and segment it into PassageRecord(source='uploaded')."""
    text = extract_text_from_upload(filename, content)
    digest = hashlib.sha256(content).hexdigest()[:8]
    stem = _sanitize_identifier(Path(filename).stem)
    resolved_resume_id = resume_id or f"uploaded_{stem}_{digest}"
    group_id = f"uploaded_group_{resolved_resume_id}"
    return _call_segment_resume(text=text, resume_id=resolved_resume_id, group_id=group_id)


# ---------------------------------------------------------------------------
# Embedding Space Projection & Original-Space Neighbor Search
# ---------------------------------------------------------------------------


def _as_dense_float_matrix(arr: Any) -> np.ndarray:
    """Convert dense/sparse array-like input into a finite 2D float64 NumPy matrix."""
    if sparse.issparse(arr):
        dense = arr.toarray()
    else:
        dense = np.asarray(arr)
    if dense.ndim == 1:
        dense = dense.reshape(1, -1)
    if dense.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {dense.shape}.")
    mat = dense.astype(np.float64, copy=False)
    if not np.all(np.isfinite(mat)):
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return mat


def _cosine_similarity_row(query_vec: np.ndarray, corpus_vectors: np.ndarray) -> np.ndarray:
    """Compute exact cosine similarity between a single vector and a corpus matrix in original space."""
    q = _as_dense_float_matrix(query_vec)
    c = _as_dense_float_matrix(corpus_vectors)
    if q.shape[0] != 1:
        raise ValueError(f"query_vec must represent a single vector, got shape {q.shape}.")
    if c.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    if q.shape[1] != c.shape[1]:
        raise ValueError(
            f"Dimension mismatch between query_vec ({q.shape[1]}) and corpus_vectors ({c.shape[1]})."
        )

    try:
        from semantic_skill_explorer.models.base import cosine_similarity_matrix

        sims = np.asarray(cosine_similarity_matrix(q, c), dtype=np.float64).reshape(-1)
        if np.all(np.isfinite(sims)):
            return sims
    except Exception:
        pass

    q_norm = np.linalg.norm(q, axis=1, keepdims=True)
    c_norm = np.linalg.norm(c, axis=1, keepdims=True)
    denom = q_norm * c_norm.T
    dots = q @ c.T
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(denom > 1e-12, dots / denom, 0.0)
    return sims.reshape(-1)


class EmbeddingSpaceProjector:
    """Fits 2D/3D PCA or UMAP on corpus embeddings and projects new vectors into the same space."""

    def __init__(self) -> None:
        self.method: Literal["pca", "umap"] = "pca"
        self.requested_method: Literal["pca", "umap"] = "pca"
        self.n_components: int = 2
        self.random_state: int = 42
        self.is_fitted: bool = False
        self.input_dim: int | None = None
        self.fallback_reason: str | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.fitted_coords_: np.ndarray | None = None
        self._model: Any = None
        self._effective_components: int = 2

    def _pad_coords(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim == 1:
            coords = coords.reshape(1, -1)
        if coords.shape[1] < self.n_components:
            pad_width = self.n_components - coords.shape[1]
            coords = np.hstack([coords, np.zeros((coords.shape[0], pad_width), dtype=np.float64)])
        return coords[:, : self.n_components]

    def fit(
        self,
        embeddings: np.ndarray,
        method: Literal["pca", "umap"] = "pca",
        n_components: int = 2,
        random_state: int = 42,
    ) -> EmbeddingSpaceProjector:
        """Fit PCA or UMAP (with automatic PCA fallback on too few points) on an embedding matrix."""
        if method not in ("pca", "umap"):
            raise ValueError(f"Unsupported projection method '{method}'. Expected 'pca' or 'umap'.")
        if n_components not in (2, 3):
            raise ValueError(f"n_components must be 2 or 3, got {n_components}.")

        matrix = _as_dense_float_matrix(embeddings)
        n_samples, n_features = matrix.shape
        if n_samples < 2:
            raise ValueError(f"Need at least 2 embedding vectors to fit projector, got {n_samples}.")
        if n_features < 1:
            raise ValueError("Embedding vectors must have at least 1 feature.")

        self.requested_method = method
        self.n_components = n_components
        self.random_state = random_state
        self.input_dim = n_features
        self.fallback_reason = None
        self.explained_variance_ratio_ = None

        min_umap_points = max(6, n_components + 3)
        use_umap = method == "umap"

        if use_umap and n_samples < min_umap_points:
            self.fallback_reason = (
                f"UMAP requires at least {min_umap_points} points for {n_components}D projection "
                f"(received {n_samples}); safely fell back to PCA."
            )
            use_umap = False

        if use_umap:
            try:
                import umap  # type: ignore

                norms = np.linalg.norm(matrix, axis=1)
                metric = "cosine" if bool(np.all(norms > 1e-12)) else "euclidean"
                n_neighbors = max(2, min(15, n_samples - 1))
                reducer = umap.UMAP(
                    n_components=n_components,
                    n_neighbors=n_neighbors,
                    min_dist=0.1,
                    metric=metric,
                    random_state=random_state,
                    n_jobs=1,
                    init="spectral" if n_samples > n_components + 2 else "random",
                )
                coords = reducer.fit_transform(matrix)
                if not np.all(np.isfinite(coords)):
                    raise ValueError("UMAP produced non-finite coordinates.")
                self._model = reducer
                self.method = "umap"
                self._effective_components = n_components
                self.fitted_coords_ = self._pad_coords(coords)
                self.is_fitted = True
                return self
            except Exception as exc:
                self.fallback_reason = f"UMAP fitting fell back to PCA ({exc})."

        effective_k = min(n_components, n_samples, n_features)
        pca = PCA(n_components=effective_k, random_state=random_state)
        coords = pca.fit_transform(matrix)
        self._model = pca
        self.method = "pca"
        self._effective_components = effective_k
        self.explained_variance_ratio_ = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
        self.fitted_coords_ = self._pad_coords(coords)
        self.is_fitted = True
        return self

    def fit_transform(
        self,
        embeddings: np.ndarray,
        method: Literal["pca", "umap"] = "pca",
        n_components: int = 2,
        random_state: int = 42,
    ) -> np.ndarray:
        """Fit projector and return projected coordinates of shape (N, n_components)."""
        self.fit(embeddings=embeddings, method=method, n_components=n_components, random_state=random_state)
        assert self.fitted_coords_ is not None
        return self.fitted_coords_.copy()

    def transform(self, new_embeddings: np.ndarray) -> np.ndarray:
        """Project new résumé passage or query vectors into the ALREADY-FITTED PCA or UMAP space."""
        if not self.is_fitted or self._model is None:
            raise RuntimeError("EmbeddingSpaceProjector must be fitted before calling transform().")

        matrix = _as_dense_float_matrix(new_embeddings)
        if matrix.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected embeddings with dimension {self.input_dim}, got {matrix.shape[1]}."
            )
        coords = self._model.transform(matrix)
        coords = self._pad_coords(coords)
        if not np.all(np.isfinite(coords)):
            coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
        return coords

    @staticmethod
    def find_original_space_neighbors(
        query_vec: np.ndarray,
        corpus_vectors: np.ndarray,
        top_k: int = 8,
    ) -> list[tuple[int, float]]:
        """Compute exact cosine similarity neighbors strictly in the ORIGINAL vector space."""
        if top_k <= 0:
            return []
        sims = _cosine_similarity_row(query_vec, corpus_vectors)
        if sims.size == 0:
            return []
        k = min(top_k, int(sims.size))
        # Stable descending sort by score, then ascending index for determinism
        order = sorted(range(int(sims.size)), key=lambda idx: (-float(sims[idx]), idx))
        return [(idx, float(sims[idx])) for idx in order[:k]]


find_original_space_neighbors = EmbeddingSpaceProjector.find_original_space_neighbors


# ---------------------------------------------------------------------------
# Skill Evidence Knowledge Graph
# ---------------------------------------------------------------------------


def _select_behavioral_indicators(
    passage: PassageRecord,
    skill: SkillDefinition,
    matched_terms: list[str],
) -> list[tuple[str, str, str]]:
    """Return list of (indicator_id, indicator_label, indicator_description) for a skill-passage pair."""
    if not skill.behavioral_indicators:
        return [
            (
                f"{skill.skill_id}_ind_default",
                f"Indicatore: {skill.preferred_label_it}",
                skill.custom_psychological_definition_it or skill.esco_description_it,
            )
        ]

    haystack = f"{passage.text.lower()} {passage.normalized_text.lower()}"
    matched_term_set = {t.lower().strip() for t in matched_terms if t.strip()}
    scored_indicators: list[tuple[int, int, Any]] = []

    for idx, ind in enumerate(skill.behavioral_indicators):
        hits = 0
        for cue in ind.cue_phrases_it:
            cue_l = cue.lower().strip()
            if cue_l and (cue_l in haystack or cue_l in matched_term_set):
                hits += 2
        for token in re.findall(r"[a-zàèéìòù]{4,}", ind.label.lower()):
            if token in haystack:
                hits += 1
        if hits > 0:
            scored_indicators.append((hits, -idx, ind))

    if scored_indicators:
        scored_indicators.sort(reverse=True)
        chosen = [item[2] for item in scored_indicators[:2]]
    else:
        # Semantic evidence may be implicit without literal cue phrase matches; attach primary indicator
        chosen = [skill.behavioral_indicators[0]]

    return [(ind.indicator_id, ind.label, ind.description) for ind in chosen]


def _add_provenance_edge(
    graph: nx.DiGraph,
    src: str,
    dst: str,
    *,
    relation: str,
    supporting_passage_id: str,
    supporting_text: str,
    score: float,
    model_name: str,
    resume_id: str,
    section: str,
    skill_id: str,
    matched_terms: list[str],
) -> None:
    """Add or update a directed edge carrying full supporting passage provenance."""
    evidence_entry = {
        "supporting_passage_id": supporting_passage_id,
        "supporting_text": supporting_text,
        "score": float(score),
        "model_name": model_name,
        "resume_id": resume_id,
        "section": section,
        "skill_id": skill_id,
        "matched_terms": list(matched_terms),
    }

    if graph.has_edge(src, dst):
        edge_data = graph[src][dst]
        existing_records: list[dict[str, Any]] = edge_data.setdefault("supporting_records", [])
        seen_ids = {r["supporting_passage_id"] for r in existing_records}
        if supporting_passage_id not in seen_ids:
            existing_records.append(evidence_entry)
        # Keep highest-scoring passage as primary directly exposed provenance
        if float(score) > float(edge_data.get("score", -1.0)):
            edge_data["supporting_passage_id"] = supporting_passage_id
            edge_data["supporting_text"] = supporting_text
            edge_data["score"] = float(score)
            edge_data["model_name"] = model_name
            edge_data["resume_id"] = resume_id
            edge_data["section"] = section
            edge_data["skill_id"] = skill_id
            edge_data["matched_terms"] = list(matched_terms)
    else:
        graph.add_edge(
            src,
            dst,
            relation=relation,
            supporting_passage_id=supporting_passage_id,
            supporting_text=supporting_text,
            score=float(score),
            model_name=model_name,
            resume_id=resume_id,
            section=section,
            skill_id=skill_id,
            matched_terms=list(matched_terms),
            supporting_records=[evidence_entry],
        )


def build_skill_evidence_graph(
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    predictions: list[EvidenceScore],
    min_score: float = 0.2,
    max_resumes: int = 15,
) -> nx.DiGraph:
    """Build a 6-layer directed Skill Evidence Knowledge Graph with full passage provenance.

    Chain of typed nodes:
      resume -> passage -> candidate_evidence -> behavioral_indicator -> psychological_construct -> esco_skill

    Every edge stores:
      supporting_passage_id, supporting_text, score, model_name, relation (plus supporting_records).
    """
    graph = nx.DiGraph()
    passage_by_id = {p.passage_id: p for p in passages}
    skill_by_id = {s.skill_id: s for s in skills}

    valid_preds = [
        pred
        for pred in predictions
        if pred.skill_id in skill_by_id
        and pred.passage_id in passage_by_id
        and float(pred.score) >= float(min_score)
    ]
    if not valid_preds or max_resumes <= 0:
        return graph

    # Rank resumes by peak score so the most informative evidence chains appear first
    resume_peak_score: dict[str, float] = {}
    for pred in valid_preds:
        rid = passage_by_id[pred.passage_id].resume_id
        if float(pred.score) > resume_peak_score.get(rid, -1e9):
            resume_peak_score[rid] = float(pred.score)

    selected_resumes = {
        rid
        for rid, _ in sorted(resume_peak_score.items(), key=lambda item: (-item[1], item[0]))[
            :max_resumes
        ]
    }

    filtered_preds = sorted(
        [p for p in valid_preds if passage_by_id[p.passage_id].resume_id in selected_resumes],
        key=lambda p: (-float(p.score), p.passage_id, p.skill_id or ""),
    )

    for pred in filtered_preds:
        passage = passage_by_id[pred.passage_id]
        assert pred.skill_id is not None
        skill = skill_by_id[pred.skill_id]
        score = float(pred.score)

        resume_node = f"resume::{passage.resume_id}"
        passage_node = f"passage::{passage.passage_id}"
        evidence_node = f"evidence::{passage.passage_id}::{skill.skill_id}"
        construct_slug = _sanitize_identifier(skill.psychological_construct or skill.skill_id)
        construct_node = f"construct::{construct_slug}"
        skill_node = f"skill::{skill.skill_id}"

        snippet = (pred.text_snippet or passage.text).strip()
        short_snippet = snippet[:110] + ("…" if len(snippet) > 110 else "")

        if not graph.has_node(resume_node):
            graph.add_node(
                resume_node,
                node_type="resume",
                layer=NODE_LAYER_MAP["resume"],
                label=f"CV {passage.resume_id}",
                resume_id=passage.resume_id,
                source=passage.source,
            )

        if not graph.has_node(passage_node):
            graph.add_node(
                passage_node,
                node_type="passage",
                layer=NODE_LAYER_MAP["passage"],
                label=f"{passage.passage_id} [{passage.section}]",
                passage_id=passage.passage_id,
                resume_id=passage.resume_id,
                section=passage.section,
                text=passage.text,
            )

        graph.add_node(
            evidence_node,
            node_type="candidate_evidence",
            layer=NODE_LAYER_MAP["candidate_evidence"],
            label=f"Evidence ({score:.2f}): {short_snippet}",
            supporting_passage_id=passage.passage_id,
            supporting_text=passage.text,
            score=score,
            model_name=pred.model_name,
            matched_terms=list(pred.matched_terms),
            skill_id=skill.skill_id,
            resume_id=passage.resume_id,
            section=passage.section,
        )

        if not graph.has_node(construct_node):
            graph.add_node(
                construct_node,
                node_type="psychological_construct",
                layer=NODE_LAYER_MAP["psychological_construct"],
                label=skill.psychological_construct,
                definition=skill.custom_psychological_definition_it,
            )

        if not graph.has_node(skill_node):
            graph.add_node(
                skill_node,
                node_type="esco_skill",
                layer=NODE_LAYER_MAP["esco_skill"],
                label=skill.preferred_label_it,
                label_en=skill.preferred_label_en,
                skill_id=skill.skill_id,
                esco_uri=skill.esco_uri,
                esco_description=skill.esco_description_it,
                validated_by_researcher=skill.validated_by_researcher,
            )

        edge_meta = dict(
            supporting_passage_id=passage.passage_id,
            supporting_text=passage.text,
            score=score,
            model_name=pred.model_name,
            resume_id=passage.resume_id,
            section=passage.section,
            skill_id=skill.skill_id,
            matched_terms=list(pred.matched_terms),
        )

        _add_provenance_edge(
            graph,
            resume_node,
            passage_node,
            relation="contains_passage",
            **edge_meta,
        )
        _add_provenance_edge(
            graph,
            passage_node,
            evidence_node,
            relation="exhibits_evidence",
            **edge_meta,
        )

        indicators = _select_behavioral_indicators(passage, skill, pred.matched_terms)
        for ind_id, ind_label, ind_desc in indicators:
            indicator_node = f"indicator::{skill.skill_id}::{ind_id}"
            if not graph.has_node(indicator_node):
                graph.add_node(
                    indicator_node,
                    node_type="behavioral_indicator",
                    layer=NODE_LAYER_MAP["behavioral_indicator"],
                    label=ind_label,
                    indicator_id=ind_id,
                    description=ind_desc,
                    skill_id=skill.skill_id,
                )
            _add_provenance_edge(
                graph,
                evidence_node,
                indicator_node,
                relation="manifests_indicator",
                **edge_meta,
            )
            _add_provenance_edge(
                graph,
                indicator_node,
                construct_node,
                relation="operationalizes_construct",
                **edge_meta,
            )

        _add_provenance_edge(
            graph,
            construct_node,
            skill_node,
            relation="maps_to_esco_skill",
            **edge_meta,
        )

    return graph


def graph_summary(graph: nx.DiGraph) -> dict[str, Any]:
    """Summarize node counts by type and total edge count."""
    counts = {ntype: 0 for ntype in GRAPH_NODE_TYPES}
    for _, attrs in graph.nodes(data=True):
        ntype = attrs.get("node_type")
        if ntype in counts:
            counts[ntype] += 1
    return {
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "node_counts_by_type": counts,
    }


def graph_edge_records(graph: nx.DiGraph) -> list[dict[str, Any]]:
    """Return structured, UI-ready edge records with full passage provenance."""
    records: list[dict[str, Any]] = []
    for src, dst, attrs in graph.edges(data=True):
        src_attrs = graph.nodes[src]
        dst_attrs = graph.nodes[dst]
        records.append(
            {
                "edge_id": f"{src} -> {dst}",
                "source_id": src,
                "source_label": src_attrs.get("label", src),
                "source_type": src_attrs.get("node_type", ""),
                "target_id": dst,
                "target_label": dst_attrs.get("label", dst),
                "target_type": dst_attrs.get("node_type", ""),
                "relation": attrs.get("relation", ""),
                "score": float(attrs.get("score", 0.0)),
                "model_name": attrs.get("model_name", ""),
                "supporting_passage_id": attrs.get("supporting_passage_id", ""),
                "supporting_text": attrs.get("supporting_text", ""),
                "resume_id": attrs.get("resume_id", ""),
                "section": attrs.get("section", ""),
                "skill_id": attrs.get("skill_id", ""),
                "matched_terms": attrs.get("matched_terms", []),
                "supporting_records": attrs.get("supporting_records", []),
            }
        )
    records.sort(key=lambda r: (-r["score"], r["source_type"], r["edge_id"]))
    return records


# ---------------------------------------------------------------------------
# Graceful Data & Experiment Artifact Loaders (NEVER fabricate metrics)
# ---------------------------------------------------------------------------


def _read_json_if_exists(path: Path) -> Any | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _parse_model_list(raw: Any, model_cls: type) -> list[Any]:
    if not isinstance(raw, list):
        return []
    parsed: list[Any] = []
    for item in raw:
        try:
            parsed.append(model_cls.model_validate(item))
        except Exception:
            continue
    return parsed


def _safe_load_taxonomy(taxonomy_path: Path) -> list[SkillDefinition]:
    if not taxonomy_path.exists():
        return []
    try:
        from semantic_skill_explorer.data.taxonomy import load_taxonomy

        return list(load_taxonomy(taxonomy_path))
    except Exception:
        raw = _read_json_if_exists(taxonomy_path)
        if isinstance(raw, dict) and "skills" in raw:
            raw = raw["skills"]
        return _parse_model_list(raw, SkillDefinition)


def _safe_load_annotations(csv_path: Path) -> list[AnnotationRecord]:
    if not csv_path.exists():
        return []
    try:
        from semantic_skill_explorer.data.annotations import load_annotations_csv

        return list(load_annotations_csv(csv_path))
    except Exception:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            return []
        records: list[AnnotationRecord] = []
        for row in df.fillna("").to_dict(orient="records"):
            try:
                records.append(AnnotationRecord.model_validate(row))
            except Exception:
                continue
        return records


def load_processed_data(
    config_path: str | Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Gracefully load processed dataset, ESCO taxonomy, and gold/silver annotations."""
    base = Path(repo_root) if repo_root else REPO_ROOT
    cfg = load_config(config_path) if config_path else load_config(base / "configs" / "default.yaml")
    dataset_cfg = cfg.get("dataset", {})
    taxonomy_cfg = cfg.get("taxonomy", {})

    processed_dir = resolve_path(dataset_cfg.get("processed_dir", "data/processed"), base=base)
    annotations_dir = resolve_path(dataset_cfg.get("annotations_dir", "data/annotations"), base=base)
    taxonomy_path = resolve_path(taxonomy_cfg.get("path", "configs/esco_taxonomy_it.json"), base=base)

    resumes_raw = _read_json_if_exists(processed_dir / "resumes.json")
    passages_raw = _read_json_if_exists(processed_dir / "passages.json")
    qa_raw = _read_json_if_exists(processed_dir / "qa_examples.json")
    split_raw = _read_json_if_exists(processed_dir / "splits.json") or _read_json_if_exists(
        processed_dir / "split_manifest.json"
    )
    stats_raw = _read_json_if_exists(processed_dir / "dataset_stats.json")

    resumes = _parse_model_list(resumes_raw, ResumeRecord)
    passages = _parse_model_list(passages_raw, PassageRecord)
    qa_examples = _parse_model_list(qa_raw, QAExample)

    split_manifest: SplitManifest | None = None
    if isinstance(split_raw, dict):
        try:
            split_manifest = SplitManifest.model_validate(split_raw)
        except Exception:
            split_manifest = None

    skills = _safe_load_taxonomy(taxonomy_path)

    gold_path = annotations_dir / "human_gold_annotations.csv"
    silver_path = annotations_dir / "silver_labels.csv"
    gold_raw_records = _safe_load_annotations(gold_path)
    silver_raw_records = _safe_load_annotations(silver_path)

    all_annotations = [*gold_raw_records, *silver_raw_records]
    try:
        from semantic_skill_explorer.data.annotations import split_gold_and_silver

        human_gold, silver_weak = split_gold_and_silver(all_annotations)
    except Exception:
        human_gold = [a for a in all_annotations if a.label_source == "human_gold"]
        silver_weak = [a for a in all_annotations if a.label_source == "silver_weak"]

    availability = {
        "resumes": len(resumes) > 0,
        "passages": len(passages) > 0,
        "qa_examples": len(qa_examples) > 0,
        "split_manifest": split_manifest is not None,
        "taxonomy": len(skills) > 0,
        "human_gold": len(human_gold) > 0,
        "silver_labels": len(silver_weak) > 0,
    }

    missing_notices: list[str] = []
    if not availability["passages"] or not availability["resumes"]:
        missing_notices.append(
            "Processed JobResQA dataset not found in `data/processed/`. Run `make data` (`scripts/prepare_dataset.py`)."
        )
    if not availability["taxonomy"]:
        missing_notices.append(
            f"Italian ESCO taxonomy not found at `{taxonomy_path}`."
        )
    if not availability["human_gold"]:
        missing_notices.append(
            "No human gold annotations recorded yet in `data/annotations/human_gold_annotations.csv`. "
            "Use the Annotation Studio to create independent human gold labels."
        )

    priority_queue_path = annotations_dir / "human_priority_review_queue.csv"
    priority_review_queue: list[dict[str, Any]] = []
    if priority_queue_path.exists():
        try:
            priority_review_queue = pd.read_csv(priority_queue_path, dtype=str).fillna("").to_dict(orient="records")
        except Exception:
            priority_review_queue = []

    return {
        "config": cfg,
        "resumes": resumes,
        "passages": passages,
        "qa_examples": qa_examples,
        "split_manifest": split_manifest,
        "dataset_stats": stats_raw if isinstance(stats_raw, dict) else {},
        "skills": skills,
        "human_gold_annotations": human_gold,
        "silver_annotations": silver_weak,
        "priority_review_queue": priority_review_queue,
        "availability": availability,
        "missing_notices": missing_notices,
        "paths": {
            "processed_dir": processed_dir,
            "annotations_dir": annotations_dir,
            "taxonomy_path": taxonomy_path,
            "gold_annotations_path": gold_path,
            "silver_annotations_path": silver_path,
            "priority_queue_path": priority_queue_path,
        },
    }


def _try_parse_experiment_records(payload: Any) -> list[ExperimentRecord]:
    records: list[ExperimentRecord] = []
    candidates: list[Any] = []
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict):
        if "experiment_id" in payload and "metrics" in payload:
            candidates = [payload]
        else:
            for key in ("records", "experiments", "results", "items"):
                if isinstance(payload.get(key), list):
                    candidates.extend(payload[key])
    for item in candidates:
        if isinstance(item, dict) and "experiment_id" in item and "metrics" in item:
            try:
                records.append(ExperimentRecord.model_validate(item))
            except Exception:
                continue
    return records


def _try_parse_training_runs(payload: Any) -> list[TrainingRunSummary]:
    runs: list[TrainingRunSummary] = []
    candidates: list[Any] = []
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict):
        if "run_id" in payload and "epochs_completed" in payload:
            candidates.append(payload)
        for key in ("smoke_test_run", "full_run", "training_run"):
            if isinstance(payload.get(key), dict):
                candidates.append(payload[key])
        for key in ("runs", "training_runs", "summaries"):
            if isinstance(payload.get(key), list):
                candidates.extend(payload[key])
    for item in candidates:
        if isinstance(item, dict) and "run_id" in item and "epochs_completed" in item:
            try:
                runs.append(TrainingRunSummary.model_validate(item))
            except Exception:
                continue
    return runs


def _try_parse_ats_reports(payload: Any) -> list[ATSCapabilityReport]:
    reports: list[ATSCapabilityReport] = []
    candidates: list[Any] = []
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict):
        if "ats_name" in payload and "api_available" in payload:
            candidates = [payload]
        else:
            if isinstance(payload.get("details"), list):
                for entry in payload["details"]:
                    if isinstance(entry, dict) and isinstance(entry.get("capability"), dict):
                        candidates.append(entry["capability"])
            if not candidates:
                for key in ("reports", "ats_reports", "capabilities", "systems", "summary"):
                    if isinstance(payload.get(key), list):
                        candidates.extend(payload[key])
    for item in candidates:
        if isinstance(item, dict) and "ats_name" in item and "api_available" in item:
            try:
                reports.append(ATSCapabilityReport.model_validate(item))
            except Exception:
                continue
    return reports


def load_experiment_artifacts(
    config_path: str | Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load ONLY real executed experiment artifacts from `results/experiments/`.

    Never fabricates metrics or scores; missing artifacts are explicitly surfaced as empty/pending.
    """
    base = Path(repo_root) if repo_root else REPO_ROOT
    cfg = load_config(config_path) if config_path else load_config(base / "configs" / "default.yaml")
    results_dir = resolve_path(
        cfg.get("evaluation", {}).get("results_dir", "results/experiments"), base=base
    )

    experiment_by_id: dict[str, ExperimentRecord] = {}
    training_by_id: dict[str, TrainingRunSummary] = {}
    ats_by_name: dict[str, ATSCapabilityReport] = {}
    ablation_rows_by_key: dict[str, dict[str, Any]] = {}
    ablation_rows_unnamed: list[dict[str, Any]] = []
    confusion_matrices: dict[str, Any] = {}
    calibration_report: dict[str, Any] = {}
    panel_agreement_report: dict[str, Any] = {}
    blind_panel_benchmark: dict[str, Any] = {}
    sota_head_to_head: dict[str, Any] = {}
    sota_training_summaries: dict[str, Any] = {}
    best_small_sota_manifest: dict[str, Any] = {}
    gated_attention_mil: dict[str, Any] = {}
    gated_ensemble_blind: dict[str, Any] = {}
    zero_shot_nli: dict[str, Any] = {}
    local_llm_qa: dict[str, Any] = {}
    local_llm_qa_modes: dict[str, Any] = {}
    ats_lexical_gap: dict[str, Any] = {}
    qa_outputs: list[QAResult] = []
    evidence_predictions: list[EvidenceScore] = []
    sota_evidence_predictions: list[EvidenceScore] = []
    tables: dict[str, pd.DataFrame] = {}
    discovered_files: list[str] = []

    def _add_ablation_row(row: dict[str, Any]) -> None:
        key = str(row.get("ablation_id") or row.get("experiment_id") or "").strip()
        if key:
            # Prefer richer JSON row over CSV if already present
            if key not in ablation_rows_by_key:
                ablation_rows_by_key[key] = row
        else:
            ablation_rows_unnamed.append(row)

    if results_dir.exists() and results_dir.is_dir():
        # Process JSON files before CSV so richer JSON schemas take precedence on deduplication
        ordered_paths = sorted(
            results_dir.glob("*"),
            key=lambda p: (0 if p.suffix.lower() == ".json" else 1, p.name),
        )
        for path in ordered_paths:
            if not path.is_file():
                continue
            discovered_files.append(path.name)
            suffix = path.suffix.lower()

            if suffix == ".csv":
                try:
                    df = pd.read_csv(path)
                    tables[path.name] = df
                    if "ablation" in path.name.lower():
                        for rec_row in df.to_dict(orient="records"):
                            _add_ablation_row(rec_row)
                except Exception:
                    continue
                continue

            if suffix != ".json":
                continue

            payload = _read_json_if_exists(path)
            if payload is None:
                continue
            stem_lower = path.stem.lower()

            for rec in _try_parse_experiment_records(payload):
                experiment_by_id[rec.experiment_id] = rec
                cm = rec.metrics.get("confusion_matrix")
                if cm is not None:
                    confusion_matrices[f"{rec.model_name} ({rec.split}, {rec.label_source})"] = cm

            for run in _try_parse_training_runs(payload):
                training_by_id[run.run_id] = run

            for report in _try_parse_ats_reports(payload):
                ats_by_name[report.ats_name] = report

            if "calibration" in stem_lower and isinstance(payload, dict):
                calibration_report = payload

            if stem_lower == "panel_agreement_report" and isinstance(payload, dict):
                panel_agreement_report = payload

            if stem_lower == "blind_panel_benchmark" and isinstance(payload, dict):
                blind_panel_benchmark = payload

            if stem_lower == "sota_head_to_head_benchmark" and isinstance(payload, dict):
                sota_head_to_head = payload

            if stem_lower == "sota_training_summaries" and isinstance(payload, dict):
                sota_training_summaries = payload

            if stem_lower == "best_small_sota_manifest" and isinstance(payload, dict):
                best_small_sota_manifest = payload

            if stem_lower == "gated_attention_mil_results" and isinstance(payload, dict):
                gated_attention_mil = payload

            if stem_lower == "gated_ensemble_blind_panel" and isinstance(payload, dict):
                gated_ensemble_blind = payload

            if stem_lower == "zero_shot_nli_results" and isinstance(payload, dict):
                zero_shot_nli = payload

            if stem_lower == "local_llm_qa_benchmark" and isinstance(payload, dict):
                local_llm_qa = payload

            if stem_lower == "local_llm_qa_modes_comparison" and isinstance(payload, dict):
                local_llm_qa_modes = payload

            if stem_lower == "ats_lexical_gap_analysis" and isinstance(payload, dict):
                ats_lexical_gap = payload

            if "confusion" in stem_lower and isinstance(payload, dict):
                for key, val in payload.items():
                    confusion_matrices[key] = val

            if "ablation" in stem_lower:
                if isinstance(payload, list):
                    for item in payload:
                        if isinstance(item, dict) and "experiment_id" not in item:
                            _add_ablation_row(item)
                elif isinstance(payload, dict):
                    rows = (
                        payload.get("rows")
                        or payload.get("ablations")
                        or payload.get("results")
                    )
                    if isinstance(rows, list):
                        for item in rows:
                            if isinstance(item, dict):
                                _add_ablation_row(item)

            if "qa" in stem_lower and isinstance(payload, (list, dict)):
                qa_candidates = (
                    payload
                    if isinstance(payload, list)
                    else payload.get("outputs") or payload.get("predictions") or []
                )
                if isinstance(qa_candidates, list):
                    qa_outputs.extend(_parse_model_list(qa_candidates, QAResult))
                if isinstance(payload, dict) and isinstance(payload.get("summary"), list):
                    hw_info = payload.get("hardware") or {}
                    hw_str = (
                        str(hw_info.get("selected_torch_device", ""))
                        if isinstance(hw_info, dict)
                        else str(hw_info)
                    )
                    for row in payload["summary"]:
                        if not isinstance(row, dict) or "mode" not in row:
                            continue
                        mode_name = str(row["mode"])
                        split_val = str(row.get("split", "test_heldout"))
                        if split_val not in ("dev_cv", "test_heldout", "smoke"):
                            split_val = "test_heldout"
                        exec_stat = str(row.get("execution_status", "pending"))
                        if exec_stat not in ("real_executed", "smoke_test", "pending"):
                            exec_stat = "pending"
                        lbl_src = str(row.get("label_source", "jobresqa_qa_gold"))
                        if lbl_src not in ("human_gold", "silver_weak", "jobresqa_qa_gold"):
                            lbl_src = "jobresqa_qa_gold"
                        metrics_dict = {
                            k: v
                            for k, v in row.items()
                            if k
                            not in {
                                "mode",
                                "execution_status",
                                "split",
                                "label_source",
                                "notes",
                                "mean_latency_ms",
                            }
                            and v is not None
                        }
                        if "mean_token_f1" in metrics_dict and "token_f1" not in metrics_dict:
                            metrics_dict["token_f1"] = metrics_dict["mean_token_f1"]
                        exp_id = f"qa__{mode_name}__{split_val}"
                        if exp_id not in experiment_by_id:
                            experiment_by_id[exp_id] = ExperimentRecord(
                                experiment_id=exp_id,
                                task="task_c_qa",
                                track="research",
                                model_name=mode_name,
                                split=split_val,  # type: ignore[arg-type]
                                label_source=lbl_src,  # type: ignore[arg-type]
                                execution_status=exec_stat,  # type: ignore[arg-type]
                                metrics=metrics_dict,
                                latency_ms_per_query=float(row.get("mean_latency_ms") or 0.0),
                                hardware=hw_str,
                                notes=str(row.get("notes") or ""),
                            )

            if ("prediction" in stem_lower or "evidence" in stem_lower) and isinstance(
                payload, (list, dict)
            ):
                pred_candidates = (
                    payload if isinstance(payload, list) else payload.get("predictions") or []
                )
                if isinstance(pred_candidates, list):
                    parsed_preds = _parse_model_list(pred_candidates, EvidenceScore)
                    if stem_lower == "best_small_sota_graph_predictions":
                        sota_evidence_predictions = parsed_preds
                    else:
                        evidence_predictions.extend(parsed_preds)

    experiment_records = list(experiment_by_id.values())
    ablation_rows: list[dict[str, Any]] = [
        *ablation_rows_by_key.values(),
        *ablation_rows_unnamed,
    ]

    # Extract ablation rows from ExperimentRecord(task="ablation") if not already listed separately
    if not ablation_rows:
        for rec in experiment_records:
            if rec.task == "ablation":
                row = {
                    "experiment_id": rec.experiment_id,
                    "model_name": rec.model_name,
                    "track": rec.track,
                    "split": rec.split,
                    "label_source": rec.label_source,
                    "execution_status": rec.execution_status,
                    "notes": rec.notes,
                    **{k: v for k, v in rec.metrics.items() if isinstance(v, (int, float, str, bool))},
                }
                ablation_rows.append(row)

    missing_notices: list[str] = []
    if not experiment_records:
        missing_notices.append(
            "No benchmark experiment JSON files found in `results/experiments/`. Run `make experiments` and `make qa`."
        )
    if not ats_by_name:
        missing_notices.append(
            "No external ATS capability audit found in `results/experiments/`. Run `make ats`."
        )

    return {
        "results_dir": results_dir,
        "experiment_records": experiment_records,
        "ablation_rows": ablation_rows,
        "confusion_matrices": confusion_matrices,
        "calibration_report": calibration_report,
        "panel_agreement_report": panel_agreement_report,
        "blind_panel_benchmark": blind_panel_benchmark,
        "sota_head_to_head": sota_head_to_head,
        "sota_training_summaries": sota_training_summaries,
        "best_small_sota_manifest": best_small_sota_manifest,
        "gated_attention_mil": gated_attention_mil,
        "gated_ensemble_blind": gated_ensemble_blind,
        "zero_shot_nli": zero_shot_nli,
        "local_llm_qa": local_llm_qa,
        "local_llm_qa_modes": local_llm_qa_modes,
        "ats_lexical_gap": ats_lexical_gap,
        "training_runs": list(training_by_id.values()),
        "ats_reports": list(ats_by_name.values()),
        "qa_outputs": qa_outputs,
        "evidence_predictions": sota_evidence_predictions or evidence_predictions,
        "tables": tables,
        "discovered_files": discovered_files,
        "missing_notices": missing_notices,
    }


def has_disk_embedding_cache(model_name: str, config: dict[str, Any] | None = None) -> bool:
    """Return True if a precomputed `.npz` corpus cache for `model_name` exists locally."""
    cfg = config if config is not None else load_config()
    cache_dir = resolve_path(cfg.get("cache", {}).get("dir", "data/cache"))
    emb_dir = cache_dir / "embeddings"
    if not emb_dir.exists():
        return False
    return any(emb_dir.glob(f"{model_name}__*.npz"))


def pick_default_cached_model(
    config: dict[str, Any] | None = None,
    priority: tuple[str, ...] = (
        "best_small_sota",
        "italian_biencoder",
        "mlx_embedding",
        "multilingual_biencoder",
        "tfidf_cosine",
    ),
) -> str:
    """Select the strongest locally disk-cached dense model (zero local corpus inference)."""
    for candidate in priority:
        if candidate in ("tfidf_cosine", "bm25", "exact_keyword"):
            return candidate
        if has_disk_embedding_cache(candidate, config):
            return candidate
    return "tfidf_cosine"


# ---------------------------------------------------------------------------
# Retriever & Embedding Extraction Helpers (bridges Agent 2 models cleanly)
# ---------------------------------------------------------------------------

_RUNTIME_RETRIEVER_CACHE: dict[tuple[str, str], Any] = {}


def _get_or_fit_cached_retriever(
    model_name: str,
    passages: list[PassageRecord],
    config: dict[str, Any] | None = None,
) -> Any:
    """Reuse fitted retrievers in memory (and load dense embeddings from disk cache on first hit)."""
    from semantic_skill_explorer.data.cache import compute_corpus_fingerprint
    from semantic_skill_explorer.models.registry import build_retriever

    fp = compute_corpus_fingerprint(passages, use_contextual=True)
    cache_key = (model_name, fp)
    if cache_key in _RUNTIME_RETRIEVER_CACHE:
        return _RUNTIME_RETRIEVER_CACHE[cache_key]

    try:
        retriever = build_retriever(model_name, config=config)
    except TypeError:
        retriever = build_retriever(model_name)

    fit_fn = getattr(retriever, "fit", None)
    if callable(fit_fn):
        try:
            fit_fn(passages)
        except TypeError:
            fit_fn([p.text for p in passages])

    # Cap memory cache size to avoid growing unbounded across ad-hoc uploads
    if len(_RUNTIME_RETRIEVER_CACHE) >= 12:
        _RUNTIME_RETRIEVER_CACHE.clear()
    _RUNTIME_RETRIEVER_CACHE[cache_key] = retriever
    return retriever


def _safe_extract_vectors_from_retriever(retriever: Any, texts: list[str]) -> np.ndarray | None:
    """Try common encoding methods exposed by Agent 2 retrievers/embedders."""
    if not texts:
        return np.empty((0, 1), dtype=np.float64)

    for method_name in ("encode_texts", "encode", "embed", "embed_texts", "transform"):
        fn = getattr(retriever, method_name, None)
        if callable(fn):
            try:
                vecs = fn(texts)
                if vecs is not None:
                    return _as_dense_float_matrix(vecs)
            except Exception:
                continue

    # TF-IDF style sklearn vectorizer attribute
    vectorizer = getattr(retriever, "vectorizer", None) or getattr(retriever, "_vectorizer", None)
    if vectorizer is not None and hasattr(vectorizer, "transform"):
        try:
            return _as_dense_float_matrix(vectorizer.transform(texts))
        except Exception:
            pass

    return None


def compute_corpus_and_query_embeddings(
    model_name: str,
    corpus_passages: list[PassageRecord],
    extra_texts: list[str] | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, Any, str]:
    """Fit/build a retriever and return (corpus_vectors, extra_vectors, retriever, status_note).

    Always prefers the real registered model from `models.registry.build_retriever`;
    if an optional heavy/unavailable backend fails, raises ValueError or returns a clear fallback note.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    corpus_texts = [p.text for p in corpus_passages]
    query_texts = list(extra_texts or [])
    retriever: Any = None
    status_note = f"Active model: {model_name}"

    try:
        retriever = _get_or_fit_cached_retriever(model_name, corpus_passages, config=config)

        corpus_vecs = None
        # DenseBiEncoderRetriever & MLXDenseRetriever store corpus vectors in LocalVectorIndex
        index_obj = getattr(retriever, "index", None)
        if index_obj is not None and hasattr(index_obj, "get_matrix"):
            try:
                _, mat = index_obj.get_matrix()
                mat_dense = _as_dense_float_matrix(mat)
                if mat_dense.shape[0] == len(corpus_passages):
                    corpus_vecs = mat_dense
            except Exception:
                pass

        if corpus_vecs is None:
            for attr in (
                "_passage_matrix",
                "_passage_embeddings",
                "passage_embeddings",
                "corpus_embeddings",
                "embeddings_",
            ):
                val = getattr(retriever, attr, None)
                if val is not None:
                    try:
                        mat = _as_dense_float_matrix(val)
                        if mat.shape[0] == len(corpus_passages):
                            corpus_vecs = mat
                            break
                    except Exception:
                        pass

        if corpus_vecs is None:
            corpus_vecs = _safe_extract_vectors_from_retriever(retriever, corpus_texts)

        warn_msg = getattr(retriever, "robustness_warning", None)
        if warn_msg:
            status_note = f"{status_note} — {warn_msg}"

        if corpus_vecs is not None:
            if query_texts:
                extra_vecs = _safe_extract_vectors_from_retriever(retriever, query_texts)
                if extra_vecs is None:
                    extra_vecs = np.zeros((len(query_texts), corpus_vecs.shape[1]), dtype=np.float64)
            else:
                extra_vecs = np.empty((0, corpus_vecs.shape[1]), dtype=np.float64)
            return corpus_vecs, extra_vecs, retriever, status_note
    except Exception as exc:
        status_note = (
            f"Model '{model_name}' unavailable in this runtime ({exc}); "
            "using local TF-IDF cosine vectorization fallback."
        )

    # Clean, real TF-IDF fallback if requested model module is unavailable or offline
    vec = TfidfVectorizer(max_features=2048, ngram_range=(1, 2), sublinear_tf=True)
    corpus_vecs = _as_dense_float_matrix(vec.fit_transform(corpus_texts))
    extra_vecs = (
        _as_dense_float_matrix(vec.transform(query_texts))
        if query_texts
        else np.empty((0, corpus_vecs.shape[1]), dtype=np.float64)
    )
    return corpus_vecs, extra_vecs, vec, status_note


def run_retrieval_query(
    model_name: str,
    query: str,
    passages: list[PassageRecord],
    top_k: int = 10,
    config: dict[str, Any] | None = None,
    skills: list[SkillDefinition] | None = None,
) -> tuple[list[EvidenceScore], float, str]:
    """Execute a retrieval query with the chosen model and return (scores, latency_ms, note)."""
    from time import perf_counter

    start = perf_counter()
    note = f"Model: {model_name}"

    try:
        retriever = _get_or_fit_cached_retriever(model_name, passages, config=config)

        results: Any = None
        for method_name in ("retrieve", "search", "score_query", "rank"):
            fn = getattr(retriever, method_name, None)
            if callable(fn):
                try:
                    results = fn(query, top_k=top_k)
                except TypeError:
                    try:
                        results = fn(query=query, passages=passages, top_k=top_k)
                    except TypeError:
                        results = fn(query)
                break

        if isinstance(results, list) and results:
            parsed: list[EvidenceScore] = []
            for rank_idx, item in enumerate(results[:top_k], start=1):
                if isinstance(item, EvidenceScore):
                    parsed.append(item)
                elif isinstance(item, dict):
                    parsed.append(EvidenceScore.model_validate(item))
            if parsed:
                elapsed_ms = (perf_counter() - start) * 1000.0
                return parsed, elapsed_ms, note
    except Exception as exc:
        note = f"Model '{model_name}' unavailable ({exc}); fell back to TF-IDF cosine retrieval."

    # Real TF-IDF cosine fallback (never synthetic/random scores!)
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [p.text for p in passages]
    if not texts:
        return [], 0.0, note
    vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2), sublinear_tf=True)
    corpus_mat = _as_dense_float_matrix(vec.fit_transform(texts))
    query_mat = _as_dense_float_matrix(vec.transform([query]))
    neighbors = EmbeddingSpaceProjector.find_original_space_neighbors(
        query_mat[0], corpus_mat, top_k=top_k
    )
    query_tokens = [tok for tok in re.findall(r"[a-zàèéìòù0-9]{3,}", query.lower())]
    scores: list[EvidenceScore] = []
    track: Literal["university", "research"] = (
        "university" if model_name in EMBEDDING_MODELS_BY_TRACK["university"] or model_name == "exact_keyword" else "research"
    )
    for rank_idx, (p_idx, sim) in enumerate(neighbors, start=1):
        p = passages[p_idx]
        low = p.text.lower()
        matched = sorted({tok for tok in query_tokens if tok in low})
        scores.append(
            EvidenceScore(
                passage_id=p.passage_id,
                resume_id=p.resume_id,
                query=query,
                score=float(sim),
                rank=rank_idx,
                matched_terms=matched,
                model_name=model_name,
                track=track,
                text_snippet=p.text[:240],
            )
        )
    elapsed_ms = (perf_counter() - start) * 1000.0
    return scores, elapsed_ms, note


def compute_skill_evidence_predictions(
    model_name: str,
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    top_k_per_skill: int = 20,
    config: dict[str, Any] | None = None,
) -> tuple[list[EvidenceScore], str]:
    """Compute passage-skill EvidenceScore predictions for the Skill Evidence Graph."""
    if not passages or not skills:
        return [], "No passages or skills available."

    all_preds: list[EvidenceScore] = []
    last_note = f"Model: {model_name}"

    # Try batching through a single fitted retriever for speed
    try:
        retriever = _get_or_fit_cached_retriever(model_name, passages, config=config)

        score_skills_fn = getattr(retriever, "score_skills", None)
        if callable(score_skills_fn):
            raw = score_skills_fn(skills, top_k=top_k_per_skill)
            if isinstance(raw, list) and raw:
                return [
                    r if isinstance(r, EvidenceScore) else EvidenceScore.model_validate(r)
                    for r in raw
                ], last_note

        retrieve_fn = getattr(retriever, "retrieve", None) or getattr(retriever, "search", None)
        if callable(retrieve_fn):
            for skill in skills:
                q_text = skill.query_text("full_indicators")
                try:
                    hits = retrieve_fn(q_text, top_k=top_k_per_skill)
                except TypeError:
                    hits = retrieve_fn(q_text)
                for rank_idx, item in enumerate((hits or [])[:top_k_per_skill], start=1):
                    if isinstance(item, EvidenceScore):
                        all_preds.append(item.model_copy(update={"skill_id": skill.skill_id, "rank": rank_idx}))
                    elif isinstance(item, dict):
                        payload = dict(item)
                        payload["skill_id"] = skill.skill_id
                        payload.setdefault("rank", rank_idx)
                        all_preds.append(EvidenceScore.model_validate(payload))
            if all_preds:
                return all_preds, last_note
    except Exception as exc:
        last_note = f"Model '{model_name}' unavailable ({exc}); computed live TF-IDF cosine skill evidence."

    # Clean real TF-IDF fallback across all skills
    from sklearn.feature_extraction.text import TfidfVectorizer

    corpus_texts = [p.text for p in passages]
    skill_queries = [s.query_text("full_indicators") for s in skills]
    vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2), sublinear_tf=True)
    corpus_mat = _as_dense_float_matrix(vec.fit_transform(corpus_texts))
    query_mat = _as_dense_float_matrix(vec.transform(skill_queries))

    track: Literal["university", "research"] = (
        "university" if model_name in EMBEDDING_MODELS_BY_TRACK["university"] or model_name == "exact_keyword" else "research"
    )
    for s_idx, skill in enumerate(skills):
        neighbors = EmbeddingSpaceProjector.find_original_space_neighbors(
            query_mat[s_idx], corpus_mat, top_k=top_k_per_skill
        )
        cues = [
            c.lower()
            for c in [
                skill.preferred_label_it,
                *skill.alternative_labels_it,
                *skill.synonyms_it,
                *[cue for ind in skill.behavioral_indicators for cue in ind.cue_phrases_it],
            ]
            if c.strip()
        ]
        for rank_idx, (p_idx, sim) in enumerate(neighbors, start=1):
            p = passages[p_idx]
            low = p.text.lower()
            matched = sorted({c for c in cues if c in low})[:8]
            all_preds.append(
                EvidenceScore(
                    passage_id=p.passage_id,
                    resume_id=p.resume_id,
                    skill_id=skill.skill_id,
                    query=skill.preferred_label_it,
                    score=float(sim),
                    rank=rank_idx,
                    matched_terms=matched,
                    model_name=model_name,
                    track=track,
                    text_snippet=p.text[:220],
                )
            )
    return all_preds, last_note

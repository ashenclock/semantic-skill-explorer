"""PyTorch neural bi-encoders (SentenceTransformers) and cross-encoder reranker."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from semantic_skill_explorer.models.base import (
    BaseRetriever,
    BaseTextEncoder,
    LocalVectorIndex,
    cosine_similarity_matrix,
    l2_normalize,
)
from semantic_skill_explorer.models.hardware import detect_hardware
from semantic_skill_explorer.schemas import EvidenceScore, PassageRecord


class SentenceTransformerEncoder(BaseTextEncoder):
    """SentenceTransformer dense bi-encoder supporting CUDA, Apple MPS, and CPU."""

    def __init__(
        self,
        model_name_or_path: str = "nickprock/sentence-bert-base-italian-xxl-uncased",
        model_name: str | None = None,
        track: Literal["university", "research"] = "research",
        preferred_device: str = "auto",
        batch_size: int = 32,
        max_seq_length: int | None = None,
        normalize_embeddings: bool = True,
        local_files_only: bool = False,
        query_prefix: str = "",
        passage_prefix: str = "",
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.model_name = model_name or self.model_name_or_path
        self.track = track
        self.preferred_device = preferred_device
        self.device = detect_hardware(preferred_device).selected_torch_device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.normalize_embeddings = normalize_embeddings
        self.local_files_only = local_files_only
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name_or_path,
                device=self.device,
                local_files_only=self.local_files_only,
            )
            if self.max_seq_length is not None:
                self._model.max_seq_length = self.max_seq_length
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into a 2D float32 numpy array."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._get_model()
        raw = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return l2_normalize(arr) if self.normalize_embeddings else arr

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        if self.query_prefix:
            queries = [f"{self.query_prefix}{q}" for q in queries]
        return self.encode(queries)

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        if self.passage_prefix:
            passages = [f"{self.passage_prefix}{p}" for p in passages]
        return self.encode(passages)


class DenseBiEncoderRetriever(BaseRetriever):
    """Dense semantic retriever backed by a `BaseTextEncoder` and `LocalVectorIndex`."""

    def __init__(
        self,
        encoder: BaseTextEncoder | None = None,
        model_name_or_path: str | None = None,
        model_name: str = "italian_biencoder",
        track: Literal["university", "research"] = "research",
        preferred_device: str = "auto",
        batch_size: int = 32,
        max_seq_length: int | None = None,
        normalize_embeddings: bool = True,
        local_files_only: bool = False,
        cache_path: str | Path | None = None,
        query_prefix: str = "",
        passage_prefix: str = "",
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.track = track
        self.cache_path = Path(cache_path) if cache_path else None
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = SentenceTransformerEncoder(
                model_name_or_path=model_name_or_path
                or "nickprock/sentence-bert-base-italian-xxl-uncased",
                model_name=model_name,
                track=track,
                preferred_device=preferred_device,
                batch_size=batch_size,
                max_seq_length=max_seq_length,
                normalize_embeddings=normalize_embeddings,
                local_files_only=local_files_only,
                query_prefix=query_prefix,
                passage_prefix=passage_prefix,
            )
        self.index = LocalVectorIndex()
        self._id_to_row: dict[str, int] = {}
        self._passage_lookup: dict[str, PassageRecord] = {}
        self._text_embedding_cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        """Expose dense encoding for Semantic Space Explorer and downstream diagnostics."""
        return self.encoder.encode(texts)

    def _encode_queries(self, queries: list[str]) -> np.ndarray:
        if hasattr(self.encoder, "encode_queries"):
            return self.encoder.encode_queries(queries)  # type: ignore[attr-defined]
        return self.encoder.encode(queries)

    def _encode_passages(self, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros((0, 0), dtype=np.float32)
        missing_texts = list(dict.fromkeys(t for t in passages if t not in self._text_embedding_cache))
        if missing_texts:
            if hasattr(self.encoder, "encode_passages"):
                new_embs = self.encoder.encode_passages(missing_texts)  # type: ignore[attr-defined]
            else:
                new_embs = self.encoder.encode(missing_texts)
            for txt, vec in zip(missing_texts, new_embs, strict=True):
                self._text_embedding_cache[txt] = np.asarray(vec, dtype=np.float32)
        return np.vstack([self._text_embedding_cache[t] for t in passages]).astype(np.float32)

    def fit(self, passages: list[PassageRecord]) -> DenseBiEncoderRetriever:
        self._passages = list(passages)
        passage_ids = [p.passage_id for p in self._passages]
        self._id_to_row = {pid: idx for idx, pid in enumerate(passage_ids)}
        self._passage_lookup = {p.passage_id: p for p in self._passages}
        self.index = LocalVectorIndex()

        if not self._passages:
            return self

        if self.cache_path is not None and self.cache_path.exists():
            cached = LocalVectorIndex.load(self.cache_path)
            cached_ids, _ = cached.get_matrix()
            if cached_ids == passage_ids:
                self.index = cached
                return self

        embeddings = self._encode_passages([p.text for p in self._passages])
        metadata = [
            {"resume_id": p.resume_id, "section": p.section, "group_id": p.group_id}
            for p in self._passages
        ]
        self.index.add(passage_ids, embeddings, metadata=metadata)
        if self.cache_path is not None:
            self.index.save(self.cache_path)
        return self

    def score_passages(
        self,
        query: str,
        passages: list[PassageRecord] | None = None,
    ) -> np.ndarray:
        if passages is None:
            target = self._resolve_passages(None)
            if not target:
                return np.zeros((0,), dtype=np.float32)
            _, mat = self.index.get_matrix()
            q_vec = self._encode_queries([query])
            return cosine_similarity_matrix(q_vec, mat)[0]

        target = list(passages)
        if not target:
            return np.zeros((0,), dtype=np.float32)

        q_vec = self._encode_queries([query])
        if self._id_to_row and all(p.passage_id in self._id_to_row for p in target):
            _, full_mat = self.index.get_matrix()
            rows = [self._id_to_row[p.passage_id] for p in target]
            p_vecs = full_mat[rows]
        else:
            p_vecs = self._encode_passages([p.text for p in target])
        return cosine_similarity_matrix(q_vec, p_vecs)[0]

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        skill_id: str | None = None,
    ) -> list[EvidenceScore]:
        target = self._resolve_passages(None)
        if not target or top_k <= 0:
            return []
        q_vec = self._encode_queries([query])
        hits = self.index.search(q_vec, top_k=top_k)
        results: list[EvidenceScore] = []
        for rank, (pid, score) in enumerate(hits, start=1):
            p = self._passage_lookup[pid]
            results.append(
                EvidenceScore(
                    passage_id=p.passage_id,
                    resume_id=p.resume_id,
                    skill_id=skill_id,
                    query=query,
                    score=float(score),
                    rank=rank,
                    model_name=self.model_name,
                    track=self.track,
                    text_snippet=p.text[:240],
                )
            )
        return results


class CrossEncoderReranker:
    """Optional multilingual cross-encoder reranker (`mmarco-mMiniLMv2-L12-H384-v1`)."""

    def __init__(
        self,
        model_name_or_path: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        preferred_device: str = "auto",
        batch_size: int = 16,
        max_length: int = 512,
        local_files_only: bool = False,
        apply_sigmoid: bool = True,
        scorer_fn: Callable[[list[tuple[str, str]]], np.ndarray] | None = None,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.device = detect_hardware(preferred_device).selected_torch_device
        self.batch_size = batch_size
        self.max_length = max_length
        self.local_files_only = local_files_only
        self.apply_sigmoid = apply_sigmoid
        self._scorer_fn = scorer_fn
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name_or_path,
                device=self.device,
                max_length=self.max_length,
                local_files_only=self.local_files_only,
            )
        return self._model

    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Score `(query, passage_text)` pairs into a 1D float32 relevance array."""
        if not pairs:
            return np.zeros((0,), dtype=np.float32)

        if self._scorer_fn is not None:
            return np.asarray(self._scorer_fn(pairs), dtype=np.float32).reshape(-1)

        model = self._get_model()
        raw = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        scores = np.asarray(raw, dtype=np.float32).reshape(-1)
        if self.apply_sigmoid:
            # Map unbounded cross-encoder logits to (0, 1) while preserving exact ranking
            scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -50.0, 50.0)))
        return scores.astype(np.float32, copy=False)

    def rerank(
        self,
        query: str,
        candidates: list[EvidenceScore],
        passage_lookup: dict[str, PassageRecord],
        top_k: int = 10,
    ) -> list[EvidenceScore]:
        """Rerank candidate `EvidenceScore` items and return top-k with updated scores & ranks."""
        if not candidates or top_k <= 0:
            return []

        pairs = [
            (
                query,
                passage_lookup[c.passage_id].text
                if c.passage_id in passage_lookup
                else c.text_snippet,
            )
            for c in candidates
        ]
        scores = self.score_pairs(pairs)
        order = sorted(
            range(len(candidates)),
            key=lambda idx: (-float(scores[idx]), candidates[idx].passage_id),
        )
        reranked: list[EvidenceScore] = []
        for rank, idx in enumerate(order[: min(top_k, len(order))], start=1):
            base = candidates[idx]
            p = passage_lookup.get(base.passage_id)
            reranked.append(
                base.model_copy(
                    update={
                        "query": query,
                        "score": float(scores[idx]),
                        "rank": rank,
                        "text_snippet": p.text[:240] if p is not None else base.text_snippet,
                    }
                )
            )
        return reranked

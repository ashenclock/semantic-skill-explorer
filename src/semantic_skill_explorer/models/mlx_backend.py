"""Native Apple Silicon MLX embedding encoder, retriever, and cosine similarity accelerator."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np

from semantic_skill_explorer.data.cache import (
    PersistentEmbeddingCache,
    PersistentVectorCache,
    passage_encoding_text,
)
from semantic_skill_explorer.models.base import (
    BaseRetriever,
    BaseTextEncoder,
    LocalVectorIndex,
    cosine_similarity_matrix,
    l2_normalize,
)
from semantic_skill_explorer.schemas import EvidenceScore, PassageRecord


def is_mlx_available() -> bool:
    """Return True when running on Apple Silicon with `mlx.core` importable."""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return False
    try:
        import mlx.core as mx  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def is_mlx_embeddings_available() -> bool:
    """Return True when both `mlx.core` and `mlx_embeddings` are importable on Apple Silicon."""
    if not is_mlx_available():
        return False
    try:
        import mlx_embeddings  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def mlx_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute safe L2-normalized cosine similarity accelerated with `mlx.core` when available.

    Falls back cleanly to NumPy `cosine_similarity_matrix` on non-Apple-Silicon hosts.
    """
    mat_a = np.asarray(a, dtype=np.float32)
    mat_b = np.asarray(b, dtype=np.float32)
    if mat_a.ndim == 1:
        mat_a = mat_a.reshape(1, -1)
    if mat_b.ndim == 1:
        mat_b = mat_b.reshape(1, -1)
    if mat_a.shape[0] == 0 or mat_b.shape[0] == 0:
        return np.zeros((mat_a.shape[0], mat_b.shape[0]), dtype=np.float32)
    if mat_a.shape[1] != mat_b.shape[1]:
        raise ValueError(
            f"Incompatible embedding dimensions: {mat_a.shape[1]} vs {mat_b.shape[1]}"
        )

    if not is_mlx_available():
        return cosine_similarity_matrix(mat_a, mat_b)

    import mlx.core as mx  # type: ignore

    eps = 1e-12
    xa = mx.array(mat_a, dtype=mx.float32)
    xb = mx.array(mat_b, dtype=mx.float32)

    na = mx.sqrt(mx.sum(xa * xa, axis=1, keepdims=True))
    nb = mx.sqrt(mx.sum(xb * xb, axis=1, keepdims=True))

    xa_norm = mx.where(na > eps, xa / mx.where(na > eps, na, mx.ones_like(na)), mx.zeros_like(xa))
    xb_norm = mx.where(nb > eps, xb / mx.where(nb > eps, nb, mx.ones_like(nb)), mx.zeros_like(xb))

    sim = mx.clip(mx.matmul(xa_norm, mx.transpose(xb_norm)), -1.0, 1.0)
    mx.eval(sim)
    return np.asarray(sim, dtype=np.float32)


class MLXEmbeddingEncoder(BaseTextEncoder):
    """Apple Silicon native MLX embedding encoder (`mlx-embeddings`)."""

    model_name: str = "mlx_embedding"
    track: Literal["university", "research"] = "research"

    def __init__(
        self,
        model_name_or_path: str = "mlx-community/multilingual-e5-small-mlx",
        model_name: str = "mlx_embedding",
        track: Literal["university", "research"] = "research",
        batch_size: int = 32,
        max_length: int = 512,
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.model_name = model_name
        self.track = track
        self.batch_size = batch_size
        self.max_length = max_length
        is_e5 = "e5" in model_name_or_path.lower()
        self.query_prefix = ("query: " if is_e5 else "") if query_prefix is None else query_prefix
        self.passage_prefix = (
            ("passage: " if is_e5 else "") if passage_prefix is None else passage_prefix
        )
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if not is_mlx_embeddings_available():
            raise RuntimeError(
                "Apple MLX embedding backend is unavailable on this machine "
                "(requires macOS arm64 with `mlx` and `mlx-embeddings` installed). "
                "Use PyTorch CUDA/MPS/CPU bi-encoders on NVIDIA or Linux/Windows hosts."
            )
        if self._model is None or self._tokenizer is None:
            import mlx_embeddings  # type: ignore

            self._model, self._tokenizer = mlx_embeddings.load(self.model_name_or_path)
        return self._model, self._tokenizer

    def _encode_raw(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model, tokenizer = self._ensure_loaded()
        import mlx.core as mx  # type: ignore
        import mlx_embeddings  # type: ignore

        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            out = mlx_embeddings.generate(
                model,
                tokenizer,
                texts=batch_texts,
                max_length=self.max_length,
                padding=True,
                truncation=True,
            )
            if hasattr(out, "text_embeds") and out.text_embeds is not None:
                emb = out.text_embeds
            elif hasattr(out, "pooler_output") and out.pooler_output is not None:
                emb = out.pooler_output
            elif hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                emb = mx.mean(out.last_hidden_state, axis=1)
            else:
                emb = out
            mx.eval(emb)
            arr = np.asarray(emb, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            batches.append(l2_normalize(arr))
        return np.vstack(batches).astype(np.float32, copy=False)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._encode_raw(texts)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        if self.query_prefix:
            queries = [f"{self.query_prefix}{q}" for q in queries]
        return self._encode_raw(queries)

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        if self.passage_prefix:
            passages = [f"{self.passage_prefix}{p}" for p in passages]
        return self._encode_raw(passages)


class MLXDenseRetriever(BaseRetriever):
    """Dense cosine retriever powered by native Apple Silicon MLX embeddings."""

    model_name: str = "mlx_embedding"
    track: Literal["university", "research"] = "research"

    def __init__(
        self,
        encoder: BaseTextEncoder | None = None,
        model_name_or_path: str = "mlx-community/multilingual-e5-small-mlx",
        model_name: str = "mlx_embedding",
        track: Literal["university", "research"] = "research",
        batch_size: int = 32,
        max_length: int = 512,
        cache_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        use_contextual_text: bool = True,
        min_cache_passages: int = 50,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.track = track
        self.cache_path = Path(cache_path) if cache_path else None
        self.embedding_cache = PersistentEmbeddingCache(cache_dir) if cache_dir else None
        self.query_cache = PersistentVectorCache(cache_dir) if cache_dir else None
        self.use_contextual_text = use_contextual_text
        self.min_cache_passages = min_cache_passages
        self.encoder: BaseTextEncoder = (
            encoder
            if encoder is not None
            else MLXEmbeddingEncoder(
                model_name_or_path=model_name_or_path,
                model_name=model_name,
                track=track,
                batch_size=batch_size,
                max_length=max_length,
            )
        )
        self.index = LocalVectorIndex()
        self._id_to_row: dict[str, int] = {}
        self.last_fit_cache_hit: bool = False

    def _encoder_cache_id(self) -> str:
        return str(getattr(self.encoder, "model_name_or_path", getattr(self.encoder, "model_name", self.model_name)))

    def _passage_texts(self, passages: list[PassageRecord]) -> list[str]:
        return [passage_encoding_text(p, use_contextual=self.use_contextual_text) for p in passages]

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(texts)

    def _encode_queries(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model_id = self._encoder_cache_id()
        ns = f"mlx_q:{getattr(self.encoder, 'query_prefix', '')}"
        cached = self.query_cache.get_many(model_id, ns, texts) if self.query_cache else {}
        missing = list(dict.fromkeys(q for q in texts if q not in cached))
        if missing:
            if hasattr(self.encoder, "encode_queries"):
                new_vecs = self.encoder.encode_queries(missing)  # type: ignore[attr-defined]
            else:
                new_vecs = self.encoder.encode(missing)
            newly_computed = {
                q: np.asarray(v, dtype=np.float32) for q, v in zip(missing, new_vecs, strict=True)
            }
            cached.update(newly_computed)
            if self.query_cache is not None:
                self.query_cache.set_many(model_id, ns, newly_computed)
        return np.vstack([cached[q] for q in texts]).astype(np.float32)

    def _encode_passages(self, texts: list[str]) -> np.ndarray:
        if hasattr(self.encoder, "encode_passages"):
            return self.encoder.encode_passages(texts)  # type: ignore[attr-defined]
        return self.encoder.encode(texts)

    def fit(self, passages: list[PassageRecord]) -> MLXDenseRetriever:
        self._passages = list(passages)
        passage_ids = [p.passage_id for p in self._passages]
        self.index = LocalVectorIndex()
        self._id_to_row = {pid: idx for idx, pid in enumerate(passage_ids)}
        self.last_fit_cache_hit = False

        if not self._passages:
            return self

        if self.cache_path is not None and self.cache_path.exists():
            cached = LocalVectorIndex.load(self.cache_path)
            cached_ids, _ = cached.get_matrix()
            if cached_ids == passage_ids:
                self.index = cached
                self.last_fit_cache_hit = True
                return self

        metadata = [
            {"resume_id": p.resume_id, "section": p.section, "group_id": p.group_id}
            for p in self._passages
        ]
        model_id = self._encoder_cache_id()

        if self.embedding_cache is not None:
            exact_hit = self.embedding_cache.load_embeddings(
                self._passages,
                model_name=self.model_name,
                model_id=model_id,
                use_contextual=self.use_contextual_text,
            )
            cached_mat: np.ndarray | None = exact_hit[1] if exact_hit is not None else None
            if cached_mat is None:
                cached_mat = self.embedding_cache.load_subset_embeddings(
                    self._passages,
                    model_name=self.model_name,
                    model_id=model_id,
                    use_contextual=self.use_contextual_text,
                )
            if cached_mat is not None:
                self.index.add(passage_ids, cached_mat, metadata=metadata)
                self.last_fit_cache_hit = True
                return self

        embeddings = self._encode_passages(self._passage_texts(self._passages))
        self.index.add(passage_ids, embeddings, metadata=metadata)
        if self.cache_path is not None:
            self.index.save(self.cache_path)
        if self.embedding_cache is not None and len(self._passages) >= self.min_cache_passages:
            self.embedding_cache.save_embeddings(
                self._passages,
                embeddings,
                model_name=self.model_name,
                model_id=model_id,
                use_contextual=self.use_contextual_text,
            )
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
            return mlx_cosine_similarity(q_vec, mat)[0]

        target = list(passages)
        if not target:
            return np.zeros((0,), dtype=np.float32)

        q_vec = self._encode_queries([query])
        if self._id_to_row and all(p.passage_id in self._id_to_row for p in target):
            _, full_mat = self.index.get_matrix()
            rows = [self._id_to_row[p.passage_id] for p in target]
            p_vecs = full_mat[rows]
        else:
            p_vecs = self._encode_passages(self._passage_texts(target))
        return mlx_cosine_similarity(q_vec, p_vecs)[0]

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        skill_id: str | None = None,
    ) -> list[EvidenceScore]:
        target = self._resolve_passages(None)
        if not target or top_k <= 0:
            return []
        scores = self.score_passages(query, None)
        order = sorted(
            range(len(target)),
            key=lambda idx: (-float(scores[idx]), target[idx].passage_id),
        )
        results: list[EvidenceScore] = []
        for rank, idx in enumerate(order[: min(top_k, len(order))], start=1):
            p = target[idx]
            results.append(
                EvidenceScore(
                    passage_id=p.passage_id,
                    resume_id=p.resume_id,
                    skill_id=skill_id,
                    query=query,
                    score=float(scores[idx]),
                    rank=rank,
                    model_name=self.model_name,
                    track=self.track,
                    text_snippet=p.text[:240],
                )
            )
        return results

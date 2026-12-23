"""Core vector math, local dense index, and abstract encoder/retriever interfaces."""

from __future__ import annotations

import inspect
import json
import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from semantic_skill_explorer.schemas import EvidenceScore, PassageRecord, SkillDefinition

_FALLBACK_ITALIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "ad",
        "al",
        "allo",
        "ai",
        "agli",
        "all",
        "agl",
        "alla",
        "alle",
        "con",
        "col",
        "coi",
        "da",
        "dal",
        "dallo",
        "dai",
        "dagli",
        "dall",
        "dagl",
        "dalla",
        "dalle",
        "di",
        "del",
        "dello",
        "dei",
        "degli",
        "dell",
        "degl",
        "della",
        "delle",
        "in",
        "nel",
        "nello",
        "nei",
        "negli",
        "nell",
        "negl",
        "nella",
        "nelle",
        "su",
        "sul",
        "sullo",
        "sui",
        "sugli",
        "sull",
        "sugl",
        "sulla",
        "sulle",
        "per",
        "tra",
        "fra",
        "il",
        "lo",
        "la",
        "i",
        "gli",
        "le",
        "un",
        "uno",
        "una",
        "e",
        "ed",
        "o",
        "od",
        "ma",
        "se",
        "che",
        "chi",
        "cui",
        "non",
        "più",
        "quale",
        "quali",
        "quanto",
        "quanti",
        "quanta",
        "quante",
        "quello",
        "quelli",
        "quella",
        "quelle",
        "questo",
        "questi",
        "questa",
        "queste",
        "si",
        "sì",
        "no",
        "come",
        "dove",
        "quando",
        "perché",
        "anche",
        "sono",
        "essere",
        "stato",
        "stata",
        "stati",
        "state",
        "è",
        "era",
        "erano",
        "ha",
        "hanno",
        "avere",
        "ho",
        "abbiamo",
        "suo",
        "sua",
        "suoi",
        "sue",
        "loro",
        "mio",
        "mia",
        "nostro",
        "nostra",
        "vostro",
        "vostra",
        "ci",
        "vi",
        "ne",
        "mi",
        "ti",
        "li",
        "a",
        "sia",
        "fatto",
        "fare",
        "può",
        "possono",
        "tutto",
        "tutti",
        "tutte",
        "ogni",
        "altro",
        "altri",
        "altra",
        "altre",
    }
)

try:
    from semantic_skill_explorer.data.preprocessing import (
        ITALIAN_STOPWORDS as ITALIAN_STOPWORDS,
    )
    from semantic_skill_explorer.data.preprocessing import (
        normalize_italian_text as _ext_normalize_italian_text,
    )
    from semantic_skill_explorer.data.preprocessing import (
        tokenize_italian as _ext_tokenize_italian,
    )
except ImportError:  # pragma: no cover - fallback only if data.preprocessing is absent
    ITALIAN_STOPWORDS = _FALLBACK_ITALIAN_STOPWORDS
    _ext_normalize_italian_text = None
    _ext_tokenize_italian = None

_TOKEN_RE = re.compile(r"[a-zA-ZàèéìòùÀÈÉÌÒÙ0-9]+")
_APOSTROPHE_RE = re.compile(r"[’‘`´']")
_WS_RE = re.compile(r"\s+")


def normalize_italian(text: str) -> str:
    """Normalize Italian text using `data.preprocessing.normalize_italian_text` when available."""
    if _ext_normalize_italian_text is not None:
        return str(_ext_normalize_italian_text(text))
    cleaned = unicodedata.normalize("NFC", text or "")
    cleaned = _APOSTROPHE_RE.sub("'", cleaned).lower()
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def tokenize_italian_safe(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize Italian text using `data.preprocessing.tokenize_italian` when available."""
    if _ext_tokenize_italian is not None:
        sig = inspect.signature(_ext_tokenize_italian)
        if "remove_stopwords" in sig.parameters:
            tokens = list(_ext_tokenize_italian(text, remove_stopwords=remove_stopwords))
        else:
            tokens = list(_ext_tokenize_italian(text))
            if remove_stopwords:
                tokens = [t for t in tokens if t not in ITALIAN_STOPWORDS]
        return [t for t in tokens if t]
    norm = normalize_italian(text)
    tokens = _TOKEN_RE.findall(norm)
    if remove_stopwords:
        tokens = [t for t in tokens if len(t) >= 2 and t not in ITALIAN_STOPWORDS]
    else:
        tokens = [t for t in tokens if len(t) >= 2]
    return tokens


def _as_2d_float32(arr: np.ndarray) -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    elif mat.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {mat.shape}")
    return mat


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Safely L2-normalize rows of a 1D/2D array without NaN on zero vectors."""
    mat = _as_2d_float32(vectors)
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        return mat.copy()
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    normalized = np.where(norms > eps, mat / safe_norms, 0.0)
    return normalized.astype(np.float32, copy=False)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute safe L2-normalized cosine similarity matrix between row vectors `a` and `b`.

    Zero-norm rows yield similarity `0.0` rather than NaN.
    """
    mat_a = _as_2d_float32(a)
    mat_b = _as_2d_float32(b)

    if mat_a.shape[0] == 0 or mat_b.shape[0] == 0:
        return np.zeros((mat_a.shape[0], mat_b.shape[0]), dtype=np.float32)

    if mat_a.shape[1] != mat_b.shape[1]:
        raise ValueError(
            f"Incompatible embedding dimensions for cosine similarity: "
            f"{mat_a.shape[1]} vs {mat_b.shape[1]}"
        )

    norm_a = l2_normalize(mat_a)
    norm_b = l2_normalize(mat_b)
    sim = norm_a @ norm_b.T
    return np.clip(sim, -1.0, 1.0).astype(np.float32, copy=False)


class LocalVectorIndex:
    """Lightweight in-memory dense cosine index with `.npz` persistence."""

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._embeddings: np.ndarray | None = None
        self._metadata: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._metadata

    def add(
        self,
        ids: Sequence[str],
        embeddings: np.ndarray,
        metadata: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    ) -> LocalVectorIndex:
        """Add vector entries (L2-normalized safely) and optional per-ID metadata."""
        id_list = [str(i) for i in ids]
        if not id_list:
            return self

        mat = _as_2d_float32(embeddings)
        if mat.shape[0] != len(id_list):
            raise ValueError(
                f"Length mismatch: got {len(id_list)} ids and {mat.shape[0]} embeddings"
            )

        norm_mat = l2_normalize(mat)
        if self._embeddings is None:
            self._embeddings = norm_mat
        else:
            if self._embeddings.shape[1] != norm_mat.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: index has {self._embeddings.shape[1]}, "
                    f"new batch has {norm_mat.shape[1]}"
                )
            self._embeddings = np.vstack([self._embeddings, norm_mat]).astype(
                np.float32, copy=False
            )

        self._ids.extend(id_list)

        if metadata is None:
            for item_id in id_list:
                self._metadata.setdefault(item_id, {})
        elif isinstance(metadata, dict):
            for item_id in id_list:
                self._metadata[item_id] = dict(metadata.get(item_id, {}))
        else:
            meta_list = list(metadata)
            if len(meta_list) != len(id_list):
                raise ValueError(
                    f"Metadata length mismatch: got {len(meta_list)} for {len(id_list)} ids"
                )
            for item_id, meta in zip(id_list, meta_list, strict=True):
                self._metadata[item_id] = dict(meta)

        return self

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        """Return top-k `(id, cosine_similarity)` pairs sorted with deterministic tie-breaking."""
        if self._embeddings is None or len(self._ids) == 0 or top_k <= 0:
            return []

        q = _as_2d_float32(query_vec)
        if q.shape[0] != 1:
            raise ValueError(f"search() expects a single query vector, got shape {q.shape}")

        scores = cosine_similarity_matrix(q, self._embeddings)[0]
        ranked_indices = sorted(
            range(len(self._ids)),
            key=lambda idx: (-float(scores[idx]), self._ids[idx]),
        )
        k = min(top_k, len(ranked_indices))
        return [(self._ids[idx], float(scores[idx])) for idx in ranked_indices[:k]]

    def get_matrix(self) -> tuple[list[str], np.ndarray]:
        """Return a copy of `(ids, normalized_embeddings)`."""
        if self._embeddings is None:
            return [], np.empty((0, 0), dtype=np.float32)
        return list(self._ids), self._embeddings.copy()

    def get_metadata(self, item_id: str) -> dict[str, Any]:
        """Return metadata stored for `item_id` (empty dict if absent)."""
        return dict(self._metadata.get(item_id, {}))

    def save(self, path: str | Path) -> Path:
        """Persist index IDs, float32 embeddings, and JSON metadata to a `.npz` archive."""
        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)

        mat = (
            self._embeddings
            if self._embeddings is not None
            else np.empty((0, 0), dtype=np.float32)
        )
        ids_json = json.dumps(self._ids, ensure_ascii=False)
        meta_json = json.dumps(self._metadata, ensure_ascii=False)
        with target.open("wb") as fh:
            np.savez_compressed(
                fh,
                embeddings=mat.astype(np.float32, copy=False),
                ids_json=np.array(ids_json),
                metadata_json=np.array(meta_json),
            )
        return target

    @classmethod
    def load(cls, path: str | Path) -> LocalVectorIndex:
        """Load a persisted `LocalVectorIndex` from `.npz` without pickle."""
        target = Path(path)
        if not target.exists() and target.suffix != ".npz":
            target = target.with_suffix(".npz")
        index = cls()
        with np.load(target, allow_pickle=False) as data:
            ids = json.loads(str(data["ids_json"].item()))
            metadata = json.loads(str(data["metadata_json"].item()))
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        if ids:
            index.add(ids=ids, embeddings=embeddings, metadata=metadata)
        return index


class BaseTextEncoder(ABC):
    """Abstract dense text encoder producing L2-normalized float32 embeddings."""

    model_name: str = "base_encoder"
    track: Literal["university", "research"] = "research"

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into a 2D float32 array of shape `(len(texts), dim)`."""


class BaseRetriever(ABC):
    """Abstract interchangeable skill evidence retriever and scorer."""

    model_name: str = "base_retriever"
    track: Literal["university", "research"] = "research"

    def __init__(self) -> None:
        self._passages: list[PassageRecord] = []

    @abstractmethod
    def fit(self, passages: list[PassageRecord]) -> BaseRetriever:
        """Index or fit the retriever on a collection of résumé passages."""

    @abstractmethod
    def score_passages(
        self,
        query: str,
        passages: list[PassageRecord] | None = None,
    ) -> np.ndarray:
        """Score each passage against `query`, returning a 1D array aligned to passages."""

    def _resolve_passages(self, passages: list[PassageRecord] | None) -> list[PassageRecord]:
        if passages is not None:
            return list(passages)
        if not self._passages:
            raise RuntimeError(
                f"{self.__class__.__name__} must be fitted with fit(passages) before scoring."
            )
        return self._passages

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        skill_id: str | None = None,
    ) -> list[EvidenceScore]:
        """Retrieve top-k passages for `query` from the fitted corpus."""
        target_passages = self._resolve_passages(None)
        if not target_passages or top_k <= 0:
            return []

        scores = np.asarray(self.score_passages(query, None), dtype=np.float32).reshape(-1)
        order = sorted(
            range(len(target_passages)),
            key=lambda idx: (-float(scores[idx]), target_passages[idx].passage_id),
        )
        results: list[EvidenceScore] = []
        for rank, idx in enumerate(order[: min(top_k, len(order))], start=1):
            p = target_passages[idx]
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

    def predict_skill(
        self,
        passages: list[PassageRecord],
        skill: SkillDefinition,
        threshold: float = 0.5,
        query_mode: str = "full_indicators",
    ) -> list[EvidenceScore]:
        """Score and classify all `passages` for `skill` under a controlled query ablation mode."""
        if not passages:
            return []

        query = skill.query_text(mode=query_mode)  # type: ignore[arg-type]
        scores = np.asarray(self.score_passages(query, passages=passages), dtype=np.float32).reshape(
            -1
        )
        order = sorted(
            range(len(passages)),
            key=lambda idx: (-float(scores[idx]), passages[idx].passage_id),
        )
        results: list[EvidenceScore] = []
        for rank, idx in enumerate(order, start=1):
            p = passages[idx]
            sc = float(scores[idx])
            results.append(
                EvidenceScore(
                    passage_id=p.passage_id,
                    resume_id=p.resume_id,
                    skill_id=skill.skill_id,
                    query=query,
                    score=sc,
                    rank=rank,
                    predicted_label=1 if sc >= threshold else 0,
                    model_name=self.model_name,
                    track=self.track,
                    text_snippet=p.text[:240],
                )
            )
        return results

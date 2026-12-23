"""Word2Vec CBOW and Skip-gram retrievers with explicit corpus-provenance guardrails."""

from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
from gensim.models import KeyedVectors, Word2Vec

from semantic_skill_explorer.models.base import (
    BaseRetriever,
    cosine_similarity_matrix,
    l2_normalize,
    tokenize_italian_safe,
)
from semantic_skill_explorer.schemas import PassageRecord

logger = logging.getLogger(__name__)

IN_DOMAIN_SMOKE_PROVENANCE = "in_domain_smoke_only_105_resumes"
IN_DOMAIN_SMOKE_WARNING = (
    "WARNING: Trained solely on 105 JobResQA résumés (small corpus smoke baseline; "
    "NOT a robust general Italian Word2Vec model — supply pretrained Italian vectors "
    "or external Italian corpus for production research)."
)


class Word2VecRetriever(BaseRetriever):
    """Static Italian Word2Vec retriever supporting both CBOW (`sg=0`) and Skip-gram (`sg=1`).

    Supports:
    1. Loading pretrained Italian vectors (`pretrained_vectors_path`)
    2. Training on a user-supplied external Italian corpus (`external_italian_corpus_path`)
    3. Small-corpus in-domain smoke training on JobResQA passages (explicitly flagged via
       `corpus_provenance` and `robustness_warning` — never presented as a robust general model).
    """

    track: Literal["university", "research"] = "university"

    def __init__(
        self,
        architecture: Literal["cbow", "skipgram"] = "cbow",
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 2,
        epochs: int = 15,
        seed: int = 42,
        workers: int = 1,
        pooling: Literal["idf", "mean"] = "idf",
        pretrained_vectors_path: str | Path | None = None,
        external_italian_corpus_path: str | Path | None = None,
        extra_corpus_texts: list[str] | None = None,
    ) -> None:
        super().__init__()
        if architecture not in ("cbow", "skipgram"):
            raise ValueError(f"architecture must be 'cbow' or 'skipgram', got '{architecture}'")
        if pooling not in ("idf", "mean"):
            raise ValueError(f"pooling must be 'idf' or 'mean', got '{pooling}'")

        self.architecture = architecture
        self.sg = 0 if architecture == "cbow" else 1
        self.model_name = "word2vec_cbow" if architecture == "cbow" else "word2vec_skipgram"
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.seed = seed
        self.workers = workers
        self.pooling = pooling
        self.pretrained_vectors_path = (
            Path(pretrained_vectors_path) if pretrained_vectors_path else None
        )
        self.external_italian_corpus_path = (
            Path(external_italian_corpus_path) if external_italian_corpus_path else None
        )
        self.extra_corpus_texts = list(extra_corpus_texts) if extra_corpus_texts else []

        self.kv: KeyedVectors | None = None
        self._idf: dict[str, float] = {}
        self._default_idf: float = 1.0
        self._passage_embeddings: np.ndarray | None = None
        self.corpus_provenance: str = "unfitted"
        self.robustness_warning: str | None = None

    def _load_pretrained_vectors(self, path: Path) -> KeyedVectors:
        if not path.exists():
            raise FileNotFoundError(f"Pretrained Italian vectors not found at: {path}")
        suffix = path.suffix.lower()
        if suffix in (".kv", ".model"):
            loaded = KeyedVectors.load(str(path), mmap="r")
            return loaded.wv if hasattr(loaded, "wv") else loaded
        is_binary = suffix == ".bin"
        return KeyedVectors.load_word2vec_format(str(path), binary=is_binary)

    def _read_external_corpus(self, path: Path) -> list[list[str]]:
        if not path.exists():
            raise FileNotFoundError(f"External Italian corpus not found at: {path}")
        sentences: list[list[str]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                tokens = tokenize_italian_safe(line, remove_stopwords=True)
                if tokens:
                    sentences.append(tokens)
        return sentences

    def _compute_idf(self, tokenized_passages: list[list[str]]) -> None:
        num_docs = len(tokenized_passages)
        df: Counter[str] = Counter()
        for toks in tokenized_passages:
            df.update(set(toks))
        self._idf = {
            tok: math.log((1.0 + num_docs) / (1.0 + freq)) + 1.0
            for tok, freq in df.items()
        }
        self._default_idf = math.log(1.0 + num_docs) + 1.0 if num_docs > 0 else 1.0

    def _train_word2vec(self, sentences: list[list[str]]) -> KeyedVectors:
        non_empty = [s for s in sentences if s]
        if not non_empty:
            return KeyedVectors(vector_size=self.vector_size)

        token_counts = Counter(tok for sent in non_empty for tok in sent)
        effective_min_count = self.min_count
        if not any(cnt >= effective_min_count for cnt in token_counts.values()):
            effective_min_count = 1

        model = Word2Vec(
            sentences=non_empty,
            vector_size=self.vector_size,
            window=self.window,
            min_count=effective_min_count,
            sg=self.sg,
            epochs=self.epochs,
            seed=self.seed,
            workers=self.workers,
        )
        return model.wv

    def fit(self, passages: list[PassageRecord]) -> Word2VecRetriever:
        self._passages = list(passages)
        tokenized_passages = [
            tokenize_italian_safe(p.normalized_text or p.text, remove_stopwords=True)
            for p in self._passages
        ]
        self._compute_idf(tokenized_passages)

        if self.pretrained_vectors_path is not None:
            self.kv = self._load_pretrained_vectors(self.pretrained_vectors_path)
            self.vector_size = int(self.kv.vector_size)
            self.corpus_provenance = f"pretrained_vectors:{self.pretrained_vectors_path.name}"
            self.robustness_warning = None
        elif self.external_italian_corpus_path is not None:
            ext_sentences = self._read_external_corpus(self.external_italian_corpus_path)
            extra_sentences = [
                tokenize_italian_safe(t, remove_stopwords=True) for t in self.extra_corpus_texts
            ]
            self.kv = self._train_word2vec(ext_sentences + tokenized_passages + extra_sentences)
            self.corpus_provenance = (
                f"external_italian_corpus:{self.external_italian_corpus_path.name}"
            )
            self.robustness_warning = None
        else:
            extra_sentences = [
                tokenize_italian_safe(t, remove_stopwords=True) for t in self.extra_corpus_texts
            ]
            self.kv = self._train_word2vec(tokenized_passages + extra_sentences)
            self.corpus_provenance = IN_DOMAIN_SMOKE_PROVENANCE
            self.robustness_warning = IN_DOMAIN_SMOKE_WARNING
            logger.warning("%s [%s]", self.robustness_warning, self.model_name)

        self._passage_embeddings = self.encode([p.normalized_text or p.text for p in self._passages])
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode Italian texts via IDF-weighted or mean token pooling + safe L2 normalization."""
        if self.kv is None:
            raise RuntimeError(
                f"{self.__class__.__name__} must be fitted with fit(passages) before encode()."
            )
        if not texts:
            return np.zeros((0, self.vector_size), dtype=np.float32)

        embeddings = np.zeros((len(texts), self.vector_size), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = tokenize_italian_safe(text, remove_stopwords=True)
            if not tokens:
                tokens = tokenize_italian_safe(text, remove_stopwords=False)

            vecs: list[np.ndarray] = []
            weights: list[float] = []
            for tok in tokens:
                if tok in self.kv:
                    vecs.append(np.asarray(self.kv[tok], dtype=np.float32))
                    if self.pooling == "idf":
                        weights.append(self._idf.get(tok, self._default_idf))
                    else:
                        weights.append(1.0)

            if not vecs:
                continue
            mat = np.vstack(vecs)
            w = np.asarray(weights, dtype=np.float32).reshape(-1, 1)
            pooled = np.sum(mat * w, axis=0) / max(float(np.sum(w)), 1e-12)
            embeddings[row_idx] = pooled

        return l2_normalize(embeddings)

    def score_passages(
        self,
        query: str,
        passages: list[PassageRecord] | None = None,
    ) -> np.ndarray:
        if passages is None:
            target = self._resolve_passages(None)
            if not target:
                return np.zeros((0,), dtype=np.float32)
            assert self._passage_embeddings is not None
            q_vec = self.encode([query])
            return cosine_similarity_matrix(q_vec, self._passage_embeddings)[0]

        target = list(passages)
        if not target:
            return np.zeros((0,), dtype=np.float32)
        if self.kv is None:
            self.fit(target)
        q_vec = self.encode([query])
        p_vecs = self.encode([p.normalized_text or p.text for p in target])
        return cosine_similarity_matrix(q_vec, p_vecs)[0]

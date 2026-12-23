"""Lexical retrieval baselines: Exact Keyword, TF-IDF Cosine, and BM25 Okapi."""

from __future__ import annotations

import re
from collections import Counter
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from semantic_skill_explorer.models.base import (
    ITALIAN_STOPWORDS,
    BaseRetriever,
    cosine_similarity_matrix,
    normalize_italian,
    tokenize_italian_safe,
)
from semantic_skill_explorer.schemas import EvidenceScore, PassageRecord, SkillDefinition


def _extract_skill_terms(
    skill: SkillDefinition,
    query_mode: str = "full_indicators",
) -> list[str]:
    """Extract ordered, deduplicated normalized Italian terms/phrases for a skill."""
    raw_terms: list[str] = [skill.preferred_label_it]
    if query_mode in ("labels_synonyms", "full_indicators"):
        raw_terms.extend(skill.alternative_labels_it)
        raw_terms.extend(skill.synonyms_it)
    if query_mode == "full_indicators":
        for ind in skill.behavioral_indicators:
            if ind.label:
                raw_terms.append(ind.label)
            raw_terms.extend(ind.cue_phrases_it)

    seen: set[str] = set()
    normalized_terms: list[str] = []
    for raw in raw_terms:
        norm = normalize_italian(raw)
        if norm and norm not in seen:
            seen.add(norm)
            normalized_terms.append(norm)
    return normalized_terms


def _extract_query_terms(query: str) -> list[str]:
    """Extract normalized phrases and non-stopword tokens from a free-text query."""
    norm_q = normalize_italian(query)
    if not norm_q:
        return []

    seen: set[str] = set()
    terms: list[str] = []

    # Check comma/semicolon-separated clauses first if present
    if "," in norm_q or ";" in norm_q:
        for chunk in re.split(r"[,;]+", norm_q):
            c = chunk.strip()
            if c and c not in seen:
                seen.add(c)
                terms.append(c)

    for tok in tokenize_italian_safe(norm_q, remove_stopwords=True):
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)

    if not terms:
        terms.append(norm_q)
    return terms


def _match_terms_in_text(norm_text: str, terms: list[str]) -> list[str]:
    """Return all terms matching with word boundaries in normalized text."""
    if not norm_text or not terms:
        return []
    matched: list[str] = []
    for term in terms:
        pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
        if re.search(pattern, norm_text):
            matched.append(term)
    return matched


class ExactKeywordMatcher(BaseRetriever):
    """Exact normalized Italian word/phrase matcher (University Track baseline)."""

    model_name: str = "exact_keyword"
    track: Literal["university", "research"] = "university"

    def __init__(self) -> None:
        super().__init__()
        self._norm_texts: list[str] = []

    def fit(self, passages: list[PassageRecord]) -> ExactKeywordMatcher:
        self._passages = list(passages)
        self._norm_texts = [
            normalize_italian(p.normalized_text or p.text) for p in self._passages
        ]
        return self

    def _passage_norm_texts(self, passages: list[PassageRecord] | None) -> tuple[list[PassageRecord], list[str]]:
        if passages is None:
            target = self._resolve_passages(None)
            return target, self._norm_texts
        target = list(passages)
        return target, [normalize_italian(p.normalized_text or p.text) for p in target]

    def _score_with_terms(
        self,
        terms: list[str],
        norm_texts: list[str],
    ) -> tuple[np.ndarray, list[list[str]]]:
        if not norm_texts:
            return np.zeros((0,), dtype=np.float32), []
        if not terms:
            return np.zeros((len(norm_texts),), dtype=np.float32), [[] for _ in norm_texts]

        scores = np.zeros((len(norm_texts),), dtype=np.float32)
        all_matches: list[list[str]] = []
        denom = float(len(terms))
        for idx, norm_txt in enumerate(norm_texts):
            matched = _match_terms_in_text(norm_txt, terms)
            all_matches.append(matched)
            scores[idx] = min(1.0, len(matched) / denom)
        return scores, all_matches

    def score_passages(
        self,
        query: str,
        passages: list[PassageRecord] | None = None,
    ) -> np.ndarray:
        _, norm_texts = self._passage_norm_texts(passages)
        terms = _extract_query_terms(query)
        scores, _ = self._score_with_terms(terms, norm_texts)
        return scores

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        skill_id: str | None = None,
    ) -> list[EvidenceScore]:
        target, norm_texts = self._passage_norm_texts(None)
        if not target or top_k <= 0:
            return []
        terms = _extract_query_terms(query)
        scores, matches_per_passage = self._score_with_terms(terms, norm_texts)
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
                    matched_terms=matches_per_passage[idx],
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
        if not passages:
            return []
        norm_texts = [normalize_italian(p.normalized_text or p.text) for p in passages]
        terms = _extract_skill_terms(skill, query_mode=query_mode)
        scores, matches_per_passage = self._score_with_terms(terms, norm_texts)
        query = skill.query_text(mode=query_mode)  # type: ignore[arg-type]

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
                    matched_terms=matches_per_passage[idx],
                    model_name=self.model_name,
                    track=self.track,
                    text_snippet=p.text[:240],
                )
            )
        return results


class TfidfCosineMatcher(BaseRetriever):
    """Italian TF-IDF (unigrams + bigrams, sublinear TF) + cosine similarity baseline."""

    model_name: str = "tfidf_cosine"
    track: Literal["university", "research"] = "university"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        max_features: int | None = None,
        min_df: int = 1,
    ) -> None:
        super().__init__()
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.max_features = max_features
        self.min_df = min_df
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            stop_words=sorted(ITALIAN_STOPWORDS),
            max_features=max_features,
            min_df=min_df,
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-ZàèéìòùÀÈÉÌÒÙ0-9]{2,}\b",
            norm="l2",
        )
        self._is_fitted: bool = False
        self._has_vocab: bool = False
        self._passage_matrix: np.ndarray | None = None

    def fit(self, passages: list[PassageRecord]) -> TfidfCosineMatcher:
        self._passages = list(passages)
        texts = [normalize_italian(p.normalized_text or p.text) for p in self._passages]
        if not texts:
            self._is_fitted = True
            self._has_vocab = False
            self._passage_matrix = np.zeros((0, 0), dtype=np.float32)
            return self
        try:
            sparse_mat = self.vectorizer.fit_transform(texts)
            self._passage_matrix = sparse_mat.toarray().astype(np.float32)
            self._has_vocab = self._passage_matrix.shape[1] > 0
        except ValueError:
            self._has_vocab = False
            self._passage_matrix = np.zeros((len(texts), 1), dtype=np.float32)
        self._is_fitted = True
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        """Transform Italian texts into dense TF-IDF float32 vectors (for Semantic Space Explorer)."""
        if not texts:
            dim = len(self.vectorizer.vocabulary_) if self._has_vocab else 0
            return np.zeros((0, dim), dtype=np.float32)
        norm_texts = [normalize_italian(t) for t in texts]
        if not self._is_fitted:
            try:
                sparse_mat = self.vectorizer.fit_transform(norm_texts)
                self._is_fitted = True
                self._has_vocab = sparse_mat.shape[1] > 0
                return sparse_mat.toarray().astype(np.float32)
            except ValueError:
                self._is_fitted = True
                self._has_vocab = False
                return np.zeros((len(texts), 1), dtype=np.float32)
        if not self._has_vocab:
            return np.zeros((len(texts), 1), dtype=np.float32)
        return self.vectorizer.transform(norm_texts).toarray().astype(np.float32)

    def score_passages(
        self,
        query: str,
        passages: list[PassageRecord] | None = None,
    ) -> np.ndarray:
        if passages is None:
            target = self._resolve_passages(None)
            if not target:
                return np.zeros((0,), dtype=np.float32)
            if not self._has_vocab or self._passage_matrix is None:
                return np.zeros((len(target),), dtype=np.float32)
            q_vec = self.encode([query])
            return cosine_similarity_matrix(q_vec, self._passage_matrix)[0]

        target = list(passages)
        if not target:
            return np.zeros((0,), dtype=np.float32)
        if not self._is_fitted:
            self.fit(target)
        if not self._has_vocab:
            return np.zeros((len(target),), dtype=np.float32)
        q_vec = self.encode([query])
        p_vecs = self.encode([p.normalized_text or p.text for p in target])
        return cosine_similarity_matrix(q_vec, p_vecs)[0]


class BM25Retriever(BaseRetriever):
    """BM25 Okapi lexical retriever over Italian tokenized passages (Research Track).

    Supports tunable `(k1, b)` and optional section-level field weights (`BM25F`-style)
    calibrated strictly on development folds (`dev_cv`).
    """

    model_name: str = "bm25"
    track: Literal["university", "research"] = "research"

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        section_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.k1 = k1
        self.b = b
        self.section_weights = (
            {k.upper(): float(v) for k, v in section_weights.items()}
            if section_weights
            else None
        )
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []

    def _apply_section_weights(
        self,
        scores: np.ndarray,
        passages: list[PassageRecord],
    ) -> np.ndarray:
        if not self.section_weights or scores.size == 0:
            return scores
        mult = np.array(
            [self.section_weights.get((p.section or "GENERALE").upper(), 1.0) for p in passages],
            dtype=np.float32,
        )
        return scores * mult

    def fit(self, passages: list[PassageRecord]) -> BM25Retriever:
        self._passages = list(passages)
        self._tokenized_corpus = [
            tokenize_italian_safe(p.normalized_text or p.text, remove_stopwords=True)
            for p in self._passages
        ]
        if self._tokenized_corpus and any(self._tokenized_corpus):
            self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)
        else:
            self._bm25 = None
        return self

    def _score_external_passages(
        self,
        q_tokens: list[str],
        passages: list[PassageRecord],
    ) -> np.ndarray:
        """Score unseen passages using fitted IDF/avgdl (preventing test-set IDF leakage)."""
        tokenized_docs = [
            tokenize_italian_safe(p.normalized_text or p.text, remove_stopwords=True)
            for p in passages
        ]
        if self._bm25 is None:
            if not tokenized_docs or not any(tokenized_docs):
                return np.zeros((len(passages),), dtype=np.float32)
            temp_bm25 = BM25Okapi(tokenized_docs, k1=self.k1, b=self.b)
            return np.maximum(np.asarray(temp_bm25.get_scores(q_tokens), dtype=np.float32), 0.0)

        idf_map = self._bm25.idf
        avgdl = float(self._bm25.avgdl) if self._bm25.avgdl > 0 else 1.0
        scores = np.zeros((len(passages),), dtype=np.float32)
        for idx, doc_tokens in enumerate(tokenized_docs):
            if not doc_tokens:
                continue
            tf_counts = Counter(doc_tokens)
            dl = float(len(doc_tokens))
            doc_score = 0.0
            for term in q_tokens:
                idf = idf_map.get(term)
                tf = tf_counts.get(term, 0)
                if idf is None or tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                doc_score += float(idf) * (tf * (self.k1 + 1.0)) / max(denom, 1e-12)
            scores[idx] = max(doc_score, 0.0)
        return scores

    def score_passages(
        self,
        query: str,
        passages: list[PassageRecord] | None = None,
    ) -> np.ndarray:
        q_tokens = tokenize_italian_safe(query, remove_stopwords=True)

        if passages is None:
            target = self._resolve_passages(None)
            if not target or not q_tokens or self._bm25 is None:
                return np.zeros((len(target),), dtype=np.float32)
            raw = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
            return self._apply_section_weights(np.maximum(raw, 0.0), target)

        target = list(passages)
        if not target or not q_tokens:
            return np.zeros((len(target),), dtype=np.float32)

        if self._bm25 is not None and len(target) == len(self._passages) and all(
            a.passage_id == b.passage_id for a, b in zip(target, self._passages, strict=True)
        ):
            raw = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
            return self._apply_section_weights(np.maximum(raw, 0.0), target)

        return self._apply_section_weights(self._score_external_passages(q_tokens, target), target)

"""Hybrid lexical + dense retrieval via Reciprocal Rank Fusion (RRF) and optional reranking."""

from __future__ import annotations

from typing import Literal

import numpy as np

from semantic_skill_explorer.models.base import BaseRetriever
from semantic_skill_explorer.models.neural import CrossEncoderReranker
from semantic_skill_explorer.schemas import EvidenceScore, PassageRecord


def reciprocal_rank_fusion(
    ranked_lists: list[list[EvidenceScore]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[EvidenceScore]:
    """Fuse multiple ranked `EvidenceScore` lists using Reciprocal Rank Fusion (RRF).

    Score for passage `d`: `sum_i weight_i / (k + rank_i(d))`.
    Ties are broken deterministically by `(best_individual_rank, passage_id)`.
    """
    if k < 0:
        raise ValueError(f"RRF constant k must be >= 0, got {k}")
    if not ranked_lists:
        return []

    if weights is None:
        resolved_weights = [1.0] * len(ranked_lists)
    else:
        if len(weights) != len(ranked_lists):
            raise ValueError(
                f"weights length ({len(weights)}) must match ranked_lists length ({len(ranked_lists)})"
            )
        resolved_weights = [float(w) for w in weights]

    fused_scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    exemplar: dict[str, EvidenceScore] = {}
    merged_terms: dict[str, list[str]] = {}

    for rlist, weight in zip(ranked_lists, resolved_weights, strict=True):
        seen_in_list: set[str] = set()
        for pos, item in enumerate(rlist, start=1):
            pid = item.passage_id
            if pid in seen_in_list:
                continue
            seen_in_list.add(pid)

            fused_scores[pid] = fused_scores.get(pid, 0.0) + (weight / float(k + pos))
            best_rank[pid] = min(best_rank.get(pid, pos), pos)
            if pid not in exemplar:
                exemplar[pid] = item
                merged_terms[pid] = list(dict.fromkeys(item.matched_terms))
            elif item.matched_terms:
                merged_terms[pid] = list(
                    dict.fromkeys([*merged_terms[pid], *item.matched_terms])
                )

    ordered_ids = sorted(
        fused_scores.keys(),
        key=lambda pid: (-fused_scores[pid], best_rank[pid], pid),
    )

    fused: list[EvidenceScore] = []
    for rank, pid in enumerate(ordered_ids, start=1):
        base = exemplar[pid]
        fused.append(
            base.model_copy(
                update={
                    "score": float(fused_scores[pid]),
                    "rank": rank,
                    "matched_terms": merged_terms[pid],
                    "model_name": "hybrid_rrf",
                    "track": "research",
                }
            )
        )
    return fused


class HybridRRFRetriever(BaseRetriever):
    """Combines a lexical retriever + dense retriever via RRF, with optional CrossEncoder reranking."""

    track: Literal["university", "research"] = "research"

    def __init__(
        self,
        lexical_retriever: BaseRetriever,
        dense_retriever: BaseRetriever,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
        weights: tuple[float, float] = (1.0, 1.0),
        candidate_pool_k: int = 50,
        rerank_top_n: int = 20,
        model_name: str | None = None,
        track: Literal["university", "research"] = "research",
    ) -> None:
        super().__init__()
        self.lexical_retriever = lexical_retriever
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.weights = weights
        self.candidate_pool_k = candidate_pool_k
        self.rerank_top_n = rerank_top_n
        self.model_name = model_name or (
            "hybrid_rrf_rerank" if reranker is not None else "hybrid_rrf"
        )
        self.track = track
        self._passage_lookup: dict[str, PassageRecord] = {}

    def fit(self, passages: list[PassageRecord]) -> HybridRRFRetriever:
        self._passages = list(passages)
        self._passage_lookup = {p.passage_id: p for p in self._passages}
        self.lexical_retriever.fit(self._passages)
        self.dense_retriever.fit(self._passages)
        return self

    def _rrf_from_score_arrays(
        self,
        passages: list[PassageRecord],
        lex_scores: np.ndarray,
        dense_scores: np.ndarray,
    ) -> np.ndarray:
        n = len(passages)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)

        lex_order = sorted(range(n), key=lambda i: (-float(lex_scores[i]), passages[i].passage_id))
        dense_order = sorted(
            range(n), key=lambda i: (-float(dense_scores[i]), passages[i].passage_id)
        )

        lex_rank = {idx: rank for rank, idx in enumerate(lex_order, start=1)}
        dense_rank = {idx: rank for rank, idx in enumerate(dense_order, start=1)}

        w_lex, w_dense = float(self.weights[0]), float(self.weights[1])
        fused = np.zeros((n,), dtype=np.float32)
        for idx in range(n):
            fused[idx] = (w_lex / (self.rrf_k + lex_rank[idx])) + (
                w_dense / (self.rrf_k + dense_rank[idx])
            )
        return fused

    def score_passages(
        self,
        query: str,
        passages: list[PassageRecord] | None = None,
    ) -> np.ndarray:
        target = self._resolve_passages(passages)
        if not target:
            return np.zeros((0,), dtype=np.float32)

        lex_scores = self.lexical_retriever.score_passages(query, passages=passages)
        dense_scores = self.dense_retriever.score_passages(query, passages=passages)
        fused = self._rrf_from_score_arrays(target, lex_scores, dense_scores)

        if self.reranker is None:
            return fused

        top_n = min(self.rerank_top_n, len(target))
        top_indices = sorted(
            range(len(target)),
            key=lambda i: (-float(fused[i]), target[i].passage_id),
        )[:top_n]
        pairs = [(query, target[i].text) for i in top_indices]
        rerank_scores = self.reranker.score_pairs(pairs)

        final_scores = fused.copy()
        if top_n == len(target):
            for idx, r_score in zip(top_indices, rerank_scores, strict=True):
                final_scores[idx] = float(r_score)
            return final_scores

        # Preserve strict reranker ordering for top-N above the un-reranked RRF tail
        top_set = set(top_indices)
        min_rerank = float(np.min(rerank_scores)) if len(rerank_scores) > 0 else 0.0
        tail_max = max(float(fused[i]) for i in range(len(target)) if i not in top_set)
        shift = (min_rerank - tail_max - 1.0) if tail_max >= min_rerank else 0.0
        for idx in range(len(target)):
            if idx not in top_set:
                final_scores[idx] = float(fused[idx]) + shift
        for idx, r_score in zip(top_indices, rerank_scores, strict=True):
            final_scores[idx] = float(r_score)
        return final_scores

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        skill_id: str | None = None,
    ) -> list[EvidenceScore]:
        target = self._resolve_passages(None)
        if not target or top_k <= 0:
            return []

        pool_k = min(len(target), max(self.candidate_pool_k, top_k, self.rerank_top_n))
        lex_hits = self.lexical_retriever.retrieve(query, top_k=pool_k, skill_id=skill_id)
        dense_hits = self.dense_retriever.retrieve(query, top_k=pool_k, skill_id=skill_id)
        fused = reciprocal_rank_fusion(
            [lex_hits, dense_hits],
            k=self.rrf_k,
            weights=[float(self.weights[0]), float(self.weights[1])],
        )

        if self.reranker is not None and fused:
            head_n = min(self.rerank_top_n, len(fused))
            reranked_head = self.reranker.rerank(
                query=query,
                candidates=fused[:head_n],
                passage_lookup=self._passage_lookup,
                top_k=min(top_k, head_n),
            )
            results = reranked_head
            if top_k > len(results) and len(fused) > head_n:
                tail = fused[head_n:top_k]
                for offset, item in enumerate(tail, start=len(results) + 1):
                    results.append(item.model_copy(update={"rank": offset}))
        else:
            results = fused[:top_k]

        return [
            item.model_copy(
                update={
                    "model_name": self.model_name,
                    "track": self.track,
                    "skill_id": skill_id if skill_id is not None else item.skill_id,
                    "query": query,
                }
            )
            for item in results
        ]

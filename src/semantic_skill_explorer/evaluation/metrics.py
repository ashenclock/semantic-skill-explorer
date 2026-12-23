"""Evaluation metrics, dev-only threshold tuning, grouped bootstrap CIs, and error analysis."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable

import numpy as np
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    explicitness: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Task A binary behavioral evidence classification metrics.

    Includes macro/micro F1, positive-class precision/recall/F1, explicitness-stratified
    recall (`implicit_recall` and `explicit_recall`), and a fixed 2x2 confusion matrix
    `[[tn, fp], [fn, tp]]`.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must have identical length (got {len(y_true)} vs {len(y_pred)})"
        )
    if explicitness is not None and len(explicitness) != len(y_true):
        raise ValueError(
            f"explicitness must match y_true length (got {len(explicitness)} vs {len(y_true)})"
        )

    n = len(y_true)
    if n == 0:
        return {
            "macro_f1": 0.0,
            "micro_f1": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "precision_pos": 0.0,
            "recall_pos": 0.0,
            "f1_pos": 0.0,
            "implicit_recall": None,
            "explicit_recall": None,
            "confusion_matrix": [[0, 0], [0, 0]],
            "support_total": 0,
            "support_pos": 0,
            "support_neg": 0,
            "implicit_support": 0,
            "explicit_support": 0,
        }

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    cm = sk_confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    implicit_recall: float | None = None
    explicit_recall: float | None = None
    implicit_support = 0
    explicit_support = 0

    if explicitness is not None:
        imp_hits = 0
        exp_hits = 0
        for truth, pred, exp_tag in zip(y_true, y_pred, explicitness):
            tag = (exp_tag or "").strip().lower()
            if int(truth) == 1 and tag == "implicit":
                implicit_support += 1
                if int(pred) == 1:
                    imp_hits += 1
            elif int(truth) == 1 and tag == "explicit":
                explicit_support += 1
                if int(pred) == 1:
                    exp_hits += 1
        if implicit_support > 0:
            implicit_recall = float(imp_hits / implicit_support)
        if explicit_support > 0:
            explicit_recall = float(exp_hits / explicit_support)

    return {
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(yt, yp, average="micro", zero_division=0)),
        "precision_macro": float(precision_score(yt, yp, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(yt, yp, average="macro", zero_division=0)),
        "precision_pos": float(
            precision_score(yt, yp, pos_label=1, average="binary", zero_division=0)
        ),
        "recall_pos": float(recall_score(yt, yp, pos_label=1, average="binary", zero_division=0)),
        "f1_pos": float(f1_score(yt, yp, pos_label=1, average="binary", zero_division=0)),
        "implicit_recall": implicit_recall,
        "explicit_recall": explicit_recall,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support_total": n,
        "support_pos": int(np.sum(yt == 1)),
        "support_neg": int(np.sum(yt == 0)),
        "implicit_support": implicit_support,
        "explicit_support": explicit_support,
    }


def tune_threshold_on_dev(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Find the best F1 decision threshold strictly on development fold predictions.

    Uses sorted midpoints between observed development scores to maximize macro-F1
    (with positive-class F1 as tie-breaker) without ever inspecting test data.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y_true, dtype=int)
    if s.shape[0] != y.shape[0]:
        raise ValueError(
            f"scores and y_true must have the same length (got {s.shape[0]} vs {y.shape[0]})"
        )
    if s.size == 0:
        return 0.5

    pos_count = int(np.sum(y == 1))
    if pos_count == 0:
        return float(np.max(s) + 1e-6)
    if pos_count == y.size:
        return float(np.min(s))

    unique_scores = np.unique(s)
    if unique_scores.size == 1:
        return float(unique_scores[0])

    if unique_scores.size <= 512:
        midpoints = (unique_scores[:-1] + unique_scores[1:]) / 2.0
        candidates = np.concatenate(
            [
                np.array([unique_scores[0] - 1e-6]),
                midpoints,
                np.array([unique_scores[-1] + 1e-6]),
            ]
        )
    else:
        quantiles = np.linspace(0.0, 1.0, 512)
        grid = np.unique(np.quantile(unique_scores, quantiles))
        midpoints = (grid[:-1] + grid[1:]) / 2.0
        candidates = np.concatenate(
            [
                np.array([unique_scores[0] - 1e-6]),
                midpoints,
                np.array([unique_scores[-1] + 1e-6]),
            ]
        )

    best_threshold = float(candidates[0])
    best_key = (-1.0, -1.0)
    for threshold in candidates:
        preds = (s >= threshold).astype(int)
        macro = float(f1_score(y, preds, average="macro", zero_division=0))
        pos = float(f1_score(y, preds, pos_label=1, average="binary", zero_division=0))
        key = (macro, pos)
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)

    return best_threshold


def precision_at_k(relevances: list[int], k: int) -> float:
    """Compute Precision@k treating any positive relevance grade (> 0) as relevant."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevances:
        return 0.0
    hits = sum(1 for rel in relevances[:k] if rel > 0)
    return float(hits / k)


def recall_at_k(relevances: list[int], total_relevant: int, k: int) -> float:
    """Compute Recall@k given the total number of relevant items for the query."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if total_relevant <= 0 or not relevances:
        return 0.0
    hits = sum(1 for rel in relevances[:k] if rel > 0)
    return float(min(1.0, hits / total_relevant))


def mrr_score(ranked_relevances: list[list[int]]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a list of ranked relevance lists."""
    if not ranked_relevances:
        return 0.0
    reciprocal_ranks: list[float] = []
    for rels in ranked_relevances:
        rr = 0.0
        for rank_idx, rel in enumerate(rels, start=1):
            if rel > 0:
                rr = 1.0 / rank_idx
                break
        reciprocal_ranks.append(rr)
    return float(sum(reciprocal_ranks) / len(reciprocal_ranks))


def _dcg_at_k(relevances: list[int], k: int) -> float:
    return sum((2**int(rel) - 1) / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]))


def ndcg_at_k(
    relevances: list[int],
    k: int,
    ideal_relevances: list[int] | None = None,
) -> float:
    """Compute nDCG@k supporting graded relevance labels (e.g., 0 / 1 / 2)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevances:
        return 0.0
    dcg = _dcg_at_k(relevances, k)
    ideal_pool = ideal_relevances if ideal_relevances is not None else relevances
    ideal = sorted((int(r) for r in ideal_pool), reverse=True)
    idcg = _dcg_at_k(ideal, k)
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def compute_retrieval_metrics(
    rankings_by_query: dict[str, list[int]],
    total_relevant_by_query: dict[str, int],
    k_values: list[int] | None = None,
    ideal_relevances_by_query: dict[str, list[int]] | None = None,
) -> dict[str, float]:
    """Compute macro-averaged Task B retrieval metrics (P@k, R@k, MRR, nDCG@k)."""
    ks = list(k_values) if k_values is not None else [1, 3, 5, 10]
    query_ids = list(rankings_by_query.keys())
    if not query_ids:
        empty: dict[str, float] = {"mrr": 0.0, "num_queries": 0.0}
        for k in ks:
            empty[f"p@{k}"] = 0.0
            empty[f"r@{k}"] = 0.0
            empty[f"ndcg@{k}"] = 0.0
        return empty

    ranked_lists = [rankings_by_query[qid] for qid in query_ids]
    metrics: dict[str, float] = {
        "mrr": mrr_score(ranked_lists),
        "num_queries": float(len(query_ids)),
    }

    for k in ks:
        p_vals = [precision_at_k(rankings_by_query[qid], k) for qid in query_ids]
        r_vals = [
            recall_at_k(rankings_by_query[qid], int(total_relevant_by_query.get(qid, 0)), k)
            for qid in query_ids
        ]
        ndcg_vals = [
            ndcg_at_k(
                rankings_by_query[qid],
                k,
                ideal_relevances=(
                    ideal_relevances_by_query.get(qid)
                    if ideal_relevances_by_query is not None
                    else None
                ),
            )
            for qid in query_ids
        ]
        metrics[f"p@{k}"] = float(sum(p_vals) / len(p_vals))
        metrics[f"r@{k}"] = float(sum(r_vals) / len(r_vals))
        metrics[f"ndcg@{k}"] = float(sum(ndcg_vals) / len(ndcg_vals))

    return metrics


def grouped_bootstrap_ci(
    group_ids: list[str],
    metric_fn: Callable[[list[int]], float],
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster/grouped bootstrap confidence interval resampling by group_id (e.g., resume_id).

    Resampling whole résumés with replacement preserves within-résumé passage correlation
    and prevents artificially narrow confidence intervals.
    """
    if not group_ids:
        raise ValueError("group_ids must be non-empty")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must lie in (0, 1), got {ci_level}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    group_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        group_to_indices[str(gid)].append(idx)

    unique_groups = sorted(group_to_indices.keys())
    n_groups = len(unique_groups)
    all_indices = list(range(len(group_ids)))
    estimate = float(metric_fn(all_indices))

    rng = np.random.default_rng(seed)
    boot_values = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sampled_group_pos = rng.integers(0, n_groups, size=n_groups)
        sampled_indices: list[int] = []
        for pos in sampled_group_pos:
            sampled_indices.extend(group_to_indices[unique_groups[int(pos)]])
        boot_values[i] = float(metric_fn(sampled_indices))

    alpha = 1.0 - ci_level
    ci_low = float(np.percentile(boot_values, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_values, 100.0 * (1.0 - alpha / 2.0)))
    std = float(np.std(boot_values, ddof=1)) if n_resamples > 1 else 0.0

    return {
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std": std,
        "n_groups": float(n_groups),
    }


def build_error_analysis(
    records: list[dict[str, Any]],
    max_examples: int = 20,
) -> dict[str, Any]:
    """Extract structured false positives, false negatives, and missed implicit evidence."""
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    missed_implicit: list[dict[str, Any]] = []
    per_skill: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "missed_implicit": 0}
    )

    tp = tn = fp = fn = 0
    missed_explicit_count = 0

    for rec in records:
        y_true = int(rec.get("y_true", 0))
        y_pred = int(rec.get("y_pred", 0))
        score = float(rec.get("score", 0.0))
        exp = str(rec.get("explicitness", rec.get("evidence_explicitness", "none")) or "none").lower()
        skill_id = str(rec.get("skill_id", "unknown"))
        snippet = str(rec.get("text_snippet", rec.get("text", "")))[:280]

        compact = {
            "passage_id": rec.get("passage_id"),
            "resume_id": rec.get("resume_id"),
            "skill_id": skill_id,
            "model_name": rec.get("model_name"),
            "y_true": y_true,
            "y_pred": y_pred,
            "score": round(score, 6),
            "explicitness": exp,
            "matched_terms": list(rec.get("matched_terms", [])),
            "text_snippet": snippet,
        }

        if y_true == 1 and y_pred == 1:
            tp += 1
            per_skill[skill_id]["tp"] += 1
        elif y_true == 0 and y_pred == 0:
            tn += 1
            per_skill[skill_id]["tn"] += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
            per_skill[skill_id]["fp"] += 1
            false_positives.append(compact)
        elif y_true == 1 and y_pred == 0:
            fn += 1
            per_skill[skill_id]["fn"] += 1
            false_negatives.append(compact)
            if exp == "implicit":
                per_skill[skill_id]["missed_implicit"] += 1
                missed_implicit.append(compact)
            elif exp == "explicit":
                missed_explicit_count += 1

    false_positives.sort(key=lambda r: r["score"], reverse=True)
    false_negatives.sort(key=lambda r: r["score"])
    missed_implicit.sort(key=lambda r: r["score"])

    total = len(records)
    return {
        "summary": {
            "total_records": total,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "missed_implicit_count": len(missed_implicit),
            "missed_explicit_count": missed_explicit_count,
            "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
        },
        "top_false_positives": false_positives[:max_examples],
        "top_false_negatives": false_negatives[:max_examples],
        "missed_implicit_evidence": missed_implicit[:max_examples],
        "per_skill_error_counts": dict(per_skill),
    }

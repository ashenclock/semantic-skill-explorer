"""Controlled single-factor ablation study covering all 8 experimental comparisons.

Every ablation holds dataset partitions, preprocessing, fitting split, and evaluation metrics
strictly constant while varying ONLY the designated factor. When a required artifact (such as
a fine-tuned contrastive checkpoint or optional cross-encoder reranker) is absent, the
comparison is honestly marked `pending` without fabricating numbers.
"""

from __future__ import annotations

import inspect
import logging
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np

from semantic_skill_explorer.evaluation.metrics import (
    compute_classification_metrics,
    compute_retrieval_metrics,
    grouped_bootstrap_ci,
    tune_threshold_on_dev,
)
from semantic_skill_explorer.models.base import BaseRetriever
from semantic_skill_explorer.models.hardware import release_accelerator_cache
from semantic_skill_explorer.models.word2vec import IN_DOMAIN_SMOKE_PROVENANCE
from semantic_skill_explorer.schemas import AnnotationRecord, PassageRecord, SkillDefinition

logger = logging.getLogger(__name__)

# All 8 required single-factor controlled ablation specifications
ABLATION_SPECS: list[dict[str, Any]] = [
    {
        "ablation_id": "keyword_vs_tfidf",
        "title": "Exact Keyword vs TF-IDF Cosine (same labels+synonyms query)",
        "controlled_factor": "scoring_mechanism (exact match -> TF-IDF cosine)",
        "baseline_model": "exact_keyword",
        "baseline_query_mode": "labels_synonyms",
        "variant_model": "tfidf_cosine",
        "variant_query_mode": "labels_synonyms",
        "requires_neural": False,
        "requires_reranker": False,
        "requires_finetuned": False,
    },
    {
        "ablation_id": "labels_vs_synonyms",
        "title": "ESCO Labels Only vs Labels + Italian Synonyms (TF-IDF)",
        "controlled_factor": "query_expansion (labels -> labels_synonyms)",
        "baseline_model": "tfidf_cosine",
        "baseline_query_mode": "labels",
        "variant_model": "tfidf_cosine",
        "variant_query_mode": "labels_synonyms",
        "requires_neural": False,
        "requires_reranker": False,
        "requires_finetuned": False,
    },
    {
        "ablation_id": "synonyms_vs_indicators",
        "title": "Labels+Synonyms vs Full Behavioral Indicators (TF-IDF & Dense)",
        "controlled_factor": "psychological_operationalization (labels_synonyms -> full_indicators)",
        "baseline_model": "tfidf_cosine",
        "baseline_query_mode": "labels_synonyms",
        "variant_model": "tfidf_cosine",
        "variant_query_mode": "full_indicators",
        "secondary_neural_model": "italian_biencoder",
        "requires_neural": False,
        "requires_reranker": False,
        "requires_finetuned": False,
    },
    {
        "ablation_id": "cbow_vs_skipgram",
        "title": "Word2Vec CBOW vs Skip-gram (identical corpus & hyperparameters)",
        "controlled_factor": "word2vec_architecture (cbow sg=0 -> skipgram sg=1)",
        "baseline_model": "word2vec_cbow",
        "baseline_query_mode": "full_indicators",
        "variant_model": "word2vec_skipgram",
        "variant_query_mode": "full_indicators",
        "requires_neural": False,
        "requires_reranker": False,
        "requires_finetuned": False,
    },
    {
        "ablation_id": "pretrained_vs_finetuned",
        "title": "Pretrained Italian Bi-Encoder vs Contrastive Fine-Tuned Bi-Encoder",
        "controlled_factor": "contrastive_domain_adaptation (pretrained -> finetuned)",
        "baseline_model": "italian_biencoder",
        "baseline_query_mode": "full_indicators",
        "variant_model": "finetuned_italian_biencoder",
        "variant_query_mode": "full_indicators",
        "requires_neural": True,
        "requires_reranker": False,
        "requires_finetuned": True,
    },
    {
        "ablation_id": "bm25_vs_dense",
        "title": "BM25 Lexical vs Pretrained Dense Bi-Encoder",
        "controlled_factor": "retrieval_paradigm (sparse BM25 -> dense bi-encoder)",
        "baseline_model": "bm25",
        "baseline_query_mode": "full_indicators",
        "variant_model": "italian_biencoder",
        "fallback_variant_model": "multilingual_biencoder",
        "variant_query_mode": "full_indicators",
        "requires_neural": True,
        "requires_reranker": False,
        "requires_finetuned": False,
    },
    {
        "ablation_id": "dense_vs_hybrid",
        "title": "Dense Bi-Encoder vs Hybrid BM25+Dense (RRF)",
        "controlled_factor": "rank_fusion (dense only -> hybrid RRF)",
        "baseline_model": "italian_biencoder",
        "fallback_baseline_model": "multilingual_biencoder",
        "baseline_query_mode": "full_indicators",
        "variant_model": "hybrid_rrf",
        "variant_query_mode": "full_indicators",
        "requires_neural": True,
        "requires_reranker": False,
        "requires_finetuned": False,
    },
    {
        "ablation_id": "hybrid_without_vs_with_reranking",
        "title": "Hybrid RRF vs Hybrid RRF + Cross-Encoder Reranking",
        "controlled_factor": "second_stage_reranking (no reranker -> cross-encoder reranker)",
        "baseline_model": "hybrid_rrf",
        "baseline_query_mode": "full_indicators",
        "variant_model": "hybrid_rrf_rerank",
        "variant_query_mode": "full_indicators",
        "requires_neural": True,
        "requires_reranker": True,
        "requires_finetuned": False,
    },
]


def _default_build_retriever(
    model_name: str,
    config: dict[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    **extra_kwargs: Any,
) -> BaseRetriever:
    from semantic_skill_explorer.models.registry import build_retriever

    sig = inspect.signature(build_retriever)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kwargs: dict[str, Any] = {}
    if has_var_kw or "config" in sig.parameters:
        kwargs["config"] = config
    if checkpoint_path is not None:
        if has_var_kw or "checkpoint_path" in sig.parameters:
            kwargs["checkpoint_path"] = str(checkpoint_path)
        elif "finetuned_path" in sig.parameters:
            kwargs["finetuned_path"] = str(checkpoint_path)
    if has_var_kw:
        kwargs.update(extra_kwargs)
    return build_retriever(model_name, **kwargs)


def _evaluate_arm(
    retriever: BaseRetriever,
    dev_passages: list[PassageRecord],
    eval_passages: list[PassageRecord],
    dev_annotations: list[AnnotationRecord],
    eval_annotations: list[AnnotationRecord],
    skills_by_id: dict[str, SkillDefinition],
    query_mode: str,
    k_values: list[int],
    dev_folds: dict[str, int] | None = None,
    fold_retriever_factory: Callable[[list[PassageRecord]], BaseRetriever] | None = None,
) -> dict[str, Any]:
    """Tune threshold strictly on dev (OOF CV when dev_folds provided), then score Task A & B on eval."""
    dev_by_id = {p.passage_id: p for p in dev_passages}
    eval_by_id = {p.passage_id: p for p in eval_passages}

    dev_ann_by_skill: dict[str, list[AnnotationRecord]] = defaultdict(list)
    for ann in dev_annotations:
        if ann.passage_id in dev_by_id and ann.skill_id in skills_by_id:
            dev_ann_by_skill[ann.skill_id].append(ann)

    eval_ann_by_skill: dict[str, list[AnnotationRecord]] = defaultdict(list)
    for ann in eval_annotations:
        if ann.passage_id in eval_by_id and ann.skill_id in skills_by_id:
            eval_ann_by_skill[ann.skill_id].append(ann)

    # 1. Score dev annotations to tune threshold STRICTLY on dev (out-of-fold when dev_folds provided)
    dev_scores_all: list[float] = []
    dev_labels_all: list[int] = []
    if dev_folds and fold_retriever_factory is not None:
        unique_folds = sorted(set(dev_folds.values()))
        for fold_idx in unique_folds:
            val_rids = {rid for rid, f in dev_folds.items() if f == fold_idx}
            train_fold_passages = [p for p in dev_passages if p.resume_id not in val_rids]
            val_fold_anns = [a for a in dev_annotations if a.resume_id in val_rids]
            if not train_fold_passages or not val_fold_anns:
                continue
            fold_ret = fold_retriever_factory(train_fold_passages)
            fold_by_skill: dict[str, list[AnnotationRecord]] = defaultdict(list)
            for ann in val_fold_anns:
                if ann.passage_id in dev_by_id and ann.skill_id in skills_by_id:
                    fold_by_skill[ann.skill_id].append(ann)
            for skill_id, anns in sorted(fold_by_skill.items()):
                skill = skills_by_id[skill_id]
                target_ids = list(dict.fromkeys(a.passage_id for a in anns))
                target_passages = [dev_by_id[pid] for pid in target_ids]
                preds = fold_ret.predict_skill(
                    target_passages, skill, threshold=0.5, query_mode=query_mode
                )
                score_map = {pred.passage_id: float(pred.score) for pred in preds}
                for ann in anns:
                    dev_scores_all.append(score_map[ann.passage_id])
                    dev_labels_all.append(int(ann.label))
    else:
        for skill_id, anns in sorted(dev_ann_by_skill.items()):
            skill = skills_by_id[skill_id]
            target_ids = list(dict.fromkeys(a.passage_id for a in anns))
            target_passages = [dev_by_id[pid] for pid in target_ids]
            preds = retriever.predict_skill(
                target_passages, skill, threshold=0.5, query_mode=query_mode
            )
            score_map = {pred.passage_id: float(pred.score) for pred in preds}
            for ann in anns:
                dev_scores_all.append(score_map[ann.passage_id])
                dev_labels_all.append(int(ann.label))

    dev_threshold = tune_threshold_on_dev(
        np.asarray(dev_scores_all, dtype=float),
        np.asarray(dev_labels_all, dtype=int),
    )

    # 2. Score eval split (Task A + Task B) using dev_threshold
    eval_keys: list[tuple[str, str]] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    scores_out: list[float] = []
    explicitness: list[str] = []
    group_ids: list[str] = []

    rankings_by_query: dict[str, list[int]] = {}
    total_relevant_by_query: dict[str, int] = {}
    ideal_by_query: dict[str, list[int]] = {}

    query_latencies_ms: list[float] = []

    for skill_id, anns in sorted(eval_ann_by_skill.items()):
        skill = skills_by_id[skill_id]
        target_ids = list(dict.fromkeys(a.passage_id for a in anns))
        target_passages = [eval_by_id[pid] for pid in target_ids]

        t0 = perf_counter()
        preds = retriever.predict_skill(
            target_passages, skill, threshold=dev_threshold, query_mode=query_mode
        )
        query_latencies_ms.append((perf_counter() - t0) * 1000.0)

        pred_map = {pred.passage_id: pred for pred in preds}
        grade_map: dict[str, int] = {}
        for ann in anns:
            grade = int(ann.relevance_grade) if ann.relevance_grade > 0 else int(ann.label)
            grade_map[ann.passage_id] = max(grade_map.get(ann.passage_id, 0), grade)
            pred = pred_map[ann.passage_id]
            eval_keys.append((ann.skill_id, ann.passage_id))
            y_true.append(int(ann.label))
            y_pred.append(1 if float(pred.score) >= dev_threshold else 0)
            scores_out.append(float(pred.score))
            explicitness.append(str(ann.evidence_explicitness))
            group_ids.append(str(ann.resume_id))

        total_rel = sum(1 for g in grade_map.values() if g > 0)
        if total_rel > 0:
            ranked_grades = [grade_map.get(pred.passage_id, 0) for pred in preds]
            rankings_by_query[skill_id] = ranked_grades
            total_relevant_by_query[skill_id] = total_rel
            ideal_by_query[skill_id] = list(grade_map.values())

    cls_metrics = compute_classification_metrics(y_true, y_pred, explicitness=explicitness)
    ret_metrics = compute_retrieval_metrics(
        rankings_by_query,
        total_relevant_by_query,
        k_values=k_values,
        ideal_relevances_by_query=ideal_by_query,
    )

    provenance = getattr(retriever, "corpus_provenance", None)
    is_smoke_model = provenance == IN_DOMAIN_SMOKE_PROVENANCE

    return {
        "dev_threshold": dev_threshold,
        "classification": cls_metrics,
        "retrieval": ret_metrics,
        "eval_keys": eval_keys,
        "y_true": y_true,
        "y_pred": y_pred,
        "scores": scores_out,
        "explicitness": explicitness,
        "group_ids": group_ids,
        "latency_ms_per_query": (
            round(float(sum(query_latencies_ms) / len(query_latencies_ms)), 3)
            if query_latencies_ms
            else 0.0
        ),
        "corpus_provenance": provenance,
        "is_smoke_model": is_smoke_model,
    }


def _paired_delta_bootstrap(
    base_arm: dict[str, Any],
    var_arm: dict[str, Any],
    n_resamples: int,
    ci_level: float,
    seed: int,
) -> dict[str, float]:
    """Paired cluster bootstrap on Macro-F1 delta resampling whole résumés."""
    group_ids = base_arm["group_ids"]
    y_true = base_arm["y_true"]
    y_pred_base = base_arm["y_pred"]
    y_pred_var = var_arm["y_pred"]
    if not group_ids or len(y_pred_base) != len(y_pred_var):
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0, "n_groups": 0.0}

    def delta_fn(indices: list[int]) -> float:
        yt = [y_true[i] for i in indices]
        yb = [y_pred_base[i] for i in indices]
        yv = [y_pred_var[i] for i in indices]
        m_b = compute_classification_metrics(yt, yb)["macro_f1"]
        m_v = compute_classification_metrics(yt, yv)["macro_f1"]
        return float(m_v - m_b)

    return grouped_bootstrap_ci(
        group_ids=group_ids,
        metric_fn=delta_fn,
        n_resamples=n_resamples,
        ci_level=ci_level,
        seed=seed,
    )


def _pending_record(
    spec: dict[str, Any],
    label_source: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "ablation_id": spec["ablation_id"],
        "title": spec["title"],
        "controlled_factor": spec["controlled_factor"],
        "baseline_model": spec["baseline_model"],
        "baseline_query_mode": spec["baseline_query_mode"],
        "baseline_label": f"{spec['baseline_model']}[{spec['baseline_query_mode']}]",
        "variant_model": spec["variant_model"],
        "variant_query_mode": spec["variant_query_mode"],
        "variant_label": f"{spec['variant_model']}[{spec['variant_query_mode']}]",
        "label_source": label_source,
        "execution_status": "pending",
        "baseline_macro_f1": None,
        "variant_macro_f1": None,
        "delta_macro_f1": None,
        "delta_ci_low": None,
        "delta_ci_high": None,
        "baseline_implicit_recall": None,
        "variant_implicit_recall": None,
        "delta_implicit_recall": None,
        "baseline_mrr": None,
        "variant_mrr": None,
        "delta_mrr": None,
        "baseline_ndcg@5": None,
        "variant_ndcg@5": None,
        "delta_ndcg@5": None,
        "notes": reason,
    }


def run_ablation_study(
    dev_passages: list[PassageRecord],
    eval_passages: list[PassageRecord],
    dev_annotations: list[AnnotationRecord],
    eval_annotations: list[AnnotationRecord],
    skills: list[SkillDefinition],
    config: dict[str, Any] | None = None,
    include_neural: bool = True,
    include_reranker: bool = False,
    finetuned_checkpoint: str | Path | None = None,
    finetuned_is_smoke: bool = False,
    retriever_builder: Callable[..., BaseRetriever] | None = None,
    k_values: list[int] | None = None,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
    label_source: str = "silver_weak",
    specs: list[dict[str, Any]] | None = None,
    dev_folds: dict[str, int] | None = None,
    shared_dense: BaseRetriever | None = None,
    shared_reranker: Any | None = None,
) -> list[dict[str, Any]]:
    """Run controlled single-factor ablation comparisons and return structured records."""
    builder = retriever_builder or _default_build_retriever
    ks = list(k_values) if k_values is not None else [1, 3, 5, 10]
    skills_by_id = {s.skill_id: s for s in skills}
    active_specs = list(specs) if specs is not None else list(ABLATION_SPECS)

    # Cache fitted retrievers and evaluated arms so shared arms stay 100% consistent
    fitted_cache: dict[str, BaseRetriever] = {}
    if shared_dense is not None:
        fitted_cache["italian_biencoder"] = shared_dense
    arm_cache: dict[tuple[str, str], dict[str, Any]] = {}
    cached_reranker: Any = shared_reranker

    checkpoint_exists = bool(finetuned_checkpoint and Path(finetuned_checkpoint).exists())
    frozen_models = {
        "italian_biencoder",
        "multilingual_biencoder",
        "finetuned_italian_biencoder",
        "mlx_embedding",
    }

    def _build_fresh(model_name: str, **extra: Any) -> BaseRetriever:
        ckpt = finetuned_checkpoint if model_name == "finetuned_italian_biencoder" else None
        sig = inspect.signature(builder)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        kwargs: dict[str, Any] = {}
        if has_var_kw or "config" in sig.parameters:
            kwargs["config"] = config
        if ckpt is not None and (has_var_kw or "checkpoint_path" in sig.parameters):
            kwargs["checkpoint_path"] = ckpt
        if has_var_kw:
            kwargs.update(extra)
        return builder(model_name, **kwargs)

    def _get_shared_reranker() -> Any:
        nonlocal cached_reranker
        if cached_reranker is None and retriever_builder is None:
            from semantic_skill_explorer.models.neural import CrossEncoderReranker

            models_cfg = (config or {}).get("models", {})
            training_cfg = (config or {}).get("training", {})
            cached_reranker = CrossEncoderReranker(
                model_name_or_path=models_cfg.get(
                    "pretrained_reranker_model",
                    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                ),
                preferred_device=str(training_cfg.get("preferred_device", "auto")),
            )
        return cached_reranker

    def get_fitted_retriever(model_name: str) -> BaseRetriever:
        if model_name not in fitted_cache:
            extra: dict[str, Any] = {}
            if model_name in ("hybrid_rrf", "hybrid_rrf_rerank") and retriever_builder is None:
                extra["dense_retriever"] = get_fitted_retriever("italian_biencoder")
                if model_name == "hybrid_rrf_rerank":
                    extra["reranker"] = _get_shared_reranker()
                lex = _build_fresh("bm25").fit(dev_passages)
                extra["lexical_retriever"] = lex
                retriever = _build_fresh(model_name, **extra)
                retriever._passages = list(dev_passages)
                fitted_cache[model_name] = retriever
            else:
                retriever = _build_fresh(model_name)
                retriever.fit(dev_passages)
                fitted_cache[model_name] = retriever
        return fitted_cache[model_name]

    def get_arm(model_name: str, query_mode: str) -> dict[str, Any]:
        key = (model_name, query_mode)
        if key not in arm_cache:
            retriever = get_fitted_retriever(model_name)
            fold_factory: Callable[[list[PassageRecord]], BaseRetriever] | None = None
            if dev_folds:
                if model_name in frozen_models:
                    fold_factory = lambda _ps, r=retriever: r  # noqa: E731
                elif model_name in ("hybrid_rrf", "hybrid_rrf_rerank") and retriever_builder is None:
                    dense_ref = get_fitted_retriever("italian_biencoder")
                    reranker_ref = _get_shared_reranker() if model_name == "hybrid_rrf_rerank" else None

                    def _hybrid_fold(
                        ps: list[PassageRecord],
                        m: str = model_name,
                        d_ref: BaseRetriever = dense_ref,
                        rr_ref: Any = reranker_ref,
                    ) -> BaseRetriever:
                        bm25_fold = _build_fresh("bm25").fit(ps)
                        ret = _build_fresh(
                            m,
                            lexical_retriever=bm25_fold,
                            dense_retriever=d_ref,
                            reranker=rr_ref,
                        )
                        ret._passages = list(ps)
                        return ret

                    fold_factory = _hybrid_fold
                else:
                    fold_factory = lambda ps, m=model_name: _build_fresh(m).fit(ps)  # noqa: E731
            arm_cache[key] = _evaluate_arm(
                retriever=retriever,
                dev_passages=dev_passages,
                eval_passages=eval_passages,
                dev_annotations=dev_annotations,
                eval_annotations=eval_annotations,
                skills_by_id=skills_by_id,
                query_mode=query_mode,
                k_values=ks,
                dev_folds=dev_folds,
                fold_retriever_factory=fold_factory,
            )
            if model_name == "finetuned_italian_biencoder":
                fitted_cache.pop(model_name, None)
                release_accelerator_cache()
        return arm_cache[key]

    results: list[dict[str, Any]] = []

    for spec in active_specs:
        ablation_id = spec["ablation_id"]

        if spec.get("requires_neural") and not include_neural:
            results.append(
                _pending_record(
                    spec,
                    label_source,
                    "Skipped because include_neural=False (fast mode); re-run with --include-neural.",
                )
            )
            continue

        if spec.get("requires_reranker") and not include_reranker:
            results.append(
                _pending_record(
                    spec,
                    label_source,
                    "Skipped because include_reranker=False; re-run with --include-reranker.",
                )
            )
            continue

        if spec.get("requires_finetuned") and not checkpoint_exists:
            results.append(
                _pending_record(
                    spec,
                    label_source,
                    (
                        "Fine-tuned Italian bi-encoder checkpoint not yet trained. Run contrastive "
                        "training (e.g. RTX 4060 5-seed profile) to execute this comparison."
                    ),
                )
            )
            continue

        base_model = spec["baseline_model"]
        var_model = spec["variant_model"]
        base_qmode = spec["baseline_query_mode"]
        var_qmode = spec["variant_query_mode"]

        try:
            try:
                base_arm = get_arm(base_model, base_qmode)
            except Exception as exc:
                fallback_base = spec.get("fallback_baseline_model")
                if fallback_base:
                    logger.warning(
                        "Ablation %s: falling back baseline %s -> %s (%s)",
                        ablation_id,
                        base_model,
                        fallback_base,
                        exc,
                    )
                    base_model = fallback_base
                    base_arm = get_arm(base_model, base_qmode)
                else:
                    raise

            try:
                var_arm = get_arm(var_model, var_qmode)
            except Exception as exc:
                fallback_var = spec.get("fallback_variant_model")
                if fallback_var:
                    logger.warning(
                        "Ablation %s: falling back variant %s -> %s (%s)",
                        ablation_id,
                        var_model,
                        fallback_var,
                        exc,
                    )
                    var_model = fallback_var
                    var_arm = get_arm(var_model, var_qmode)
                else:
                    raise
        except Exception as exc:
            logger.warning("Ablation %s marked pending due to runtime error: %s", ablation_id, exc)
            results.append(
                _pending_record(
                    spec,
                    label_source,
                    f"Unavailable in current environment ({type(exc).__name__}: {exc}).",
                )
            )
            continue

        base_cls = base_arm["classification"]
        var_cls = var_arm["classification"]
        base_ret = base_arm["retrieval"]
        var_ret = var_arm["retrieval"]

        delta_ci = _paired_delta_bootstrap(
            base_arm=base_arm,
            var_arm=var_arm,
            n_resamples=n_bootstrap,
            ci_level=ci_level,
            seed=seed,
        )

        base_imp = base_cls["implicit_recall"]
        var_imp = var_cls["implicit_recall"]
        delta_imp = (
            round(float(var_imp - base_imp), 4)
            if (base_imp is not None and var_imp is not None)
            else None
        )

        is_smoke = bool(
            base_arm["is_smoke_model"]
            or var_arm["is_smoke_model"]
            or (spec.get("requires_finetuned") and finetuned_is_smoke)
        )
        exec_status = "smoke_test" if is_smoke else "real_executed"

        notes_parts: list[str] = []
        if base_arm["is_smoke_model"] or var_arm["is_smoke_model"]:
            notes_parts.append(
                "Word2Vec trained solely on small in-domain JobResQA corpus (smoke baseline; "
                "supply pretrained Italian vectors for production conclusions)."
            )
        if spec.get("requires_finetuned") and finetuned_is_smoke:
            notes_parts.append(
                "Evaluated against smoke-test contrastive checkpoint; full multi-seed RTX 4060 "
                "training remains pending."
            )

        record: dict[str, Any] = {
            "ablation_id": ablation_id,
            "title": spec["title"],
            "controlled_factor": spec["controlled_factor"],
            "baseline_model": base_model,
            "baseline_query_mode": base_qmode,
            "baseline_label": f"{base_model}[{base_qmode}]",
            "variant_model": var_model,
            "variant_query_mode": var_qmode,
            "variant_label": f"{var_model}[{var_qmode}]",
            "label_source": label_source,
            "execution_status": exec_status,
            "baseline_dev_threshold": round(float(base_arm["dev_threshold"]), 6),
            "variant_dev_threshold": round(float(var_arm["dev_threshold"]), 6),
            "baseline_macro_f1": round(float(base_cls["macro_f1"]), 4),
            "variant_macro_f1": round(float(var_cls["macro_f1"]), 4),
            "delta_macro_f1": round(float(var_cls["macro_f1"] - base_cls["macro_f1"]), 4),
            "delta_ci_low": round(float(delta_ci["ci_low"]), 4),
            "delta_ci_high": round(float(delta_ci["ci_high"]), 4),
            "delta_std": round(float(delta_ci["std"]), 4),
            "n_bootstrap_groups": int(delta_ci["n_groups"]),
            "baseline_implicit_recall": (
                round(float(base_imp), 4) if base_imp is not None else None
            ),
            "variant_implicit_recall": (
                round(float(var_imp), 4) if var_imp is not None else None
            ),
            "delta_implicit_recall": delta_imp,
            "baseline_mrr": round(float(base_ret.get("mrr", 0.0)), 4),
            "variant_mrr": round(float(var_ret.get("mrr", 0.0)), 4),
            "delta_mrr": round(
                float(var_ret.get("mrr", 0.0) - base_ret.get("mrr", 0.0)), 4
            ),
            "baseline_ndcg@5": round(float(base_ret.get("ndcg@5", 0.0)), 4),
            "variant_ndcg@5": round(float(var_ret.get("ndcg@5", 0.0)), 4),
            "delta_ndcg@5": round(
                float(var_ret.get("ndcg@5", 0.0) - base_ret.get("ndcg@5", 0.0)), 4
            ),
            "notes": " ".join(notes_parts),
        }

        # Optional secondary dense comparison for synonyms_vs_indicators when neural enabled
        secondary_neural = spec.get("secondary_neural_model")
        if secondary_neural and include_neural:
            try:
                dense_base = get_arm(secondary_neural, base_qmode)
                dense_var = get_arm(secondary_neural, var_qmode)
                record["secondary_dense_comparison"] = {
                    "model_name": secondary_neural,
                    "baseline_macro_f1": round(float(dense_base["classification"]["macro_f1"]), 4),
                    "variant_macro_f1": round(float(dense_var["classification"]["macro_f1"]), 4),
                    "delta_macro_f1": round(
                        float(
                            dense_var["classification"]["macro_f1"]
                            - dense_base["classification"]["macro_f1"]
                        ),
                        4,
                    ),
                    "baseline_mrr": round(float(dense_base["retrieval"].get("mrr", 0.0)), 4),
                    "variant_mrr": round(float(dense_var["retrieval"].get("mrr", 0.0)), 4),
                    "delta_mrr": round(
                        float(
                            dense_var["retrieval"].get("mrr", 0.0)
                            - dense_base["retrieval"].get("mrr", 0.0)
                        ),
                        4,
                    ),
                }
            except Exception as exc:
                logger.info("Skipping secondary dense comparison for %s: %s", ablation_id, exc)

        results.append(record)

    return results

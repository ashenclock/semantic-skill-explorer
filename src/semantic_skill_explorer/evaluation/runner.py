"""Reproducible evaluation suite for Task A (classification), Task B (retrieval), ablations, and figures.

Scientific guardrails enforced throughout:
- Zero-leakage partitions verified via `SplitManifest` (connected components of résumés & JDs).
- Threshold tuning happens STRICTLY on `dev_cv` (5-fold StratifiedGroupKFold), NEVER on `test_heldout`.
- Label provenance (`human_gold` vs `silver_weak`) is stamped explicitly on EVERY output record & CSV row.
- Unexecuted or missing components (e.g., untrained checkpoints, optional reranker) are honestly marked
  `pending`; small-corpus Word2Vec & capped contrastive runs are marked `smoke_test`.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import (
    generate_silver_annotations,
    load_annotations_csv,
    split_gold_and_silver,
)
from semantic_skill_explorer.data.splits import load_split_manifest, verify_zero_leakage
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.evaluation.ablations import run_ablation_study
from semantic_skill_explorer.evaluation.calibration import (
    PerSkillCalibrator,
    compute_calibration_metrics,
    select_operating_points_on_dev,
)
from semantic_skill_explorer.evaluation.figures import (
    plot_ablation_chart,
    plot_confusion_matrices,
    plot_latency_vs_quality,
    plot_model_comparison,
    plot_training_curve,
)
from semantic_skill_explorer.evaluation.metrics import (
    build_error_analysis,
    compute_classification_metrics,
    compute_retrieval_metrics,
    grouped_bootstrap_ci,
    tune_threshold_on_dev,
)
from semantic_skill_explorer.models.base import BaseRetriever
from semantic_skill_explorer.models.contrastive import (
    ContrastiveTrainConfig,
    build_verified_contrastive_pairs,
    train_contrastive_biencoder,
)
from semantic_skill_explorer.models.hardware import detect_hardware, release_accelerator_cache
from semantic_skill_explorer.models.mlx_backend import is_mlx_embeddings_available
from semantic_skill_explorer.models.registry import (
    RESEARCH_MODELS,
    UNIVERSITY_MODELS,
    build_retriever,
    get_model_track,
)
from semantic_skill_explorer.models.word2vec import IN_DOMAIN_SMOKE_PROVENANCE
from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    ExperimentRecord,
    PassageRecord,
    QAExample,
    SkillDefinition,
    SplitManifest,
    TrainingRunSummary,
)

logger = logging.getLogger(__name__)

NEURAL_MODELS: frozenset[str] = frozenset(
    {
        "italian_biencoder",
        "multilingual_biencoder",
        "finetuned_italian_biencoder",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
        "mlx_embedding",
    }
)
FROZEN_DENSE_MODELS: frozenset[str] = frozenset(
    {"italian_biencoder", "multilingual_biencoder", "mlx_embedding", "finetuned_italian_biencoder"}
)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _load_passages(processed_dir: Path) -> list[PassageRecord]:
    passages_path = processed_dir / "passages.json"
    if not passages_path.exists():
        raise FileNotFoundError(
            f"Processed passages not found at {passages_path}. Run `python scripts/prepare_dataset.py` first."
        )
    raw = json.loads(passages_path.read_text(encoding="utf-8"))
    return [PassageRecord.model_validate(item) for item in raw]


def _load_qa_examples_optional(processed_dir: Path) -> list[QAExample]:
    qa_path = processed_dir / "qa_examples.json"
    if not qa_path.exists():
        return []
    raw = json.loads(qa_path.read_text(encoding="utf-8"))
    return [QAExample.model_validate(item) for item in raw]


def _load_active_annotations(
    annotations_dir: Path,
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
) -> tuple[list[AnnotationRecord], str]:
    """Load human_gold annotations when non-empty; otherwise fall back honestly to silver_weak."""
    gold_path = annotations_dir / "human_gold_annotations.csv"
    if gold_path.exists():
        loaded_gold_file = load_annotations_csv(gold_path)
        gold_only, _ = split_gold_and_silver(loaded_gold_file)
        if gold_only:
            return gold_only, "human_gold"

    silver_path = annotations_dir / "silver_labels.csv"
    if silver_path.exists():
        loaded_silver_file = load_annotations_csv(silver_path)
        _, silver_only = split_gold_and_silver(loaded_silver_file)
        if silver_only:
            return silver_only, "silver_weak"

    generated = generate_silver_annotations(passages=passages, skills=skills)
    return generated, "silver_weak"


def _compute_classification_cis(
    group_ids: list[str],
    y_true: list[int],
    y_pred: list[int],
    explicitness: list[str],
    n_resamples: int,
    ci_level: float,
    seed: int,
) -> dict[str, dict[str, float]]:
    if not group_ids:
        return {}

    def macro_f1_fn(indices: list[int]) -> float:
        yt = [y_true[i] for i in indices]
        yp = [y_pred[i] for i in indices]
        return float(compute_classification_metrics(yt, yp)["macro_f1"])

    cis: dict[str, dict[str, float]] = {
        "macro_f1": grouped_bootstrap_ci(
            group_ids=group_ids,
            metric_fn=macro_f1_fn,
            n_resamples=n_resamples,
            ci_level=ci_level,
            seed=seed,
        )
    }

    has_implicit = any(
        int(t) == 1 and str(e).lower() == "implicit" for t, e in zip(y_true, explicitness)
    )
    if has_implicit:

        def implicit_rec_fn(indices: list[int]) -> float:
            yt = [y_true[i] for i in indices]
            yp = [y_pred[i] for i in indices]
            ex = [explicitness[i] for i in indices]
            val = compute_classification_metrics(yt, yp, explicitness=ex)["implicit_recall"]
            return float(val) if val is not None else 0.0

        cis["implicit_recall"] = grouped_bootstrap_ci(
            group_ids=group_ids,
            metric_fn=implicit_rec_fn,
            n_resamples=n_resamples,
            ci_level=ci_level,
            seed=seed + 1,
        )

    return cis


def _evaluate_dev_cv(
    model_name: str,
    dev_passages: list[PassageRecord],
    dev_annotations: list[AnnotationRecord],
    manifest: SplitManifest,
    skills: list[SkillDefinition],
    cfg: dict[str, Any],
    k_values: list[int],
    query_mode: str = "full_indicators",
    checkpoint_path: str | Path | None = None,
    shared_dense: BaseRetriever | None = None,
) -> dict[str, Any]:
    """Run leakage-free 5-fold StratifiedGroupKFold CV on dev and tune threshold strictly on dev OOF."""
    skills_by_id = {s.skill_id: s for s in skills}
    folds = sorted(set(manifest.dev_folds.values()))
    dev_by_id = {p.passage_id: p for p in dev_passages}

    build_kwargs: dict[str, Any] = {}
    if checkpoint_path is not None and model_name == "finetuned_italian_biencoder":
        build_kwargs["checkpoint_path"] = str(checkpoint_path)

    # Frozen pretrained dense models learn zero parameters during fit(), so we can encode dev
    # passages once without cross-fold leakage and slice per validation fold in O(1).
    frozen_retriever: BaseRetriever | None = None
    if model_name in FROZEN_DENSE_MODELS:
        frozen_retriever = (
            shared_dense
            if shared_dense is not None
            else build_retriever(model_name, config=cfg, **build_kwargs)
        )
        frozen_retriever.fit(dev_passages)

    oof_scores: list[float] = []
    oof_y_true: list[int] = []
    oof_explicitness: list[str] = []
    oof_group_ids: list[str] = []
    oof_skill_ids: list[str] = []
    oof_latencies_ms: list[float] = []

    fold_retrieval_metrics: list[dict[str, float]] = []
    provenance: str | None = None

    for fold_idx in folds:
        val_resume_ids = {rid for rid, f in manifest.dev_folds.items() if f == fold_idx}
        train_fold_passages = [p for p in dev_passages if p.resume_id not in val_resume_ids]
        val_fold_passages = [p for p in dev_passages if p.resume_id in val_resume_ids]
        val_fold_anns = [a for a in dev_annotations if a.resume_id in val_resume_ids]
        if not val_fold_passages or not val_fold_anns:
            continue

        if frozen_retriever is not None:
            retriever = frozen_retriever
        elif model_name in ("hybrid_rrf", "hybrid_rrf_rerank") and shared_dense is not None:
            # Fit BM25 strictly on train fold; reuse frozen pretrained dense index safely
            bm25_fold = build_retriever("bm25", config=cfg)
            bm25_fold.fit(train_fold_passages)
            retriever = build_retriever(
                model_name,
                config=cfg,
                lexical_retriever=bm25_fold,
                dense_retriever=shared_dense,
            )
            retriever._passages = list(train_fold_passages)
        else:
            retriever = build_retriever(model_name, config=cfg, **build_kwargs)
            retriever.fit(train_fold_passages)

        if provenance is None:
            provenance = getattr(retriever, "corpus_provenance", None)

        ann_by_skill: dict[str, list[AnnotationRecord]] = defaultdict(list)
        for ann in val_fold_anns:
            if ann.passage_id in dev_by_id and ann.skill_id in skills_by_id:
                ann_by_skill[ann.skill_id].append(ann)

        fold_rankings: dict[str, list[int]] = {}
        fold_total_rel: dict[str, int] = {}
        fold_ideal: dict[str, list[int]] = {}

        for skill_id, anns in sorted(ann_by_skill.items()):
            skill = skills_by_id[skill_id]
            target_ids = list(dict.fromkeys(a.passage_id for a in anns))
            target_passages = [dev_by_id[pid] for pid in target_ids]

            t0 = perf_counter()
            preds = retriever.predict_skill(
                target_passages, skill, threshold=0.5, query_mode=query_mode
            )
            oof_latencies_ms.append((perf_counter() - t0) * 1000.0)

            pred_map = {pred.passage_id: pred for pred in preds}
            grade_map: dict[str, int] = {}
            for ann in anns:
                grade = int(ann.relevance_grade) if ann.relevance_grade > 0 else int(ann.label)
                grade_map[ann.passage_id] = max(grade_map.get(ann.passage_id, 0), grade)
                oof_scores.append(float(pred_map[ann.passage_id].score))
                oof_y_true.append(int(ann.label))
                oof_explicitness.append(str(ann.evidence_explicitness))
                oof_group_ids.append(str(ann.resume_id))
                oof_skill_ids.append(str(ann.skill_id))

            total_rel = sum(1 for g in grade_map.values() if g > 0)
            if total_rel > 0:
                fold_rankings[skill_id] = [grade_map.get(pred.passage_id, 0) for pred in preds]
                fold_total_rel[skill_id] = total_rel
                fold_ideal[skill_id] = list(grade_map.values())

        if fold_rankings:
            fold_retrieval_metrics.append(
                compute_retrieval_metrics(
                    fold_rankings,
                    fold_total_rel,
                    k_values=k_values,
                    ideal_relevances_by_query=fold_ideal,
                )
            )

    # STRICT dev-only threshold tuning + out-of-fold probabilistic calibration (Platt per skill)
    oof_scores_arr = np.asarray(oof_scores, dtype=float)
    oof_y_arr = np.asarray(oof_y_true, dtype=int)
    dev_threshold = tune_threshold_on_dev(oof_scores_arr, oof_y_arr)
    calibrator = PerSkillCalibrator(method="platt").fit(oof_scores_arr, oof_y_arr, oof_skill_ids)
    oof_probs = calibrator.predict_proba(oof_scores_arr, oof_skill_ids)
    cal_metrics = compute_calibration_metrics(oof_y_arr, oof_probs, raw_scores=oof_scores_arr)
    dev_operating_points = select_operating_points_on_dev(
        dev_probs=oof_probs,
        dev_y=oof_y_arr,
        eval_explicitness=oof_explicitness,
    )

    oof_y_pred = [1 if s >= dev_threshold else 0 for s in oof_scores]
    cls_metrics = compute_classification_metrics(
        oof_y_true, oof_y_pred, explicitness=oof_explicitness
    )
    cls_metrics["dev_threshold"] = round(float(dev_threshold), 6)
    cls_metrics["pr_auc"] = round(float(cal_metrics["pr_auc"]), 6)
    cls_metrics["brier_score"] = round(float(cal_metrics["brier_score"]), 6)
    cls_metrics["ece"] = round(float(cal_metrics["ece"]), 6)
    cls_metrics["f2_recall_pos"] = dev_operating_points["high_recall_f2"]["recall_pos"]
    cls_metrics["f2_implicit_recall"] = dev_operating_points["high_recall_f2"]["implicit_recall"]
    cls_metrics["operating_points"] = dev_operating_points

    # Average retrieval metrics across folds
    ret_metrics: dict[str, float] = {}
    if fold_retrieval_metrics:
        keys = [k for k in fold_retrieval_metrics[0].keys() if k != "num_queries"]
        for key in keys:
            ret_metrics[key] = float(
                sum(fm[key] for fm in fold_retrieval_metrics) / len(fold_retrieval_metrics)
            )
        ret_metrics["n_folds"] = float(len(fold_retrieval_metrics))
    else:
        ret_metrics = compute_retrieval_metrics({}, {}, k_values=k_values)

    return {
        "dev_threshold": dev_threshold,
        "calibrator": calibrator,
        "oof_probs": oof_probs,
        "oof_y_arr": oof_y_arr,
        "classification": cls_metrics,
        "retrieval": ret_metrics,
        "y_true": oof_y_true,
        "y_pred": oof_y_pred,
        "explicitness": oof_explicitness,
        "group_ids": oof_group_ids,
        "latency_ms_per_query": (
            round(float(sum(oof_latencies_ms) / len(oof_latencies_ms)), 3)
            if oof_latencies_ms
            else 0.0
        ),
        "corpus_provenance": provenance,
        "frozen_retriever": frozen_retriever,
    }


def _evaluate_test_heldout(
    model_name: str,
    dev_passages: list[PassageRecord],
    test_passages: list[PassageRecord],
    test_annotations: list[AnnotationRecord],
    skills: list[SkillDefinition],
    dev_threshold: float,
    cfg: dict[str, Any],
    k_values: list[int],
    query_mode: str = "full_indicators",
    checkpoint_path: str | Path | None = None,
    shared_dense: BaseRetriever | None = None,
    fitted_bm25: BaseRetriever | None = None,
    calibrator: PerSkillCalibrator | None = None,
    dev_oof_probs: np.ndarray | None = None,
    dev_oof_y: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit strictly on dev_passages and evaluate once on test_heldout using dev_threshold."""
    skills_by_id = {s.skill_id: s for s in skills}
    test_by_id = {p.passage_id: p for p in test_passages}

    build_kwargs: dict[str, Any] = {}
    if checkpoint_path is not None and model_name == "finetuned_italian_biencoder":
        build_kwargs["checkpoint_path"] = str(checkpoint_path)

    if model_name in FROZEN_DENSE_MODELS and shared_dense is not None:
        retriever = shared_dense
    elif model_name in ("hybrid_rrf", "hybrid_rrf_rerank") and shared_dense is not None:
        lex = fitted_bm25 if fitted_bm25 is not None else build_retriever("bm25", config=cfg).fit(dev_passages)
        retriever = build_retriever(
            model_name,
            config=cfg,
            lexical_retriever=lex,
            dense_retriever=shared_dense,
        )
        retriever._passages = list(dev_passages)
    else:
        retriever = build_retriever(model_name, config=cfg, **build_kwargs)
        retriever.fit(dev_passages)

    ann_by_skill: dict[str, list[AnnotationRecord]] = defaultdict(list)
    for ann in test_annotations:
        if ann.passage_id in test_by_id and ann.skill_id in skills_by_id:
            ann_by_skill[ann.skill_id].append(ann)

    y_true: list[int] = []
    y_pred: list[int] = []
    raw_scores: list[float] = []
    skill_ids_eval: list[str] = []
    explicitness: list[str] = []
    group_ids: list[str] = []
    error_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    rankings_by_query: dict[str, list[int]] = {}
    total_relevant_by_query: dict[str, int] = {}
    ideal_by_query: dict[str, list[int]] = {}

    for skill_id, anns in sorted(ann_by_skill.items()):
        skill = skills_by_id[skill_id]
        target_ids = list(dict.fromkeys(a.passage_id for a in anns))
        target_passages = [test_by_id[pid] for pid in target_ids]

        t0 = perf_counter()
        preds = retriever.predict_skill(
            target_passages, skill, threshold=dev_threshold, query_mode=query_mode
        )
        latencies_ms.append((perf_counter() - t0) * 1000.0)

        pred_map = {pred.passage_id: pred for pred in preds}
        grade_map: dict[str, int] = {}
        for ann in anns:
            grade = int(ann.relevance_grade) if ann.relevance_grade > 0 else int(ann.label)
            grade_map[ann.passage_id] = max(grade_map.get(ann.passage_id, 0), grade)
            pred = pred_map[ann.passage_id]
            pred_label = 1 if float(pred.score) >= dev_threshold else 0

            y_true.append(int(ann.label))
            y_pred.append(pred_label)
            raw_scores.append(float(pred.score))
            skill_ids_eval.append(str(ann.skill_id))
            explicitness.append(str(ann.evidence_explicitness))
            group_ids.append(str(ann.resume_id))
            error_records.append(
                {
                    "passage_id": ann.passage_id,
                    "resume_id": ann.resume_id,
                    "skill_id": skill_id,
                    "model_name": model_name,
                    "y_true": int(ann.label),
                    "y_pred": pred_label,
                    "score": float(pred.score),
                    "explicitness": str(ann.evidence_explicitness),
                    "matched_terms": list(pred.matched_terms),
                    "text_snippet": test_by_id[ann.passage_id].text[:280],
                }
            )

        total_rel = sum(1 for g in grade_map.values() if g > 0)
        if total_rel > 0:
            rankings_by_query[skill_id] = [grade_map.get(pred.passage_id, 0) for pred in preds]
            total_relevant_by_query[skill_id] = total_rel
            ideal_by_query[skill_id] = list(grade_map.values())

    cls_metrics = compute_classification_metrics(y_true, y_pred, explicitness=explicitness)
    cls_metrics["dev_threshold"] = round(float(dev_threshold), 6)
    test_operating_points: dict[str, Any] = {}
    if calibrator is not None and raw_scores:
        raw_arr = np.asarray(raw_scores, dtype=float)
        y_arr = np.asarray(y_true, dtype=int)
        test_probs = calibrator.predict_proba(raw_arr, skill_ids_eval)
        cal_m = compute_calibration_metrics(y_arr, test_probs, raw_scores=raw_arr)
        cls_metrics["pr_auc"] = round(float(cal_m["pr_auc"]), 6)
        cls_metrics["brier_score"] = round(float(cal_m["brier_score"]), 6)
        cls_metrics["ece"] = round(float(cal_m["ece"]), 6)
        if dev_oof_probs is not None and dev_oof_y is not None:
            test_operating_points = select_operating_points_on_dev(
                dev_probs=dev_oof_probs,
                dev_y=dev_oof_y,
                eval_probs=test_probs,
                eval_y=y_arr,
                eval_explicitness=explicitness,
            )
            cls_metrics["f2_recall_pos"] = test_operating_points["high_recall_f2"]["recall_pos"]
            cls_metrics["f2_implicit_recall"] = test_operating_points["high_recall_f2"]["implicit_recall"]
            cls_metrics["operating_points"] = test_operating_points
    ret_metrics = compute_retrieval_metrics(
        rankings_by_query,
        total_relevant_by_query,
        k_values=k_values,
        ideal_relevances_by_query=ideal_by_query,
    )

    return {
        "classification": cls_metrics,
        "retrieval": ret_metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "explicitness": explicitness,
        "group_ids": group_ids,
        "error_records": error_records,
        "latency_ms_per_query": (
            round(float(sum(latencies_ms) / len(latencies_ms)), 3) if latencies_ms else 0.0
        ),
        "corpus_provenance": getattr(retriever, "corpus_provenance", None),
        "fitted_retriever": retriever,
    }


def _run_contrastive_smoke(
    dev_passages: list[PassageRecord],
    dev_annotations: list[AnnotationRecord],
    manifest: SplitManifest,
    skills: list[SkillDefinition],
    cfg: dict[str, Any],
) -> tuple[TrainingRunSummary, Path | None]:
    """Run leakage-free contrastive fine-tuning smoke test strictly inside dev folds."""
    training_cfg = cfg.get("training", {})
    models_cfg = cfg.get("models", {})
    ckpt_root = resolve_path(training_cfg.get("checkpoint_dir", "models/checkpoints"))
    smoke_dir = ckpt_root / "finetuned_italian_biencoder_smoke"

    # Use fold 0 as dev validation and folds 1..4 as dev training — ZERO test leakage!
    val_rids = {rid for rid, fold in manifest.dev_folds.items() if fold == 0}
    train_rids = {rid for rid, fold in manifest.dev_folds.items() if fold != 0}
    seed = int((training_cfg.get("seeds") or [42])[0])

    train_pairs = build_verified_contrastive_pairs(
        passages=dev_passages,
        skills=skills,
        annotations=dev_annotations,
        allowed_resume_ids=train_rids,
        max_neg_per_pos=2,
        seed=seed,
    )
    val_pairs = build_verified_contrastive_pairs(
        passages=dev_passages,
        skills=skills,
        annotations=dev_annotations,
        allowed_resume_ids=val_rids,
        max_neg_per_pos=2,
        seed=seed,
    )

    # Cap validation pairs for fast smoke test while preserving real validation signal
    val_pairs_smoke = val_pairs[:64]
    max_steps = int(training_cfg.get("smoke_test_max_steps", 6))

    train_cfg = ContrastiveTrainConfig(
        base_model=models_cfg.get(
            "pretrained_italian_model", "nickprock/sentence-bert-base-italian-xxl-uncased"
        ),
        output_dir=str(smoke_dir),
        preferred_device=str(training_cfg.get("preferred_device", "auto")),
        mixed_precision=str(training_cfg.get("mixed_precision", "auto")),
        batch_size=min(8, int(training_cfg.get("batch_size", 8))),
        gradient_accumulation_steps=max(1, min(2, int(training_cfg.get("gradient_accumulation_steps", 4)))),
        max_seq_length=min(192, int(training_cfg.get("max_seq_length", 256))),
        gradient_checkpointing=bool(training_cfg.get("gradient_checkpointing", True)),
        learning_rate=float(training_cfg.get("learning_rate", 2e-5)),
        epochs=1,
        early_stopping_patience=1,
        seed=seed,
        max_steps=max_steps,
    )

    try:
        summary = train_contrastive_biencoder(
            train_pairs=train_pairs,
            val_pairs=val_pairs_smoke,
            cfg=train_cfg,
            is_smoke_test=True,
        )
        ckpt = Path(summary.checkpoint_path) if summary.checkpoint_path else None
        return summary, ckpt
    except Exception as exc:
        logger.warning("Contrastive smoke test failed gracefully: %s", exc)
        hw = detect_hardware(train_cfg.preferred_device)
        return (
            TrainingRunSummary(
                run_id="smoke_pending",
                status="pending",
                model_name=train_cfg.base_model,
                device=hw.selected_torch_device,
                mixed_precision=train_cfg.mixed_precision,
                seed=seed,
                train_pairs_count=len(train_pairs),
                val_pairs_count=len(val_pairs_smoke),
                batch_size=train_cfg.batch_size,
                gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
                max_seq_length=train_cfg.max_seq_length,
                gradient_checkpointing=train_cfg.gradient_checkpointing,
                epochs_completed=0,
                steps_completed=0,
                elapsed_seconds=0.0,
                notes=f"Contrastive smoke test could not execute ({type(exc).__name__}: {exc}).",
            ),
            None,
        )


def _flatten_experiment_record(rec: ExperimentRecord) -> dict[str, Any]:
    row: dict[str, Any] = {
        "experiment_id": rec.experiment_id,
        "task": rec.task,
        "track": rec.track,
        "model_name": rec.model_name,
        "split": rec.split,
        "label_source": rec.label_source,
        "execution_status": rec.execution_status,
        "latency_ms_per_query": rec.latency_ms_per_query,
        "hardware": rec.hardware,
        "seed": rec.seed,
        "notes": rec.notes,
    }
    for k, v in rec.metrics.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            row[k] = v
    for metric_name, ci in rec.confidence_intervals.items():
        row[f"{metric_name}_ci_low"] = ci.get("ci_low")
        row[f"{metric_name}_ci_high"] = ci.get("ci_high")
    return row


def run_evaluation_suite(
    config_path: str | Path | None = None,
    include_neural: bool = True,
    include_reranker: bool = False,
    run_training_smoke: bool = True,
    eval_on_test: bool = True,
    bootstrap_resamples: int | None = None,
) -> dict[str, Any]:
    """Execute the full leakage-free Italian skill evidence evaluation suite and persist outputs."""
    cfg = load_config(config_path)
    ds_cfg = cfg["dataset"]
    eval_cfg = cfg["evaluation"]
    training_cfg = cfg["training"]

    processed_dir = resolve_path(ds_cfg["processed_dir"])
    annotations_dir = resolve_path(ds_cfg["annotations_dir"])
    taxonomy_path = resolve_path(cfg["taxonomy"]["path"])
    results_dir = resolve_path(eval_cfg.get("results_dir", "results/experiments"))
    figures_dir = resolve_path(eval_cfg.get("figures_dir", "results/figures"))
    ckpt_dir = resolve_path(training_cfg.get("checkpoint_dir", "models/checkpoints"))

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hardware telemetry snapshot
    hw_snapshot = detect_hardware(str(training_cfg.get("preferred_device", "auto")))
    hw_label = (
        f"{hw_snapshot.selected_torch_device}"
        + (f" ({hw_snapshot.cuda_device_name})" if hw_snapshot.cuda_device_name else "")
        + (f" + MLX {hw_snapshot.mlx_version}" if hw_snapshot.mlx_available else "")
    )
    _write_json(results_dir / "hardware_snapshot.json", hw_snapshot.model_dump())

    # 2. Load data, zero-leakage split manifest, taxonomy, and annotations
    passages = _load_passages(processed_dir)
    manifest = load_split_manifest(processed_dir / "splits.json")
    skills = load_taxonomy(taxonomy_path)
    qa_examples = _load_qa_examples_optional(processed_dir)
    if qa_examples:
        verify_zero_leakage(manifest, qa_examples, passages=passages)

    annotations, label_source = _load_active_annotations(annotations_dir, passages, skills)
    dev_resume_set = set(manifest.dev_resume_ids)
    test_resume_set = set(manifest.test_resume_ids)

    dev_passages = [p for p in passages if p.resume_id in dev_resume_set]
    test_passages = [p for p in passages if p.resume_id in test_resume_set]
    dev_annotations = [a for a in annotations if a.resume_id in dev_resume_set]
    test_annotations = [a for a in annotations if a.resume_id in test_resume_set]

    k_values = [int(k) for k in eval_cfg.get("top_k_values", [1, 3, 5, 10])]
    n_boot = (
        int(bootstrap_resamples)
        if bootstrap_resamples is not None
        else int(eval_cfg.get("bootstrap_resamples", 1000))
    )
    ci_level = float(eval_cfg.get("bootstrap_ci_level", 0.95))
    seed = int(ds_cfg.get("split_seed", 42))

    # 3. Optional contrastive training smoke test (strictly on dev folds)
    full_ckpt_path = ckpt_dir / "finetuned_italian_biencoder"
    has_full_ckpt = (full_ckpt_path / "config.json").exists()
    smoke_summary: TrainingRunSummary | None = None
    smoke_ckpt_path: Path | None = None

    existing_smoke_dir = ckpt_dir / "finetuned_italian_biencoder_smoke"
    existing_smoke_summary_path = results_dir / "training_smoke_summary.json"

    if run_training_smoke and include_neural:
        smoke_summary, smoke_ckpt_path = _run_contrastive_smoke(
            dev_passages=dev_passages,
            dev_annotations=dev_annotations,
            manifest=manifest,
            skills=skills,
            cfg=cfg,
        )
    elif (
        include_neural
        and (existing_smoke_dir / "config.json").exists()
        and existing_smoke_summary_path.exists()
    ):
        prev_payload = json.loads(existing_smoke_summary_path.read_text(encoding="utf-8"))
        smoke_summary = TrainingRunSummary.model_validate(prev_payload["smoke_test_run"])
        smoke_ckpt_path = existing_smoke_dir
    else:
        smoke_summary = TrainingRunSummary(
            run_id="smoke_skipped",
            status="pending",
            model_name=cfg["models"].get(
                "pretrained_italian_model", "nickprock/sentence-bert-base-italian-xxl-uncased"
            ),
            device=hw_snapshot.selected_torch_device,
            mixed_precision=str(training_cfg.get("mixed_precision", "auto")),
            seed=seed,
            train_pairs_count=0,
            val_pairs_count=0,
            batch_size=int(training_cfg.get("batch_size", 8)),
            gradient_accumulation_steps=int(training_cfg.get("gradient_accumulation_steps", 4)),
            max_seq_length=int(training_cfg.get("max_seq_length", 256)),
            gradient_checkpointing=bool(training_cfg.get("gradient_checkpointing", True)),
            epochs_completed=0,
            steps_completed=0,
            elapsed_seconds=0.0,
            notes=(
                "Contrastive smoke test skipped (--fast / --no-smoke-train). "
                "Full 5-seed RTX 4060 training remains pending."
            ),
        )

    training_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label_source": label_source,
        "smoke_test_run": smoke_summary.model_dump(),
        "full_rtx4060_5seed_run": {
            "status": "completed" if has_full_ckpt else "pending",
            "config_profile": "configs/rtx4060_8gb.yaml",
            "planned_seeds": [42, 101, 202, 303, 404],
            "checkpoint_path": str(full_ckpt_path) if has_full_ckpt else None,
            "notes": (
                "Full checkpoint present."
                if has_full_ckpt
                else "Pending execution on NVIDIA RTX 4060 8 GB (5 seeds); smoke test measures local pipeline feasibility only."
            ),
        },
    }
    _write_json(results_dir / "training_smoke_summary.json", training_payload)

    active_finetuned_ckpt: Path | None = None
    finetuned_is_smoke = False
    if has_full_ckpt:
        active_finetuned_ckpt = full_ckpt_path
    elif smoke_ckpt_path is not None and (smoke_ckpt_path / "config.json").exists():
        active_finetuned_ckpt = smoke_ckpt_path
        finetuned_is_smoke = True

    # 4. Evaluate ALL University Track + Research Track models on identical partitions
    ordered_models = list(cfg["models"].get("university_track", list(UNIVERSITY_MODELS))) + list(
        cfg["models"].get("research_track", list(RESEARCH_MODELS))
    )

    experiment_records: list[ExperimentRecord] = []
    error_analysis_by_model: dict[str, Any] = {}
    confusion_matrices_for_plot: dict[str, Any] = {}
    calibration_report_by_model: dict[str, Any] = {}

    shared_italian_dense: BaseRetriever | None = None
    fitted_bm25_dev: BaseRetriever | None = None

    for model_name in ordered_models:
        track = get_model_track(model_name)

        # Honest pending checks before running model
        pending_reason: str | None = None
        if model_name in NEURAL_MODELS and not include_neural:
            pending_reason = "Neural models disabled (--fast / include_neural=False)."
        elif model_name == "hybrid_rrf_rerank" and not include_reranker:
            pending_reason = "Cross-encoder reranker disabled (pass --include-reranker to execute)."
        elif model_name == "finetuned_italian_biencoder" and active_finetuned_ckpt is None:
            pending_reason = (
                "No fine-tuned Italian bi-encoder checkpoint found; full 5-seed RTX 4060 training is pending."
            )
        elif model_name == "mlx_embedding" and not is_mlx_embeddings_available():
            pending_reason = (
                "Apple MLX `mlx-embeddings` backend not installed/available on this machine."
            )

        if pending_reason is not None:
            for split_name in (("dev_cv", "test_heldout") if eval_on_test else ("dev_cv",)):
                for task_name in ("task_a_classification", "task_b_retrieval"):
                    experiment_records.append(
                        ExperimentRecord(
                            experiment_id=f"{model_name}__{task_name}__{split_name}",
                            task=task_name,  # type: ignore[arg-type]
                            track=track,
                            model_name=model_name,
                            split=split_name,  # type: ignore[arg-type]
                            label_source=label_source,  # type: ignore[arg-type]
                            execution_status="pending",
                            metrics={},
                            hardware=hw_label,
                            seed=seed,
                            notes=pending_reason,
                        )
                    )
            continue

        try:
            dev_res = _evaluate_dev_cv(
                model_name=model_name,
                dev_passages=dev_passages,
                dev_annotations=dev_annotations,
                manifest=manifest,
                skills=skills,
                cfg=cfg,
                k_values=k_values,
                checkpoint_path=active_finetuned_ckpt,
                shared_dense=(
                    shared_italian_dense
                    if model_name in ("hybrid_rrf", "hybrid_rrf_rerank")
                    else None
                ),
            )
        except Exception as exc:
            logger.warning("Model %s marked pending due to runtime error: %s", model_name, exc)
            for split_name in (("dev_cv", "test_heldout") if eval_on_test else ("dev_cv",)):
                for task_name in ("task_a_classification", "task_b_retrieval"):
                    experiment_records.append(
                        ExperimentRecord(
                            experiment_id=f"{model_name}__{task_name}__{split_name}",
                            task=task_name,  # type: ignore[arg-type]
                            track=track,
                            model_name=model_name,
                            split=split_name,  # type: ignore[arg-type]
                            label_source=label_source,  # type: ignore[arg-type]
                            execution_status="pending",
                            metrics={},
                            hardware=hw_label,
                            seed=seed,
                            notes=f"Runtime fallback to pending ({type(exc).__name__}: {exc}).",
                        )
                    )
            continue

        if model_name == "italian_biencoder" and dev_res.get("frozen_retriever") is not None:
            shared_italian_dense = dev_res["frozen_retriever"]

        is_smoke_status = bool(
            dev_res.get("corpus_provenance") == IN_DOMAIN_SMOKE_PROVENANCE
            or (model_name == "finetuned_italian_biencoder" and finetuned_is_smoke)
        )
        exec_status = "smoke_test" if is_smoke_status else "real_executed"
        model_notes: list[str] = [f"label_source={label_source}"]
        if dev_res.get("corpus_provenance") == IN_DOMAIN_SMOKE_PROVENANCE:
            model_notes.append(
                "Word2Vec trained solely on 105 in-domain résumés (smoke baseline; not general Italian vectors)."
            )
        if model_name == "finetuned_italian_biencoder" and finetuned_is_smoke:
            model_notes.append(
                "Evaluated using dev-only smoke-test checkpoint; full 5-seed RTX 4060 fine-tuning remains pending."
            )
        notes_str = " | ".join(model_notes)

        dev_cis = _compute_classification_cis(
            group_ids=dev_res["group_ids"],
            y_true=dev_res["y_true"],
            y_pred=dev_res["y_pred"],
            explicitness=dev_res["explicitness"],
            n_resamples=n_boot,
            ci_level=ci_level,
            seed=seed,
        )

        experiment_records.append(
            ExperimentRecord(
                experiment_id=f"{model_name}__task_a_classification__dev_cv",
                task="task_a_classification",
                track=track,
                model_name=model_name,
                split="dev_cv",
                label_source=label_source,  # type: ignore[arg-type]
                execution_status=exec_status,  # type: ignore[arg-type]
                metrics=dev_res["classification"],
                confidence_intervals=dev_cis,
                latency_ms_per_query=dev_res["latency_ms_per_query"],
                hardware=hw_label,
                seed=seed,
                notes=notes_str,
            )
        )
        experiment_records.append(
            ExperimentRecord(
                experiment_id=f"{model_name}__task_b_retrieval__dev_cv",
                task="task_b_retrieval",
                track=track,
                model_name=model_name,
                split="dev_cv",
                label_source=label_source,  # type: ignore[arg-type]
                execution_status=exec_status,  # type: ignore[arg-type]
                metrics=dev_res["retrieval"],
                confidence_intervals={},
                latency_ms_per_query=dev_res["latency_ms_per_query"],
                hardware=hw_label,
                seed=seed,
                notes=notes_str,
            )
        )

        if eval_on_test:
            test_res = _evaluate_test_heldout(
                model_name=model_name,
                dev_passages=dev_passages,
                test_passages=test_passages,
                test_annotations=test_annotations,
                skills=skills,
                dev_threshold=dev_res["dev_threshold"],
                cfg=cfg,
                k_values=k_values,
                checkpoint_path=active_finetuned_ckpt,
                shared_dense=(
                    shared_italian_dense
                    if model_name in ("italian_biencoder", "hybrid_rrf", "hybrid_rrf_rerank")
                    else None
                ),
                fitted_bm25=fitted_bm25_dev if model_name in ("hybrid_rrf", "hybrid_rrf_rerank") else None,
                calibrator=dev_res.get("calibrator"),
                dev_oof_probs=dev_res.get("oof_probs"),
                dev_oof_y=dev_res.get("oof_y_arr"),
            )
            if model_name == "bm25":
                fitted_bm25_dev = test_res.get("fitted_retriever")
            if "operating_points" in test_res["classification"]:
                calibration_report_by_model[model_name] = {
                    "pr_auc": test_res["classification"].get("pr_auc"),
                    "brier_score": test_res["classification"].get("brier_score"),
                    "ece": test_res["classification"].get("ece"),
                    "operating_points": test_res["classification"]["operating_points"],
                }

            test_cis = _compute_classification_cis(
                group_ids=test_res["group_ids"],
                y_true=test_res["y_true"],
                y_pred=test_res["y_pred"],
                explicitness=test_res["explicitness"],
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            experiment_records.append(
                ExperimentRecord(
                    experiment_id=f"{model_name}__task_a_classification__test_heldout",
                    task="task_a_classification",
                    track=track,
                    model_name=model_name,
                    split="test_heldout",
                    label_source=label_source,  # type: ignore[arg-type]
                    execution_status=exec_status,  # type: ignore[arg-type]
                    metrics=test_res["classification"],
                    confidence_intervals=test_cis,
                    latency_ms_per_query=test_res["latency_ms_per_query"],
                    hardware=hw_label,
                    seed=seed,
                    notes=notes_str,
                )
            )
            experiment_records.append(
                ExperimentRecord(
                    experiment_id=f"{model_name}__task_b_retrieval__test_heldout",
                    task="task_b_retrieval",
                    track=track,
                    model_name=model_name,
                    split="test_heldout",
                    label_source=label_source,  # type: ignore[arg-type]
                    execution_status=exec_status,  # type: ignore[arg-type]
                    metrics=test_res["retrieval"],
                    confidence_intervals={},
                    latency_ms_per_query=test_res["latency_ms_per_query"],
                    hardware=hw_label,
                    seed=seed,
                    notes=notes_str,
                )
            )
            error_analysis_by_model[model_name] = build_error_analysis(test_res["error_records"])
            confusion_matrices_for_plot[model_name] = test_res["classification"]["confusion_matrix"]

        # Free non-shared heavy neural models from MPS/CUDA/MLX memory between runs
        if model_name in ("multilingual_biencoder", "finetuned_italian_biencoder", "mlx_embedding", "hybrid_rrf_rerank"):
            release_accelerator_cache()

    # 5. Controlled single-factor ablation study (all 8 comparisons)
    ablation_eval_passages = test_passages if eval_on_test else dev_passages
    ablation_eval_annotations = test_annotations if eval_on_test else dev_annotations
    ablation_records = run_ablation_study(
        dev_passages=dev_passages,
        eval_passages=ablation_eval_passages,
        dev_annotations=dev_annotations,
        eval_annotations=ablation_eval_annotations,
        skills=skills,
        config=cfg,
        include_neural=include_neural,
        include_reranker=include_reranker,
        finetuned_checkpoint=active_finetuned_ckpt,
        finetuned_is_smoke=finetuned_is_smoke,
        k_values=k_values,
        n_bootstrap=n_boot,
        ci_level=ci_level,
        seed=seed,
        label_source=label_source,
        dev_folds=manifest.dev_folds,
        shared_dense=shared_italian_dense,
    )
    release_accelerator_cache()

    # 6. Persist structured JSON & CSV artifacts
    benchmark_rows = [_flatten_experiment_record(r) for r in experiment_records]
    benchmark_df = pd.DataFrame(benchmark_rows)
    benchmark_df.to_csv(results_dir / "benchmark_results.csv", index=False)
    _write_json(
        results_dir / "benchmark_results.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "label_source": label_source,
            "zero_leakage_verified": manifest.zero_leakage_verified,
            "dev_resumes": len(manifest.dev_resume_ids),
            "test_resumes": len(manifest.test_resume_ids),
            "dev_passages": len(dev_passages),
            "test_passages": len(test_passages),
            "hardware": hw_snapshot.model_dump(),
            "records": [r.model_dump() for r in experiment_records],
        },
    )

    ablation_flat = [
        {k: v for k, v in rec.items() if not isinstance(v, (dict, list))}
        for rec in ablation_records
    ]
    ablation_df = pd.DataFrame(ablation_flat)
    ablation_df.to_csv(results_dir / "ablation_results.csv", index=False)
    _write_json(
        results_dir / "ablation_results.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "label_source": label_source,
            "eval_split": "test_heldout" if eval_on_test else "dev_cv",
            "ablations": ablation_records,
        },
    )

    _write_json(
        results_dir / "error_analysis.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "label_source": label_source,
            "split": "test_heldout",
            "models": error_analysis_by_model,
        },
    )

    _write_json(
        results_dir / "calibration_report.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "label_source": label_source,
            "calibration_method": "per_skill_platt_oof_dev",
            "split": "test_heldout",
            "models": calibration_report_by_model,
        },
    )

    # 7. Generate publication-ready figures strictly from real executed outputs
    generated_figures: dict[str, str | None] = {}
    fig_comp = plot_model_comparison(benchmark_df, figures_dir / "model_comparison.png")
    generated_figures["model_comparison"] = str(fig_comp) if fig_comp else None

    fig_ablation = plot_ablation_chart(ablation_df, figures_dir / "ablation_chart.png")
    generated_figures["ablation_chart"] = str(fig_ablation) if fig_ablation else None

    fig_cm = plot_confusion_matrices(confusion_matrices_for_plot, figures_dir / "confusion_matrices.png")
    generated_figures["confusion_matrices"] = str(fig_cm) if fig_cm else None

    fig_lat = plot_latency_vs_quality(benchmark_df, figures_dir / "latency_vs_quality.png")
    generated_figures["latency_vs_quality"] = str(fig_lat) if fig_lat else None

    fig_train = plot_training_curve(smoke_summary, figures_dir / "training_curve.png")
    generated_figures["training_curve"] = str(fig_train) if fig_train else None

    return {
        "label_source": label_source,
        "hardware": hw_snapshot.model_dump(),
        "n_experiment_records": len(experiment_records),
        "n_ablations": len(ablation_records),
        "training_smoke_status": smoke_summary.status,
        "generated_figures": generated_figures,
        "output_dir": str(results_dir),
    }

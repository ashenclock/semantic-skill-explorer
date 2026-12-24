#!/usr/bin/env python3
"""Evaluate Context-Gated Score Fusion Ensemble & Dual-Backbone Gated Attention MIL
on the Blind 3-Agent Semantic Panel Consensus (`llm_panel_consensus_v1`).

Runs completely locally on Apple M1 using the precomputed disk embedding caches
(`data/cache/embeddings/*.npz`), with ZERO test-set leakage:
- Base retrievers fit strictly on `train_rids` (folds 2–4, 48 CVs).
- `PerSkillGatedFusion` & Platt thresholds fit strictly on `cal_rids` (fold 1, 16 CVs).
- Final single-shot evaluation strictly on the 25 held-out CVs (`llm_panel_silver_test.csv`, 2,106 pairs).
- Dual-Backbone `GatedAttentionMILClassifier` trains strictly on `dev_resume_ids` (80 CVs) and
  evaluates on the 25 held-out blind panel CVs.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

import numpy as np
import torch

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import load_annotations_csv
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.evaluation.calibration import (
    PerSkillCalibrator,
    compute_calibration_metrics,
    select_operating_points_on_dev,
)
from semantic_skill_explorer.evaluation.metrics import (
    compute_classification_metrics,
    compute_retrieval_metrics,
    grouped_bootstrap_ci,
    tune_threshold_on_dev,
)
from semantic_skill_explorer.models.gated_attention import train_mil_classifier
from semantic_skill_explorer.models.gated_ensemble import (
    PerSkillGatedFusion,
    concat_normalized_embeddings,
    extract_section_features,
)
from semantic_skill_explorer.models.registry import build_retriever
from semantic_skill_explorer.schemas import PassageRecord


def _collect_scores_matrix(
    model_names: list[str],
    retrievers: dict[str, Any],
    fit_passages: list[PassageRecord],
    eval_passages: list[PassageRecord],
    skills: list[Any],
    ann_lookup: dict[tuple[str, str], Any],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str], np.ndarray, dict[str, list[int]]]:
    for m in model_names:
        retrievers[m].fit(fit_passages)

    sec_all = extract_section_features(eval_passages)
    score_cols: list[list[float]] = [[] for _ in model_names]
    y_true: list[int] = []
    expl_list: list[str] = []
    rids: list[str] = []
    sids: list[str] = []
    ctx_rows: list[np.ndarray] = []

    raw_by_skill_model: dict[str, dict[str, np.ndarray]] = {sk.skill_id: {} for sk in skills}
    for m_idx, mname in enumerate(model_names):
        for sk in skills:
            q = sk.query_text("full_indicators")
            arr = retrievers[mname].score_passages(q, passages=eval_passages)
            raw_by_skill_model[sk.skill_id][mname] = np.asarray(arr, dtype=np.float32)

    for sk in skills:
        for p_idx, p in enumerate(eval_passages):
            ann = ann_lookup.get((p.passage_id, sk.skill_id))
            if ann is None:
                continue
            for m_idx, mname in enumerate(model_names):
                score_cols[m_idx].append(float(raw_by_skill_model[sk.skill_id][mname][p_idx]))
            y_true.append(int(ann.label))
            expl_list.append(ann.evidence_explicitness)
            rids.append(p.resume_id)
            sids.append(sk.skill_id)
            ctx_rows.append(sec_all[p_idx])

    s_mat = np.column_stack(score_cols).astype(np.float32)
    ctx_mat = np.vstack(ctx_rows).astype(np.float32)
    grades_by_skill = {
        sk.skill_id: [
            int(ann_lookup[(p.passage_id, sk.skill_id)].relevance_grade)
            for p in eval_passages
            if (p.passage_id, sk.skill_id) in ann_lookup
        ]
        for sk in skills
    }
    return s_mat, np.asarray(y_true, dtype=np.int64), expl_list, rids, sids, ctx_mat, grades_by_skill


def _eval_mil_backbone(
    name: str,
    full_emb: np.ndarray,
    passages: list[PassageRecord],
    skills: list[Any],
    dev_rids: set[str],
    test_rids: set[str],
    panel_dev_anns: list[Any],
    panel_test_anns: list[Any],
) -> dict[str, Any]:
    p_row = {p.passage_id: i for i, p in enumerate(passages)}
    by_rid: dict[str, list[PassageRecord]] = {}
    for p in passages:
        by_rid.setdefault(p.resume_id, []).append(p)

    per_skill: dict[str, Any] = {}
    for sk in skills:
        dev_pos = {a.resume_id for a in panel_dev_anns if a.skill_id == sk.skill_id and a.label == 1}
        test_pos = {a.resume_id for a in panel_test_anns if a.skill_id == sk.skill_id and a.label == 1}

        tr_bags, tr_y = [], []
        for rid in sorted(dev_rids):
            ps = by_rid[rid]
            tr_bags.append(full_emb[[p_row[p.passage_id] for p in ps]])
            tr_y.append(1 if rid in dev_pos else 0)

        te_bags, te_y, te_rids_list = [], [], []
        for rid in sorted(test_rids):
            ps = by_rid[rid]
            te_bags.append(full_emb[[p_row[p.passage_id] for p in ps]])
            te_y.append(1 if rid in test_pos else 0)
            te_rids_list.append(rid)

        model, train_res = train_mil_classifier(tr_bags, tr_y, epochs=25, seed=42, preferred_device="auto")
        device = next(model.parameters()).device
        probs, top_ev = [], []
        with torch.no_grad():
            for rid, bag in zip(te_rids_list, te_bags, strict=True):
                bt = torch.tensor(bag, dtype=torch.float32, device=device)
                logit, w = model(bt)
                prob = float(torch.sigmoid(logit).item())
                probs.append(prob)
                top_idx = int(torch.argmax(w).item())
                top_p = by_rid[rid][top_idx]
                top_ev.append(
                    {
                        "resume_id": rid,
                        "prob": round(prob, 4),
                        "top_passage_id": top_p.passage_id,
                        "attention_weight": round(float(w[top_idx].item()), 4),
                        "snippet": top_p.text[:160],
                    }
                )
        preds = [int(pr >= 0.5) for pr in probs]
        per_skill[sk.skill_id] = {
            "train_pos_bags": sum(tr_y),
            "test_pos_bags": sum(te_y),
            "elapsed_seconds": train_res.elapsed_seconds,
            "classification": compute_classification_metrics(te_y, preds),
            "calibration": compute_calibration_metrics(te_y, probs, raw_scores=probs),
            "sample_top_attention": sorted(top_ev, key=lambda x: -x["prob"])[:3],
        }

    mean_pr_auc = round(float(np.mean([v["calibration"]["pr_auc"] for v in per_skill.values()])), 4)
    mean_f1 = round(float(np.mean([v["classification"]["macro_f1"] for v in per_skill.values()])), 4)
    print(f"   -> MIL [{name:28s}] mean PR-AUC={mean_pr_auc:.4f} | mean Macro-F1={mean_f1:.4f}", flush=True)
    return {
        "backbone_name": name,
        "embedding_dim": int(full_emb.shape[1]),
        "mean_pr_auc": mean_pr_auc,
        "mean_macro_f1": mean_f1,
        "skills": per_skill,
    }


def main() -> None:
    cfg = load_config("configs/default.yaml")
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
    results_dir = resolve_path(cfg["evaluation"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
    manifest = load_split_manifest(processed_dir / "splits.json")
    skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
    panel_dev_anns = load_annotations_csv(ann_dir / "llm_panel_silver_dev.csv")
    panel_test_anns = load_annotations_csv(ann_dir / "llm_panel_silver_test.csv")

    dev_rids = set(manifest.dev_resume_ids)
    test_rids = set(manifest.test_resume_ids)
    val_rids = {rid for rid, f in manifest.dev_folds.items() if f == 0}
    cal_rids = {rid for rid, f in manifest.dev_folds.items() if f == 1}
    train_rids = dev_rids - val_rids - cal_rids
    assert not (dev_rids & test_rids)

    dev_passages = [p for p in passages if p.resume_id in dev_rids]
    fit_ps = [p for p in dev_passages if p.resume_id in train_rids]
    cal_ps = [p for p in dev_passages if p.resume_id in cal_rids]
    test_ps = [p for p in passages if p.resume_id in test_rids]

    dev_ann_lookup = {(a.passage_id, a.skill_id): a for a in panel_dev_anns}
    test_ann_lookup = {(a.passage_id, a.skill_id): a for a in panel_test_anns}

    # 1. Context-Gated Score Fusion Ensemble over 5 diverse cached models + CV section context
    base_models = ["bm25", "tfidf_cosine", "italian_biencoder", "multilingual_biencoder", "mlx_embedding"]
    retrievers = {m: build_retriever(m, config=cfg) for m in base_models}

    print("[gated-ensemble] Scoring cal fold (16 CVs) & blind test set (25 CVs) across 5 cached models...", flush=True)
    t0 = perf_counter()
    cal_s, cal_y, _, _, cal_sk, cal_ctx, _ = _collect_scores_matrix(
        base_models, retrievers, fit_ps, cal_ps, skills, dev_ann_lookup
    )
    te_s, te_y, te_expl, te_rids, te_sk, te_ctx, te_grades = _collect_scores_matrix(
        base_models, retrievers, fit_ps, test_ps, skills, test_ann_lookup
    )

    ensemble = PerSkillGatedFusion(model_names=base_models, epochs=250, learning_rate=0.05, weight_decay=0.05, seed=42)
    ensemble.fit(cal_s, cal_y, cal_sk, context_features=cal_ctx)
    cal_probs_raw, _ = ensemble.predict_proba(cal_s, cal_sk, context_features=cal_ctx)
    te_probs_raw, _ = ensemble.predict_proba(te_s, te_sk, context_features=te_ctx)

    # Extra per-skill Platt calibration strictly on cal fold for well-calibrated probabilities
    calibrator = PerSkillCalibrator(method="platt").fit(cal_probs_raw, cal_y, cal_sk)
    cal_probs = calibrator.predict_proba(cal_probs_raw, cal_sk)
    te_probs = calibrator.predict_proba(te_probs_raw, te_sk)

    dev_thr = tune_threshold_on_dev(cal_probs_raw, cal_y)
    preds = [int(sc >= dev_thr) for sc in te_probs_raw]
    cls_raw = compute_classification_metrics(te_y.tolist(), preds, explicitness=te_expl)
    cal_metrics = compute_calibration_metrics(te_y, te_probs, raw_scores=te_probs_raw)
    op_points = select_operating_points_on_dev(cal_probs, cal_y, te_probs, te_y, eval_explicitness=te_expl)

    # Retrieval metrics across the 3 skills on test
    ranked: dict[str, list[int]] = {}
    ideal: dict[str, list[int]] = {}
    for sk in skills:
        idxs = [i for i, sid in enumerate(te_sk) if sid == sk.skill_id]
        order = sorted(idxs, key=lambda i: (-float(te_probs_raw[i]), i))
        ranked[sk.skill_id] = [te_grades[sk.skill_id][pos] for pos in [idxs.index(j) for j in order]]
        ideal[sk.skill_id] = te_grades[sk.skill_id]
    ret_metrics = compute_retrieval_metrics(
        ranked,
        {sid: sum(g > 0 for g in grades) for sid, grades in ideal.items()},
        ideal_relevances_by_query=ideal,
    )

    f1_ci = grouped_bootstrap_ci(
        group_ids=te_rids,
        metric_fn=lambda ix: compute_classification_metrics([int(te_y[i]) for i in ix], [preds[i] for i in ix])["macro_f1"],
        n_resamples=1000,
        seed=42,
    )
    pr_ci = grouped_bootstrap_ci(
        group_ids=te_rids,
        metric_fn=lambda ix: compute_calibration_metrics(
            [int(te_y[i]) for i in ix], [float(te_probs[i]) for i in ix], raw_scores=[float(te_probs_raw[i]) for i in ix]
        )["pr_auc"],
        n_resamples=1000,
        seed=42,
    )
    ens_latency_ms = round(((perf_counter() - t0) * 1000.0) / max(1, len(skills)), 1)

    ens_summary = {
        "model_name": "gated_fusion_ensemble",
        "base_models": base_models,
        "uses_section_context": True,
        "macro_f1": round(cls_raw["macro_f1"], 4),
        "macro_f1_ci_low": round(f1_ci["ci_low"], 4),
        "macro_f1_ci_high": round(f1_ci["ci_high"], 4),
        "f1_pos_raw": round(cls_raw["f1_pos"], 4),
        "f1_pos_cal_f1": round(op_points["balanced_f1"]["f1_pos"] or 0.0, 4),
        "pr_auc": round(cal_metrics["pr_auc"], 4),
        "pr_auc_ci_low": round(pr_ci["ci_low"], 4),
        "pr_auc_ci_high": round(pr_ci["ci_high"], 4),
        "brier_score": round(cal_metrics["brier_score"], 4),
        "ece": round(cal_metrics["ece"], 4),
        "implicit_recall_raw": cls_raw["implicit_recall"],
        "implicit_recall_cal_f1": op_points["balanced_f1"]["implicit_recall"],
        "implicit_recall_cal_f2": op_points["high_recall_f2"]["implicit_recall"],
        "explicit_recall_raw": cls_raw["explicit_recall"],
        "mrr": round(ret_metrics["mrr"], 4),
        "ndcg@5": round(ret_metrics["ndcg@5"], 4),
        "ndcg@10": round(ret_metrics["ndcg@10"], 4),
        "p@5": round(ret_metrics["p@5"], 4),
        "latency_ms": ens_latency_ms,
    }
    print(
        f"   -> gated_fusion_ensemble  | Macro-F1={ens_summary['macro_f1']:.4f} | "
        f"Cal Pos-F1={ens_summary['f1_pos_cal_f1']:.4f} | PR-AUC={ens_summary['pr_auc']:.4f} | "
        f"ImplRec(F2)={ens_summary['implicit_recall_cal_f2']} | nDCG@5={ens_summary['ndcg@5']:.4f}",
        flush=True,
    )
    print("   -> Mean learned gate weights:", json.dumps(ensemble.gate_weights_summary()["by_skill"]), flush=True)

    # 2. Résumé-Level Single vs Dual-Backbone Gated Attention MIL on Blind Semantic Panel
    print("[gated-mil] Running single vs dual-backbone GatedAttentionMIL on cached embeddings...", flush=True)
    retrievers["italian_biencoder"].fit(passages)
    retrievers["mlx_embedding"].fit(passages)
    retrievers["multilingual_biencoder"].fit(passages)

    _, emb_it = retrievers["italian_biencoder"].index.get_matrix()
    _, emb_mlx = retrievers["mlx_embedding"].index.get_matrix()
    _, emb_multi = retrievers["multilingual_biencoder"].index.get_matrix()

    emb_dual = concat_normalized_embeddings([emb_it, emb_mlx])
    emb_tri = concat_normalized_embeddings([emb_it, emb_mlx, emb_multi])

    mil_results = {
        "italian_biencoder": _eval_mil_backbone(
            "italian_biencoder", emb_it, passages, skills, dev_rids, test_rids, panel_dev_anns, panel_test_anns
        ),
        "mlx_embedding": _eval_mil_backbone(
            "mlx_embedding", emb_mlx, passages, skills, dev_rids, test_rids, panel_dev_anns, panel_test_anns
        ),
        "dual_it_plus_mlx": _eval_mil_backbone(
            "dual_it_plus_mlx", emb_dual, passages, skills, dev_rids, test_rids, panel_dev_anns, panel_test_anns
        ),
        "tri_it_mlx_multi": _eval_mil_backbone(
            "tri_it_mlx_multi", emb_tri, passages, skills, dev_rids, test_rids, panel_dev_anns, panel_test_anns
        ),
    }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label_source": "silver_weak",
        "annotator_id": "llm_panel_consensus_v1",
        "split": "test_heldout_25_cvs",
        "provenance_note": (
            "Context-gated fusion ensemble fitted strictly on dev cal fold (fold 1, 16 CVs) and evaluated "
            "single-shot on blind 3-agent semantic consensus (25 held-out CVs, 2,106 pairs). "
            "Multi-backbone GatedAttentionMIL trained strictly on 80 dev CVs."
        ),
        "gated_fusion_ensemble": {
            "summary": ens_summary,
            "gate_weights": ensemble.gate_weights_summary(),
            "classification_raw": cls_raw,
            "calibration": cal_metrics,
            "operating_points": op_points,
            "retrieval": ret_metrics,
        },
        "gated_attention_mil_blind_panel": mil_results,
    }
    out_path = results_dir / "gated_ensemble_blind_panel.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()

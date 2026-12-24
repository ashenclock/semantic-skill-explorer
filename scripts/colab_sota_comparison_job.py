"""Google Colab T4 Head-to-Head SOTA Comparison & Best Small Model Export.

Runs EVERY heavy model in an isolated Python subprocess so glibc host RAM, CUDA VRAM,
and HuggingFace Hub disk caches are 100% reclaimed after each model — preventing silent
container OOM disconnects on Colab's 12.7 GB host RAM.

Exports:
  - `/content/colab_sota_results.tar.gz`: benchmark JSON/CSV, training summaries,
    precomputed 3,342-passage `.npz` cache (`cache_model_id="best_small_sota"`),
    SQLite query vectors, and top-30 graph predictions JSON.
  - `/content/best_small_sota_ckpt.tar.gz`: winning compact (<=300M) model checkpoint
    + `sota_selection_manifest.json`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"


def run(cmd: list[str], cwd: str | None = None, allow_fail: bool = False) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0 and not allow_fail:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")
    return rc


WORKER_CODE = r"""
from __future__ import annotations

import argparse
import json
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import load_annotations_csv
from semantic_skill_explorer.data.cache import PersistentEmbeddingCache, PersistentVectorCache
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
from semantic_skill_explorer.models.base import l2_normalize
from semantic_skill_explorer.models.contrastive import (
    ContrastiveTrainConfig,
    build_verified_contrastive_pairs,
    train_contrastive_biencoder,
)
from semantic_skill_explorer.models.hardware import detect_hardware
from semantic_skill_explorer.models.neural import DenseBiEncoderRetriever
from semantic_skill_explorer.schemas import PassageRecord

INSTRUCT_IT = (
    "Instruct: Given an Italian behavioral skill definition, retrieve resume passages "
    "demonstrating behavioral evidence of that skill\nQuery: "
)

REF_META = {
    "exact_keyword": ("lexical", 0.0),
    "tfidf_cosine": ("lexical", 0.0),
    "bm25": ("lexical", 0.0),
    "italian_biencoder": ("zero_shot_legacy", 110.7),
    "bge_m3_zeroshot": ("zero_shot_sota", 568.0),
    "hybrid_rrf_bge_m3": ("hybrid_ensemble", 568.0),
    "finetuned_v2_hardneg": ("finetuned_compact", 110.7),
    "hybrid_rrf_v2": ("hybrid_ensemble", 110.7),
    "hybrid_rrf_v2_rerank": ("hybrid_ensemble", 678.0),
    "gated_fusion_ensemble": ("hybrid_ensemble", 300.0),
}


def load_context():
    cfg = load_config("configs/default.yaml")
    hw = detect_hardware("cuda")
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
    exp_dir = resolve_path("results/experiments")
    out_dir = resolve_path("results/colab_sota")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_export_dir = out_dir / "cache"
    cache_export_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = resolve_path("models/checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)

    passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
    manifest = load_split_manifest(processed_dir / "splits.json")
    skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
    panel_dev_anns = load_annotations_csv(ann_dir / "llm_panel_silver_dev.csv")
    panel_test_anns = load_annotations_csv(ann_dir / "llm_panel_silver_test.csv")
    hard_neg_payload = json.loads((ann_dir / "llm_panel_dev_hard_negatives.json").read_text())
    hard_neg_pairs = {tuple(pair) for pair in hard_neg_payload["hard_negative_pairs"]}

    dev_rids = set(manifest.dev_resume_ids)
    test_rids = set(manifest.test_resume_ids)
    assert not (dev_rids & test_rids), "Dev/test overlap detected"
    val_rids = {rid for rid, f in manifest.dev_folds.items() if f == 0}
    cal_rids = {rid for rid, f in manifest.dev_folds.items() if f == 1}
    train_rids = dev_rids - val_rids - cal_rids

    return {
        "cfg": cfg,
        "hw": hw,
        "exp_dir": exp_dir,
        "out_dir": out_dir,
        "cache_export_dir": cache_export_dir,
        "ckpt_root": ckpt_root,
        "passages": passages,
        "skills": skills,
        "panel_dev_anns": panel_dev_anns,
        "panel_test_anns": panel_test_anns,
        "hard_neg_pairs": hard_neg_pairs,
        "dev_passages": [p for p in passages if p.resume_id in dev_rids],
        "cal_passages": [p for p in passages if p.resume_id in cal_rids],
        "test_passages": [p for p in passages if p.resume_id in test_rids],
        "train_rids": train_rids,
        "val_rids": val_rids,
        "cal_rids": cal_rids,
        "dev_ann_lookup": {(a.passage_id, a.skill_id): a for a in panel_dev_anns},
        "test_ann_lookup": {(a.passage_id, a.skill_id): a for a in panel_test_anns},
    }


def load_state(out_dir: Path, hw) -> dict:
    p = out_dir / "sota_head_to_head_benchmark.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": hw.model_dump(),
        "label_source": "silver_weak",
        "annotator_id": "llm_panel_consensus_v1",
        "provenance_note": (
            "Head-to-head comparison on the blind 3-agent semantic panel consensus "
            "(25 held-out CVs, 702 passages, 2,106 pairs; calibration strictly on dev fold 1)."
        ),
        "summary": [],
        "details": {},
        "errors": {},
        "candidates": [],
    }


def save_state(out_dir: Path, state: dict) -> None:
    state["generated_at"] = datetime.now(timezone.utc).isoformat()
    df = pd.DataFrame(state.get("summary", []))
    if not df.empty and "pr_auc" in df.columns:
        df = df.sort_values("pr_auc", ascending=False).reset_index(drop=True)
        state["summary"] = df.to_dict(orient="records")
    df.to_csv(out_dir / "sota_head_to_head_benchmark.csv", index=False)
    (out_dir / "sota_head_to_head_benchmark.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def score_split(retriever, skills, eval_passages, ann_lookup):
    t0 = perf_counter()
    y_true, y_scores, expl_list, rids, sids = [], [], [], [], []
    retrieval_rows = []
    for sk in skills:
        q = sk.query_text("full_indicators")
        sc_arr = retriever.score_passages(q, passages=eval_passages)
        order = sorted(range(len(eval_passages)), key=lambda i: (-float(sc_arr[i]), eval_passages[i].passage_id))
        ranked_rels = []
        for idx in order:
            p = eval_passages[idx]
            ann = ann_lookup.get((p.passage_id, sk.skill_id))
            if ann is not None:
                ranked_rels.append(int(ann.relevance_grade))
        all_rels = [
            int(ann_lookup[(p.passage_id, sk.skill_id)].relevance_grade)
            for p in eval_passages
            if (p.passage_id, sk.skill_id) in ann_lookup
        ]
        retrieval_rows.append((ranked_rels, all_rels))
        for p, sc in zip(eval_passages, sc_arr, strict=True):
            ann = ann_lookup.get((p.passage_id, sk.skill_id))
            if ann is None:
                continue
            y_true.append(int(ann.label))
            y_scores.append(float(sc))
            expl_list.append(ann.evidence_explicitness)
            rids.append(p.resume_id)
            sids.append(sk.skill_id)
    lat_ms = ((perf_counter() - t0) * 1000.0) / max(1, len(skills))
    return y_true, y_scores, expl_list, rids, sids, retrieval_rows, lat_ms


def evaluate_and_record(ctx, state, *, mname, retriever, category, param_count_m, hf_model_id):
    print(f"[worker] Evaluating {mname} ({hf_model_id}, {param_count_m:.1f}M)...", flush=True)
    cal_ps = ctx["cal_passages"]
    test_ps = ctx["test_passages"]
    skills = ctx["skills"]

    retriever.fit(cal_ps + test_ps)
    cal_y, cal_s, _, _, cal_sk, _, _ = score_split(retriever, skills, cal_ps, ctx["dev_ann_lookup"])
    dev_thr = tune_threshold_on_dev(np.array(cal_s), np.array(cal_y))
    calibrator = PerSkillCalibrator(method="platt").fit(np.array(cal_s), np.array(cal_y), cal_sk)
    cal_probs = calibrator.predict_proba(np.array(cal_s), cal_sk)

    ty, ts, te, tr, tsk, t_ret_rows, lat_ms = score_split(retriever, skills, test_ps, ctx["test_ann_lookup"])
    t_probs = calibrator.predict_proba(np.array(ts), tsk)

    preds = [int(score >= dev_thr) for score in ts]
    cls_raw = compute_classification_metrics(ty, preds, explicitness=te)
    cal_metrics = compute_calibration_metrics(ty, t_probs, raw_scores=ts)
    op_points = select_operating_points_on_dev(cal_probs, np.array(cal_y), t_probs, np.array(ty), eval_explicitness=te)

    ranked = {sk.skill_id: row[0] for sk, row in zip(skills, t_ret_rows, strict=True)}
    ideal = {sk.skill_id: row[1] for sk, row in zip(skills, t_ret_rows, strict=True)}
    ret_metrics = compute_retrieval_metrics(
        ranked,
        {sid: sum(grade > 0 for grade in grades) for sid, grades in ideal.items()},
        ideal_relevances_by_query=ideal,
    )

    f1_ci = grouped_bootstrap_ci(
        group_ids=tr,
        metric_fn=lambda ix: compute_classification_metrics([ty[i] for i in ix], [preds[i] for i in ix])["macro_f1"],
        n_resamples=1000,
        seed=42,
    )
    pr_ci = grouped_bootstrap_ci(
        group_ids=tr,
        metric_fn=lambda ix: compute_calibration_metrics(
            [ty[i] for i in ix], [t_probs[i] for i in ix], raw_scores=[ts[i] for i in ix]
        )["pr_auc"],
        n_resamples=1000,
        seed=42,
    )

    row = {
        "model_name": mname,
        "category": category,
        "param_count_m": param_count_m,
        "hf_model_id": hf_model_id,
        "is_new_sota_run": True,
        "macro_f1": round(cls_raw["macro_f1"], 4),
        "macro_f1_ci_low": round(f1_ci["ci_low"], 4),
        "macro_f1_ci_high": round(f1_ci["ci_high"], 4),
        "f1_pos_raw": round(cls_raw["f1_pos"], 4),
        "f1_pos_cal_f1": round(op_points["balanced_f1"]["f1_pos"], 4),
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
        "latency_ms": round(lat_ms, 1),
    }
    state["summary"] = [r for r in state["summary"] if r.get("model_name") != mname] + [row]
    state["details"][mname] = {
        "summary": row,
        "classification_raw": cls_raw,
        "calibration": cal_metrics,
        "operating_points": op_points,
        "retrieval": ret_metrics,
    }
    print(
        f"   -> {mname:30s} | PR-AUC={row['pr_auc']:.4f} [{row['pr_auc_ci_low']:.3f},{row['pr_auc_ci_high']:.3f}] "
        f"| Macro-F1={row['macro_f1']:.4f} | nDCG@5={row['ndcg@5']:.4f} | ImplRec(F2)={row['implicit_recall_cal_f2']}",
        flush=True,
    )
    return row


class JobBERTAsymEncoder:
    def __init__(self, hf_id: str, batch_size: int = 16, max_seq_length: int = 256):
        self.model_name_or_path = hf_id
        self.model_name = "techwolf_jobbert_v3"
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.query_prefix = ""
        self.passage_prefix = ""
        self._model = None
        self._use_asym_dict = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name_or_path, device="cuda")
            self._model.max_seq_length = self.max_seq_length
        return self._model

    def _encode_role(self, texts: list[str], role: str) -> np.ndarray:
        model = self._get_model()
        if self._use_asym_dict is None:
            try:
                probe = model.encode(
                    [{role: texts[0]}],
                    batch_size=1,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                if np.asarray(probe).size > 0:
                    self._use_asym_dict = True
            except Exception:
                self._use_asym_dict = False
        inp = [{role: t} for t in texts] if self._use_asym_dict else texts
        raw = model.encode(
            inp,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return l2_normalize(np.asarray(raw, dtype=np.float32))

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._encode_role(texts, "positive")

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self._encode_role(queries, "anchor")

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        return self._encode_role(passages, "positive")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["init", "zeroshot", "finetune", "export"])
    parser.add_argument("--model-name", default="")
    parser.add_argument("--hf-id", default="")
    parser.add_argument("--category", default="zero_shot_sota")
    parser.add_argument("--params-m", type=float, default=0.0)
    parser.add_argument("--prefix-mode", default="none", choices=["none", "e5", "query_only", "instruct_it"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--asym", action="store_true")
    args = parser.parse_args()

    ctx = load_context()
    out_dir = ctx["out_dir"]
    state = load_state(out_dir, ctx["hw"])

    if args.prefix_mode == "e5":
        q_pref, p_pref = "query: ", "passage: "
    elif args.prefix_mode == "query_only":
        q_pref, p_pref = "query: ", ""
    elif args.prefix_mode == "instruct_it":
        q_pref, p_pref = INSTRUCT_IT, ""
    else:
        q_pref, p_pref = "", ""

    if args.task == "init":
        ref_path = ctx["exp_dir"] / "blind_panel_benchmark.json"
        if ref_path.exists():
            ref_json = json.loads(ref_path.read_text(encoding="utf-8"))
            for row in ref_json.get("summary", []):
                mname = row.get("model_name", "")
                if mname == "finetuned_v2_hardneg":
                    continue
                cat, params_m = REF_META.get(mname, ("reference", 0.0))
                enriched = dict(row)
                enriched["category"] = cat
                enriched["param_count_m"] = params_m
                enriched["hf_model_id"] = "reference_from_blind_panel_benchmark"
                enriched["is_new_sota_run"] = False
                state["summary"].append(enriched)
                if mname in ref_json.get("details", {}):
                    state["details"][mname] = ref_json["details"][mname]

        ens_path = ctx["exp_dir"] / "gated_ensemble_blind_panel.json"
        if ens_path.exists():
            ens_json = json.loads(ens_path.read_text(encoding="utf-8"))
            ens_row = ens_json.get("gated_fusion_ensemble", {}).get("summary")
            if isinstance(ens_row, dict):
                enriched = dict(ens_row)
                enriched["category"] = "hybrid_ensemble"
                enriched["param_count_m"] = 300.0
                enriched["hf_model_id"] = "PerSkillGatedFusion (5 cached models)"
                enriched["is_new_sota_run"] = False
                state["summary"].append(enriched)
        save_state(out_dir, state)
        print(f"[worker] Initialized state with {len(state['summary'])} reference rows.", flush=True)
        return

    if args.task == "zeroshot":
        try:
            mk = {"dtype": torch.float16} if args.fp16 else None
            if args.asym:
                ret = DenseBiEncoderRetriever(
                    encoder=JobBERTAsymEncoder(args.hf_id, batch_size=args.batch_size, max_seq_length=256),
                    model_name=args.model_name,
                    use_contextual_text=True,
                )
            else:
                ret = DenseBiEncoderRetriever(
                    model_name_or_path=args.hf_id,
                    model_name=args.model_name,
                    preferred_device="cuda",
                    batch_size=args.batch_size,
                    max_seq_length=256,
                    query_prefix=q_pref,
                    passage_prefix=p_pref,
                    trust_remote_code=args.trust_remote_code,
                    model_kwargs=mk,
                    use_contextual_text=True,
                )
            row = evaluate_and_record(
                ctx,
                state,
                mname=args.model_name,
                retriever=ret,
                category=args.category,
                param_count_m=args.params_m,
                hf_model_id=args.hf_id,
            )
            if args.params_m <= 300.0:
                state["candidates"] = [
                    c for c in state.get("candidates", []) if c.get("model_name") != args.model_name
                ] + [
                    {
                        "model_name": args.model_name,
                        "base_model": args.hf_id,
                        "ckpt_dir": None,
                        "param_count_m": args.params_m,
                        "query_prefix": q_pref,
                        "passage_prefix": p_pref,
                        "row": row,
                    }
                ]
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[worker] WARN skipping {args.model_name}: {msg}", flush=True)
            traceback.print_exc()
            state.setdefault("errors", {})[args.model_name] = msg
        save_state(out_dir, state)
        return

    if args.task == "finetune":
        try:
            train_pairs = build_verified_contrastive_pairs(
                ctx["dev_passages"],
                ctx["skills"],
                ctx["panel_dev_anns"],
                allowed_resume_ids=ctx["train_rids"],
                max_neg_per_pos=3,
                seed=42,
                use_contextual_text=True,
                hard_negative_pairs=ctx["hard_neg_pairs"],
                hard_negative_ratio=0.75,
                query_prefix=q_pref,
                passage_prefix=p_pref,
            )
            val_pairs = build_verified_contrastive_pairs(
                ctx["dev_passages"],
                ctx["skills"],
                ctx["panel_dev_anns"],
                allowed_resume_ids=ctx["val_rids"],
                max_neg_per_pos=3,
                seed=42,
                use_contextual_text=True,
                hard_negative_pairs=ctx["hard_neg_pairs"],
                hard_negative_ratio=0.75,
                query_prefix=q_pref,
                passage_prefix=p_pref,
            )
            ckpt_dir = ctx["ckpt_root"] / args.model_name
            print(
                f"[worker] Training {args.model_name} ({args.hf_id}) | train={len(train_pairs)} val={len(val_pairs)}",
                flush=True,
            )
            tcfg = ContrastiveTrainConfig(
                base_model=args.hf_id,
                output_dir=str(ckpt_dir),
                preferred_device="cuda",
                mixed_precision="fp16",
                batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum,
                max_seq_length=256,
                gradient_checkpointing=True,
                learning_rate=2.0e-5,
                epochs=4,
                early_stopping_patience=2,
                seed=42,
                margin=0.25,
                query_prefix=q_pref,
                passage_prefix=p_pref,
            )
            tsum = train_contrastive_biencoder(train_pairs, val_pairs, tcfg, is_smoke_test=False)
            ts_path = out_dir / "sota_training_summaries.json"
            ts_all = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else {}
            ts_all[args.model_name] = tsum.model_dump()
            ts_path.write_text(json.dumps(ts_all, indent=2), encoding="utf-8")
            print(
                f"[worker] {args.model_name} trained in {tsum.elapsed_seconds:.1f}s | "
                f"peak_vram={tsum.peak_vram_mb}MB | val={tsum.val_metric_history}",
                flush=True,
            )

            ret = DenseBiEncoderRetriever(
                model_name_or_path=str(ckpt_dir),
                model_name=args.model_name,
                preferred_device="cuda",
                batch_size=16,
                max_seq_length=256,
                query_prefix=q_pref,
                passage_prefix=p_pref,
                use_contextual_text=True,
            )
            row = evaluate_and_record(
                ctx,
                state,
                mname=args.model_name,
                retriever=ret,
                category="finetuned_compact",
                param_count_m=args.params_m,
                hf_model_id=args.hf_id,
            )
            state["candidates"] = [
                c for c in state.get("candidates", []) if c.get("model_name") != args.model_name
            ] + [
                {
                    "model_name": args.model_name,
                    "base_model": args.hf_id,
                    "ckpt_dir": str(ckpt_dir),
                    "param_count_m": args.params_m,
                    "query_prefix": q_pref,
                    "passage_prefix": p_pref,
                    "row": row,
                }
            ]
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[worker] WARN skipping fine-tune {args.model_name}: {msg}", flush=True)
            traceback.print_exc()
            state.setdefault("errors", {})[args.model_name] = msg
        save_state(out_dir, state)
        return

    if args.task == "export":
        candidates = state.get("candidates", [])
        if not candidates:
            raise RuntimeError("No compact model candidates succeeded!")
        best = max(candidates, key=lambda c: (float(c["row"]["pr_auc"]), float(c["row"]["macro_f1"])))
        print(
            f"\n=== BEST SMALL SOTA WINNER: {best['model_name']} "
            f"(PR-AUC={best['row']['pr_auc']:.4f}, Macro-F1={best['row']['macro_f1']:.4f}, "
            f"params={best['param_count_m']:.1f}M) ===",
            flush=True,
        )
        winner_dir = ctx["ckpt_root"] / "best_small_sota"
        if winner_dir.exists():
            shutil.rmtree(winner_dir)
        if best["ckpt_dir"] is not None:
            shutil.copytree(best["ckpt_dir"], winner_dir)
            if (winner_dir / "model.safetensors").exists() and (winner_dir / "pytorch_model.bin").exists():
                (winner_dir / "pytorch_model.bin").unlink()
        else:
            from sentence_transformers import SentenceTransformer

            winner_dir.mkdir(parents=True, exist_ok=True)
            m_tmp = SentenceTransformer(best["base_model"], device="cuda")
            m_tmp.save(str(winner_dir))

        manifest_payload = {
            "model_name": best["model_name"],
            "base_model": best["base_model"],
            "param_count_m": best["param_count_m"],
            "query_prefix": best["query_prefix"],
            "passage_prefix": best["passage_prefix"],
            "max_seq_length": 256,
            "cache_model_id": "best_small_sota",
            "blind_panel_metrics": best["row"],
            "selected_at": datetime.now(timezone.utc).isoformat(),
            "selection_criterion": "highest blind 25-CV panel PR-AUC (tie-break Macro-F1) among <=300M models",
        }
        (winner_dir / "sota_selection_manifest.json").write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "best_small_sota_manifest.json").write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Precompute portable full 3,342-passage embeddings + query cache + graph predictions on Colab T4
        win_ret = DenseBiEncoderRetriever(
            model_name_or_path=str(winner_dir),
            model_name="best_small_sota",
            preferred_device="cuda",
            batch_size=32,
            max_seq_length=256,
            query_prefix=best["query_prefix"],
            passage_prefix=best["passage_prefix"],
            cache_model_id="best_small_sota",
            cache_dir=None,
            use_contextual_text=True,
        )
        win_ret.fit(ctx["passages"])
        _, full_mat = win_ret.index.get_matrix()
        emb_cache = PersistentEmbeddingCache(ctx["cache_export_dir"])
        npz_path = emb_cache.save_embeddings(
            ctx["passages"],
            full_mat,
            model_name="best_small_sota",
            model_id="best_small_sota",
            use_contextual=True,
        )
        print(f"[export] Saved portable embeddings -> {npz_path} shape={full_mat.shape}", flush=True)

        preset_queries = [
            "Gestione conflitti e leadership di team interfunzionali",
            "Sviluppo backend Python, API REST e architetture cloud",
            "Analisi dati finanziari, budget e controllo di gestione",
            "Comunicazione con clienti, negoziazione e orientamento ai risultati",
            "Problem solving analitico e miglioramento continuo dei processi",
            "Esperienza nella gestione di team, coordinamento collaboratori e leadership",
            "Analisi dati, Python, SQL e sviluppo di dashboard di business intelligence",
            "Gestione relazioni con clienti, trattative commerciali e problem solving",
            "Pianificazione progetti, rispetto delle scadenze e lavoro in autonomia",
            "Competenze amministrative, contabilità, bilancio e controllo di gestione",
            "Leadership di team e problem solving analitico",
        ]
        for sk in ctx["skills"]:
            for qmode in ("labels", "labels_synonyms", "full_indicators"):
                preset_queries.append(sk.query_text(qmode))
        unique_queries = list(dict.fromkeys(preset_queries))
        q_vecs = win_ret.encoder.encode_queries(unique_queries)
        vec_cache = PersistentVectorCache(ctx["cache_export_dir"])
        vec_cache.set_many(
            "best_small_sota",
            f"q:{best['query_prefix']}",
            {q: np.asarray(v, dtype=np.float32) for q, v in zip(unique_queries, q_vecs, strict=True)},
        )
        print(f"[export] Cached {len(unique_queries)} query vectors.", flush=True)

        graph_preds = []
        for sk in ctx["skills"]:
            hits = win_ret.retrieve(sk.query_text("full_indicators"), top_k=30, skill_id=sk.skill_id)
            for h in hits:
                graph_preds.append(h.model_dump())
        (out_dir / "best_small_sota_graph_predictions.json").write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "model_name": "best_small_sota",
                    "selected_variant": best["model_name"],
                    "base_model": best["base_model"],
                    "predictions": graph_preds,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        save_state(out_dir, state)
        print(f"[export] Saved {len(graph_preds)} graph predictions. EXPORT COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
"""


def clear_hf_cache() -> None:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if hub_dir.exists():
        for entry in hub_dir.glob("models--*"):
            shutil.rmtree(entry, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-dir", type=Path, default=None)
    parser.parse_known_args()

    import torch

    print("=== COLAB T4 SUBPROCESS-ISOLATED SOTA BENCHMARK ===", flush=True)
    print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB", flush=True)

    repo_dir = "/content/semantic-skill-explorer"
    if not os.path.exists(repo_dir):
        run(["git", "clone", "--depth", "1", "https://github.com/ashenclock/semantic-skill-explorer.git", repo_dir])
    else:
        run(["git", "pull", "origin", "main"], cwd=repo_dir)

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers>=4.51.0",
            "sentence-transformers>=4.1.0",
            "gensim",
            "rank-bm25",
            "pymupdf",
            "umap-learn",
            "pydantic",
            "pyyaml",
            "httpx",
            "seaborn",
            "accelerate",
            "protobuf",
            "sentencepiece",
        ]
    )
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=repo_dir)

    worker_path = Path("/tmp/sota_worker.py")
    worker_path.write_text(WORKER_CODE, encoding="utf-8")

    # Phase 0: init reference leaderboard
    run([sys.executable, str(worker_path), "--task", "init"], cwd=repo_dir)

    # Phase 1: zero-shot SOTA models (each in a fresh OS process + HF cache wipe)
    zero_shot_jobs = [
        ["--task", "zeroshot", "--model-name", "techwolf_jobbert_v3", "--hf-id", "TechWolf/JobBERT-v3", "--category", "hr_domain_sota", "--params-m", "278.0", "--prefix-mode", "none", "--batch-size", "16", "--asym"],
        ["--task", "zeroshot", "--model-name", "techwolf_context_skill", "--hf-id", "TechWolf/ConTeXT-Skill-Extraction-base", "--category", "hr_domain_sota", "--params-m", "109.5", "--prefix-mode", "none", "--batch-size", "16"],
        ["--task", "zeroshot", "--model-name", "multilingual_e5_base_zeroshot", "--hf-id", "intfloat/multilingual-e5-base", "--category", "zero_shot_sota", "--params-m", "278.0", "--prefix-mode", "e5", "--batch-size", "16"],
        ["--task", "zeroshot", "--model-name", "multilingual_e5_large_instruct", "--hf-id", "intfloat/multilingual-e5-large-instruct", "--category", "zero_shot_sota", "--params-m", "559.9", "--prefix-mode", "instruct_it", "--batch-size", "12", "--fp16"],
        ["--task", "zeroshot", "--model-name", "snowflake_arctic_embed_l_v2", "--hf-id", "Snowflake/snowflake-arctic-embed-l-v2.0", "--category", "zero_shot_sota", "--params-m", "567.8", "--prefix-mode", "query_only", "--batch-size", "12", "--fp16", "--trust-remote-code"],
        ["--task", "zeroshot", "--model-name", "qwen3_embedding_0.6b", "--hf-id", "Qwen/Qwen3-Embedding-0.6B", "--category", "zero_shot_sota", "--params-m", "595.8", "--prefix-mode", "instruct_it", "--batch-size", "4", "--fp16"],
        ["--task", "zeroshot", "--model-name", "deepmount_ita_search", "--hf-id", "DeepMount00/Ita-Search", "--category", "zero_shot_sota", "--params-m", "595.8", "--prefix-mode", "instruct_it", "--batch-size", "4", "--fp16"],
    ]
    for job_args in zero_shot_jobs:
        rc = run([sys.executable, str(worker_path), *job_args], cwd=repo_dir, allow_fail=True)
        if rc != 0:
            print(f"[main] Subprocess returned exit {rc} for {job_args[3]} (continuing cleanly)", flush=True)
        clear_hf_cache()

    # Phase 2: compact domain-adapted fine-tuning (<=300M, each in a fresh OS process)
    ft_jobs = [
        ["--task", "finetune", "--model-name", "finetuned_v2_hardneg_110m", "--hf-id", "nickprock/sentence-bert-base-italian-xxl-uncased", "--params-m", "110.7", "--prefix-mode", "none", "--batch-size", "16", "--grad-accum", "2"],
        ["--task", "finetune", "--model-name", "finetuned_e5_base_hardneg_278m", "--hf-id", "intfloat/multilingual-e5-base", "--params-m", "278.0", "--prefix-mode", "e5", "--batch-size", "16", "--grad-accum", "2"],
    ]
    for job_args in ft_jobs:
        rc = run([sys.executable, str(worker_path), *job_args], cwd=repo_dir, allow_fail=True)
        if rc != 0:
            print(f"[main] Fine-tune subprocess returned exit {rc} for {job_args[3]} (continuing cleanly)", flush=True)
        clear_hf_cache()

    # Phase 3: select winner & export portable cache + query vectors + graph predictions
    run([sys.executable, str(worker_path), "--task", "export"], cwd=repo_dir)

    results_tar = "/content/colab_sota_results.tar.gz"
    ckpt_tar = "/content/best_small_sota_ckpt.tar.gz"
    run(["tar", "-czf", results_tar, "-C", repo_dir, "results/colab_sota"], cwd=repo_dir)
    run(["tar", "-czf", ckpt_tar, "-C", repo_dir, "models/checkpoints/best_small_sota"], cwd=repo_dir)

    for p in (results_tar, ckpt_tar):
        size_mb = Path(p).stat().st_size / (1024 * 1024)
        print(f"PACKAGED {p}: {size_mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()

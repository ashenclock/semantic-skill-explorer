"""Google Colab CUDA v2 SOTA Experiment: Multi-Agent Hard-Negative Contrastive Fine-Tuning
+ Contextual Chunking + Blind 3-Agent Semantic Consensus Evaluation (Zero Leakage).

Evaluates every model strictly on the 25 held-out test résumés (702 passages, 2,106 pairs)
using:
  - Training/validation/Platt-calibration/threshold selection STRICTLY on `dev_resume_ids` (80 CVs)
  - Final evaluation on the blind 3-agent semantic consensus (`llm_panel_silver_test.csv`)
  - Separate development folds for training, early stopping, and calibration.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"


def run(cmd: list[str], cwd: str | None = None) -> None:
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
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=None,
        help="Optional directory containing panel consensus exports (defaults to cloned repo's data/annotations)",
    )
    # Use parse_known_args so Jupyter/Colab kernel launcher flags (`-f <kernel.json>`) don't break execution
    options, _ = parser.parse_known_args()

    import torch

    print("=== COLAB V2 HARD-NEGATIVE SOTA TELEMETRY ===", flush=True)
    print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB", flush=True)

    repo_dir = "/content/semantic-skill-explorer"
    if not os.path.exists(repo_dir):
        run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ashenclock/semantic-skill-explorer.git",
                repo_dir,
            ]
        )
    else:
        run(["git", "pull", "origin", "main"], cwd=repo_dir)

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "sentence-transformers",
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

    panel_dir = Path(repo_dir) / "data" / "annotations"
    panel_dir.mkdir(parents=True, exist_ok=True)
    source_dir = options.annotations_dir if options.annotations_dir is not None else panel_dir
    inputs = [
        source_dir / name
        for name in (
            "llm_panel_silver_dev.csv",
            "llm_panel_silver_test.csv",
            "llm_panel_dev_hard_negatives.json",
        )
    ]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing panel exports: " + ", ".join(missing))
    for source in inputs:
        target = panel_dir / source.name
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)

    eval_script = r"""
import gc
import json
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd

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
from semantic_skill_explorer.models.contrastive import (
    ContrastiveTrainConfig,
    build_verified_contrastive_pairs,
    train_contrastive_biencoder,
)
from semantic_skill_explorer.models.hardware import detect_hardware, release_accelerator_cache
from semantic_skill_explorer.models.hybrid import HybridRRFRetriever
from semantic_skill_explorer.models.lexical import BM25Retriever
from semantic_skill_explorer.models.neural import CrossEncoderReranker, DenseBiEncoderRetriever
from semantic_skill_explorer.models.registry import build_retriever
from semantic_skill_explorer.schemas import PassageRecord

cfg = load_config("configs/colab_l4_24gb.yaml")
hw = detect_hardware("cuda")
processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
results_dir = resolve_path("results/colab_v2")
results_dir.mkdir(parents=True, exist_ok=True)
ckpt_dir = resolve_path(cfg["training"]["checkpoint_dir"]) / "finetuned_italian_biencoder_v2_hardneg"

passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
manifest = load_split_manifest(processed_dir / "splits.json")
skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))

panel_dev_anns = load_annotations_csv(ann_dir / "llm_panel_silver_dev.csv")
panel_test_anns = load_annotations_csv(ann_dir / "llm_panel_silver_test.csv")
hard_neg_payload = json.loads((ann_dir / "llm_panel_dev_hard_negatives.json").read_text())
hard_neg_pairs = {tuple(pair) for pair in hard_neg_payload["hard_negative_pairs"]}

dev_rids = set(manifest.dev_resume_ids)
test_rids = set(manifest.test_resume_ids)
if (
    dev_rids & test_rids
    or not {a.resume_id for a in panel_dev_anns} <= dev_rids
    or not {a.resume_id for a in panel_test_anns} <= test_rids
):
    raise ValueError("Panel labels must belong to their declared, disjoint résumé splits")

dev_passages = [p for p in passages if p.resume_id in dev_rids]
test_passages = [p for p in passages if p.resume_id in test_rids]
skill_ids = {skill.skill_id for skill in skills}
dev_passage_ids = {p.passage_id: p.resume_id for p in dev_passages}
test_passage_ids = {p.passage_id: p.resume_id for p in test_passages}
for annotations, passage_ids in ((panel_dev_anns, dev_passage_ids), (panel_test_anns, test_passage_ids)):
    pairs = {(a.passage_id, a.skill_id) for a in annotations}
    if len(pairs) != len(annotations) or any(
        a.label_source != "silver_weak"
        or a.annotator_id != "llm_panel_consensus_v1"
        or passage_ids.get(a.passage_id) != a.resume_id
        or a.skill_id not in skill_ids
        for a in annotations
    ):
        raise ValueError("Invalid or duplicate panel labels")
if len(panel_test_anns) != len(test_passages) * len(skills):
    raise ValueError("The held-out panel must label every passage–skill pair")
dev_negative_pairs = {(a.passage_id, a.skill_id) for a in panel_dev_anns if a.label == 0}
if not hard_neg_pairs <= dev_negative_pairs:
    raise ValueError("Hard negatives must be reviewed development passage–skill pairs")


# ------------------------------------------------------------------
# 1. Contrastive Fine-Tuning v2: Contextual Chunks + Verified Hard Negatives
#    Strictly on dev_resume_ids (folds 2–4 train, fold 0 validation, fold 1 calibration)!
# ------------------------------------------------------------------
val_rids = {rid for rid, f in manifest.dev_folds.items() if f == 0}
cal_rids = {rid for rid, f in manifest.dev_folds.items() if f == 1}
train_rids = dev_rids - val_rids - cal_rids
if not all((train_rids, val_rids, cal_rids)):
    raise ValueError("The benchmark requires separate training, validation, and calibration résumés")

if {a.label for a in panel_dev_anns if a.resume_id in cal_rids} != {0, 1}:
    raise ValueError("The calibration fold needs reviewed positives and negatives")

train_pairs = build_verified_contrastive_pairs(
    dev_passages,
    skills,
    panel_dev_anns,
    allowed_resume_ids=train_rids,
    max_neg_per_pos=3,
    seed=42,
    use_contextual_text=True,
    hard_negative_pairs=hard_neg_pairs,
    hard_negative_ratio=0.75,
)
val_pairs = build_verified_contrastive_pairs(
    dev_passages,
    skills,
    panel_dev_anns,
    allowed_resume_ids=val_rids,
    max_neg_per_pos=3,
    seed=42,
    use_contextual_text=True,
    hard_negative_pairs=hard_neg_pairs,
    hard_negative_ratio=0.75,
)
print(
    f"[v2-train] train_pairs={len(train_pairs)} "
    f"(pos={sum(1 for x in train_pairs if x.label==1)}, neg={sum(1 for x in train_pairs if x.label==0)}) | "
    f"val_pairs={len(val_pairs)}",
    flush=True,
)

tcfg = ContrastiveTrainConfig(
    base_model=cfg["models"]["pretrained_italian_model"],
    output_dir=str(ckpt_dir),
    preferred_device="cuda",
    mixed_precision="auto",
    batch_size=16,
    gradient_accumulation_steps=2,
    max_seq_length=256,
    gradient_checkpointing=True,
    learning_rate=2.0e-5,
    epochs=4,
    early_stopping_patience=2,
    seed=42,
    margin=0.25,
)
train_summary = train_contrastive_biencoder(train_pairs, val_pairs, tcfg, is_smoke_test=False)
print(f"[v2-train] Done! elapsed={train_summary.elapsed_seconds:.1f}s, peak_vram={train_summary.peak_vram_mb}MB, val_hist={train_summary.val_metric_history}", flush=True)
(results_dir / "v2_hardneg_training.json").write_text(
    json.dumps(train_summary.model_dump(), indent=2), encoding="utf-8"
)
release_accelerator_cache()

# ------------------------------------------------------------------
# 2. Rigorous Anti-Leakage Benchmark on Blind 3-Agent Semantic Consensus
#    - Reserved development fold for thresholds and per-skill Platt calibration
#    - Final single-shot evaluation on 25 held-out test résumés (2,106 pairs)
#    - Grouped bootstrap 95% CIs by resume_id (1,000 resamples)
# ------------------------------------------------------------------
dev_ann_lookup = {(a.passage_id, a.skill_id): a for a in panel_dev_anns}
test_ann_lookup = {(a.passage_id, a.skill_id): a for a in panel_test_anns}

def score_split(retriever, fit_passages, eval_passages, ann_lookup):
    retriever.fit(fit_passages)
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
            if ann is None:
                continue
            ranked_rels.append(int(ann.relevance_grade))
        retrieval_rows.append((ranked_rels, [int(ann_lookup[(p.passage_id, sk.skill_id)].relevance_grade) for p in eval_passages if (p.passage_id, sk.skill_id) in ann_lookup]))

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

# Sequential memory-safe model evaluation groups (avoids holding all heavy models in 12.7 GB RAM)
summary_rows = []
detailed_out = {}

def _save_progress() -> None:
    pd.DataFrame(summary_rows).to_csv(results_dir / "blind_panel_benchmark.csv", index=False)
    (results_dir / "blind_panel_benchmark.json").write_text(
        json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "hardware": hw.model_dump(),
            "label_source": "silver_weak",
            "annotator_id": "llm_panel_consensus_v1",
            "provenance_note": "Evaluated on blind 3-agent semantic panel consensus (25 held-out CVs, 702 passages, 2,106 pairs); strictly separated from human_gold.",
            "summary": summary_rows,
            "details": detailed_out,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

def _evaluate_one(mname: str, retriever) -> None:
    print(f"[eval-panel] Evaluating {mname} (development calibration + held-out test)...", flush=True)
    fit_ps = [p for p in dev_passages if p.resume_id in train_rids]
    cal_ps = [p for p in dev_passages if p.resume_id in cal_rids]
    cal_y, cal_s, _, _, cal_sk, _, _ = score_split(retriever, fit_ps, cal_ps, dev_ann_lookup)
    dev_thr = tune_threshold_on_dev(np.array(cal_s), np.array(cal_y))
    calibrator = PerSkillCalibrator(method="platt").fit(np.array(cal_s), np.array(cal_y), cal_sk)
    cal_probs = calibrator.predict_proba(np.array(cal_s), cal_sk)

    # Single-shot held-out blind test evaluation
    ty, ts, te, tr, tsk, t_ret_rows, lat_ms = score_split(retriever, fit_ps, test_passages, test_ann_lookup)
    t_probs = calibrator.predict_proba(np.array(ts), tsk)

    preds = [int(score >= dev_thr) for score in ts]
    cls_raw = compute_classification_metrics(ty, preds, explicitness=te)
    cal_metrics = compute_calibration_metrics(ty, t_probs, raw_scores=ts)
    op_points = select_operating_points_on_dev(cal_probs, np.array(cal_y), t_probs, np.array(ty), eval_explicitness=te)

    # Retrieval metrics across the 3 skills on test
    ranked = {sk.skill_id: row[0] for sk, row in zip(skills, t_ret_rows, strict=True)}
    ideal = {sk.skill_id: row[1] for sk, row in zip(skills, t_ret_rows, strict=True)}
    ret_metrics = compute_retrieval_metrics(
        ranked,
        {sid: sum(grade > 0 for grade in grades) for sid, grades in ideal.items()},
        ideal_relevances_by_query=ideal,
    )

    # Grouped bootstrap 95% CI by resume_id (25 clusters)
    f1_ci = grouped_bootstrap_ci(
        group_ids=tr,
        metric_fn=lambda ix: compute_classification_metrics(
            [ty[i] for i in ix], [preds[i] for i in ix]
        )["macro_f1"],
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
    summary_rows.append(row)
    detailed_out[mname] = {
        "summary": row,
        "classification_raw": cls_raw,
        "calibration": cal_metrics,
        "operating_points": op_points,
        "retrieval": ret_metrics,
    }
    _save_progress()
    print(
        f"   -> {mname:22s} | Macro-F1={row['macro_f1']:.4f} | Cal Pos-F1={row['f1_pos_cal_f1']:.4f} | "
        f"PR-AUC={row['pr_auc']:.4f} | ImplRec(F2)={row['implicit_recall_cal_f2']} | nDCG@5={row['ndcg@5']:.4f}",
        flush=True,
    )

# Group 1: Lexical baselines
for mname in ("exact_keyword", "tfidf_cosine", "bm25"):
    _evaluate_one(mname, build_retriever(mname, config=cfg))

# Group 2: Pretrained Italian bi-encoder
sbert_it = DenseBiEncoderRetriever(
    model_name_or_path=cfg["models"]["pretrained_italian_model"],
    model_name="italian_biencoder",
    preferred_device="cuda",
    max_seq_length=256,
    cache_dir=cfg.get("cache", {}).get("dir", "data/cache"),
    use_contextual_text=True,
)
_evaluate_one("italian_biencoder", sbert_it)
del sbert_it
gc.collect()
release_accelerator_cache()

# Group 3: BGE-M3 zero-shot + Hybrid RRF (max_seq_length=256 to prevent T4 padding spikes)
bge_m3 = DenseBiEncoderRetriever(
    model_name_or_path=cfg["models"]["pretrained_multilingual_model"],
    model_name="bge_m3",
    preferred_device="cuda",
    max_seq_length=256,
    cache_dir=cfg.get("cache", {}).get("dir", "data/cache"),
    use_contextual_text=True,
)
_evaluate_one("bge_m3_zeroshot", bge_m3)
_evaluate_one(
    "hybrid_rrf_bge_m3",
    HybridRRFRetriever(BM25Retriever(), bge_m3, rrf_k=60, model_name="hybrid_rrf_bge_m3"),
)
del bge_m3
gc.collect()
release_accelerator_cache()

# Group 4: Fine-tuned v2 hard-negative bi-encoder + Hybrid RRF + Cross-Encoder reranker
v2_ret = DenseBiEncoderRetriever(
    model_name_or_path=str(ckpt_dir),
    model_name="finetuned_v2_hardneg",
    preferred_device="cuda",
    max_seq_length=256,
    use_contextual_text=True,
)
_evaluate_one("finetuned_v2_hardneg", v2_ret)
_evaluate_one(
    "hybrid_rrf_v2",
    HybridRRFRetriever(BM25Retriever(), v2_ret, rrf_k=60, model_name="hybrid_rrf_v2"),
)
reranker = CrossEncoderReranker(
    model_name_or_path=cfg["models"]["pretrained_reranker_model"],
    preferred_device="cuda",
    batch_size=16,
    max_length=256,
    cache_dir=cfg.get("cache", {}).get("dir", "data/cache"),
)
_evaluate_one(
    "hybrid_rrf_v2_rerank",
    HybridRRFRetriever(BM25Retriever(), v2_ret, reranker=reranker, rrf_k=60, rerank_top_n=25, model_name="hybrid_rrf_v2_rerank"),
)
del reranker, v2_ret
gc.collect()
release_accelerator_cache()

_save_progress()
print("V2 BLIND CONSENSUS BENCHMARK COMPLETE!", flush=True)
"""
    run([sys.executable, "-c", eval_script], cwd=repo_dir)

    tar_path = "/content/colab_v2_results.tar.gz"
    run(["tar", "-czf", tar_path, "-C", repo_dir, "results/colab_v2"], cwd=repo_dir)
    print(f"\nDONE! Packaged v2 results to {tar_path}", flush=True)


if __name__ == "__main__":
    main()

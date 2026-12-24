"""Google Colab T4 Head-to-Head SOTA Comparison & Best Small Model Export.

Benchmarks 2025-2026 HR-NLP and multilingual MTEB SOTA models strictly against
the blind 3-agent semantic consensus panel (25 held-out Italian CVs, 702 passages,
2,106 pairs) using zero-leakage dev calibration (`cal_rids` fold 1) and 1,000-resample
grouped bootstrap 95% CIs by `resume_id`.

Exports:
  - `/content/colab_sota_results.tar.gz`: compact benchmark JSON/CSV, precomputed
    3,342-passage `.npz` cache (portable `cache_model_id="best_small_sota"`),
    precomputed SQLite query vectors, and top-30 graph predictions JSON.
  - `/content/best_small_sota_ckpt.tar.gz`: winning compact (<=300M) model checkpoint
    + `sota_selection_manifest.json` so the local app never needs to train/fine-tune.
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
        help="Optional directory with panel consensus exports (defaults to cloned repo data/annotations)",
    )
    # parse_known_args keeps Jupyter/Colab kernel launcher `-f <kernel.json>` flags harmless
    options, _ = parser.parse_known_args()

    import torch

    print("=== COLAB T4 SOTA HEAD-TO-HEAD TELEMETRY ===", flush=True)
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

    # Install deps without overwriting Colab's CUDA PyTorch wheel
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

    panel_dir = Path(repo_dir) / "data" / "annotations"
    panel_dir.mkdir(parents=True, exist_ok=True)
    source_dir = options.annotations_dir if options.annotations_dir is not None else panel_dir
    for fname in (
        "llm_panel_silver_dev.csv",
        "llm_panel_silver_test.csv",
        "llm_panel_dev_hard_negatives.json",
    ):
        src = source_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required panel file: {src}")
        dst = panel_dir / fname
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)

    eval_script = r"""
import gc
import json
import shutil
import traceback
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd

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
from semantic_skill_explorer.models.hardware import detect_hardware, release_accelerator_cache
from semantic_skill_explorer.models.neural import DenseBiEncoderRetriever
from semantic_skill_explorer.schemas import PassageRecord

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
assert not (dev_rids & test_rids), "Dev/test résumé overlap detected"
assert {a.resume_id for a in panel_dev_anns} <= dev_rids
assert {a.resume_id for a in panel_test_anns} <= test_rids

val_rids = {rid for rid, f in manifest.dev_folds.items() if f == 0}
cal_rids = {rid for rid, f in manifest.dev_folds.items() if f == 1}
train_rids = dev_rids - val_rids - cal_rids

dev_passages = [p for p in passages if p.resume_id in dev_rids]
cal_passages = [p for p in dev_passages if p.resume_id in cal_rids]
fit_passages = [p for p in dev_passages if p.resume_id in train_rids]
test_passages = [p for p in passages if p.resume_id in test_rids]

dev_ann_lookup = {(a.passage_id, a.skill_id): a for a in panel_dev_anns}
test_ann_lookup = {(a.passage_id, a.skill_id): a for a in panel_test_anns}

INSTRUCT_IT = (
    "Instruct: Given an Italian behavioral skill definition, retrieve resume passages "
    "demonstrating behavioral evidence of that skill\nQuery: "
)

# Reference rows already computed on the exact same blind 25-CV panel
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

summary_rows = []
detailed_out = {}
errors_log = {}

# Load existing reference rows for unified head-to-head table
ref_path = exp_dir / "blind_panel_benchmark.json"
if ref_path.exists():
    ref_json = json.loads(ref_path.read_text(encoding="utf-8"))
    for row in ref_json.get("summary", []):
        mname = row.get("model_name", "")
        if mname == "finetuned_v2_hardneg":
            # Will also re-evaluate/export fresh finetuned_v2_hardneg_110m checkpoint
            continue
        cat, params_m = REF_META.get(mname, ("reference", None))
        enriched = dict(row)
        enriched["category"] = cat
        enriched["param_count_m"] = params_m
        enriched["hf_model_id"] = "reference_from_blind_panel_benchmark"
        enriched["is_new_sota_run"] = False
        summary_rows.append(enriched)
        if mname in ref_json.get("details", {}):
            detailed_out[mname] = ref_json["details"][mname]

ens_path = exp_dir / "gated_ensemble_blind_panel.json"
if ens_path.exists():
    ens_json = json.loads(ens_path.read_text(encoding="utf-8"))
    ens_row = ens_json.get("gated_fusion_ensemble", {}).get("summary")
    if isinstance(ens_row, dict):
        enriched = dict(ens_row)
        enriched["category"] = "hybrid_ensemble"
        enriched["param_count_m"] = 300.0
        enriched["hf_model_id"] = "PerSkillGatedFusion (5 cached models)"
        enriched["is_new_sota_run"] = False
        summary_rows.append(enriched)

def save_progress() -> None:
    df = pd.DataFrame(summary_rows)
    if not df.empty and "pr_auc" in df.columns:
        df = df.sort_values("pr_auc", ascending=False).reset_index(drop=True)
    df.to_csv(out_dir / "sota_head_to_head_benchmark.csv", index=False)
    (out_dir / "sota_head_to_head_benchmark.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "hardware": hw.model_dump(),
                "label_source": "silver_weak",
                "annotator_id": "llm_panel_consensus_v1",
                "provenance_note": (
                    "Head-to-head comparison on the blind 3-agent semantic panel consensus "
                    "(25 held-out CVs, 702 passages, 2,106 pairs; calibration strictly on dev fold 1)."
                ),
                "summary": df.to_dict(orient="records") if not df.empty else [],
                "details": detailed_out,
                "errors": errors_log,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

def score_split(retriever, eval_passages, ann_lookup):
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

def evaluate_retriever(mname: str, retriever, *, category: str, param_count_m: float, hf_model_id: str):
    print(f"\n[sota-eval] Evaluating {mname} ({hf_model_id}, {param_count_m:.1f}M)...", flush=True)
    # Encode ONLY cal + test passages to avoid wasting time encoding train_rids for zero-shot models
    retriever.fit(cal_passages + test_passages)
    cal_y, cal_s, _, _, cal_sk, _, _ = score_split(retriever, cal_passages, dev_ann_lookup)
    dev_thr = tune_threshold_on_dev(np.array(cal_s), np.array(cal_y))
    calibrator = PerSkillCalibrator(method="platt").fit(np.array(cal_s), np.array(cal_y), cal_sk)
    cal_probs = calibrator.predict_proba(np.array(cal_s), cal_sk)

    ty, ts, te, tr, tsk, t_ret_rows, lat_ms = score_split(retriever, test_passages, test_ann_lookup)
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
    summary_rows.append(row)
    detailed_out[mname] = {
        "summary": row,
        "classification_raw": cls_raw,
        "calibration": cal_metrics,
        "operating_points": op_points,
        "retrieval": ret_metrics,
    }
    save_progress()
    print(
        f"   -> {mname:30s} | PR-AUC={row['pr_auc']:.4f} [{row['pr_auc_ci_low']:.3f},{row['pr_auc_ci_high']:.3f}] "
        f"| Macro-F1={row['macro_f1']:.4f} | nDCG@5={row['ndcg@5']:.4f} | ImplRec(F2)={row['implicit_recall_cal_f2']}",
        flush=True,
    )
    return row

class JobBERTAsymEncoder:
    # Adapts TechWolf/JobBERT-v3 `2_Asym` dict-based input if needed; falls back cleanly to plain strings.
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
                probe = model.encode([{role: texts[0]}], batch_size=1, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
                if np.asarray(probe).size > 0:
                    self._use_asym_dict = True
            except Exception:
                self._use_asym_dict = False
        inp = [{role: t} for t in texts] if self._use_asym_dict else texts
        raw = model.encode(inp, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return l2_normalize(np.asarray(raw, dtype=np.float32))

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._encode_role(texts, "positive")

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self._encode_role(queries, "anchor")

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        return self._encode_role(passages, "positive")

# ------------------------------------------------------------------
# 1. Zero-Shot 2025-2026 HR-NLP & Multilingual MTEB SOTA Models
# ------------------------------------------------------------------
ZERO_SHOT_SPECS = [
    ("techwolf_jobbert_v3", "TechWolf/JobBERT-v3", "hr_domain_sota", 278.0, "", "", 16, False, True),
    ("techwolf_context_skill", "TechWolf/ConTeXT-Skill-Extraction-base", "hr_domain_sota", 109.5, "", "", 16, False, False),
    ("multilingual_e5_base_zeroshot", "intfloat/multilingual-e5-base", "zero_shot_sota", 278.0, "query: ", "passage: ", 16, False, False),
    ("multilingual_e5_large_instruct", "intfloat/multilingual-e5-large-instruct", "zero_shot_sota", 559.9, INSTRUCT_IT, "", 16, False, False),
    ("snowflake_arctic_embed_l_v2", "Snowflake/snowflake-arctic-embed-l-v2.0", "zero_shot_sota", 567.8, "query: ", "", 16, True, False),
    ("qwen3_embedding_0.6b", "Qwen/Qwen3-Embedding-0.6B", "zero_shot_sota", 595.8, INSTRUCT_IT, "", 8, False, False),
    ("deepmount_ita_search", "DeepMount00/Ita-Search", "zero_shot_sota", 595.8, INSTRUCT_IT, "", 8, False, False),
]

compact_candidates: list[dict] = []

for mname, hf_id, category, params_m, q_pref, p_pref, bs, trust_rc, is_asym in ZERO_SHOT_SPECS:
    try:
        if is_asym:
            ret = DenseBiEncoderRetriever(
                encoder=JobBERTAsymEncoder(hf_id, batch_size=bs, max_seq_length=256),
                model_name=mname,
                use_contextual_text=True,
            )
        else:
            ret = DenseBiEncoderRetriever(
                model_name_or_path=hf_id,
                model_name=mname,
                preferred_device="cuda",
                batch_size=bs,
                max_seq_length=256,
                query_prefix=q_pref,
                passage_prefix=p_pref,
                trust_remote_code=trust_rc,
                use_contextual_text=True,
            )
        row = evaluate_retriever(mname, ret, category=category, param_count_m=params_m, hf_model_id=hf_id)
        if params_m <= 300.0:
            compact_candidates.append({
                "model_name": mname,
                "base_model": hf_id,
                "ckpt_dir": None,
                "param_count_m": params_m,
                "query_prefix": q_pref,
                "passage_prefix": p_pref,
                "row": row,
            })
        del ret
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"   [WARN] Skipping {mname} ({hf_id}): {msg}", flush=True)
        traceback.print_exc()
        errors_log[mname] = msg
        save_progress()
    finally:
        gc.collect()
        release_accelerator_cache()

# ------------------------------------------------------------------
# 2. Compact Domain-Adapted Fine-Tuned Candidates (<=300M, Dev Only!)
# ------------------------------------------------------------------
FT_CANDIDATES = [
    (
        "finetuned_v2_hardneg_110m",
        cfg["models"]["pretrained_italian_model"],
        110.7,
        "",
        "",
        16,
        2,
    ),
    (
        "finetuned_e5_base_hardneg_278m",
        "intfloat/multilingual-e5-base",
        278.0,
        "query: ",
        "passage: ",
        16,
        2,
    ),
]

training_summaries = {}

for mname, base_model, params_m, q_pref, p_pref, bs, grad_acc in FT_CANDIDATES:
    try:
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
            query_prefix=q_pref,
            passage_prefix=p_pref,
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
            query_prefix=q_pref,
            passage_prefix=p_pref,
        )
        ckpt_dir = ckpt_root / mname
        print(
            f"\n[sota-ft] Training {mname} ({base_model}) | train={len(train_pairs)} val={len(val_pairs)}",
            flush=True,
        )
        tcfg = ContrastiveTrainConfig(
            base_model=base_model,
            output_dir=str(ckpt_dir),
            preferred_device="cuda",
            mixed_precision="fp16",
            batch_size=bs,
            gradient_accumulation_steps=grad_acc,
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
        training_summaries[mname] = tsum.model_dump()
        print(
            f"[sota-ft] {mname} done in {tsum.elapsed_seconds:.1f}s | peak_vram={tsum.peak_vram_mb}MB | val={tsum.val_metric_history}",
            flush=True,
        )
        release_accelerator_cache()

        ret = DenseBiEncoderRetriever(
            model_name_or_path=str(ckpt_dir),
            model_name=mname,
            preferred_device="cuda",
            batch_size=16,
            max_seq_length=256,
            query_prefix=q_pref,
            passage_prefix=p_pref,
            use_contextual_text=True,
        )
        row = evaluate_retriever(
            mname,
            ret,
            category="finetuned_compact",
            param_count_m=params_m,
            hf_model_id=base_model,
        )
        compact_candidates.append({
            "model_name": mname,
            "base_model": base_model,
            "ckpt_dir": str(ckpt_dir),
            "param_count_m": params_m,
            "query_prefix": q_pref,
            "passage_prefix": p_pref,
            "row": row,
        })
        del ret
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"   [WARN] Skipping fine-tune {mname}: {msg}", flush=True)
        traceback.print_exc()
        errors_log[mname] = msg
        save_progress()
    finally:
        gc.collect()
        release_accelerator_cache()

(out_dir / "sota_training_summaries.json").write_text(
    json.dumps(training_summaries, indent=2), encoding="utf-8"
)

# ------------------------------------------------------------------
# 3. Select Best Small SOTA Model (<=300M) & Precompute Full Corpus Cache
# ------------------------------------------------------------------
if not compact_candidates:
    raise RuntimeError("No compact model candidates succeeded!")

best = max(
    compact_candidates,
    key=lambda c: (float(c["row"]["pr_auc"]), float(c["row"]["macro_f1"])),
)
print(
    f"\n=== BEST SMALL SOTA WINNER: {best['model_name']} "
    f"(PR-AUC={best['row']['pr_auc']:.4f}, Macro-F1={best['row']['macro_f1']:.4f}, "
    f"params={best['param_count_m']:.1f}M) ===",
    flush=True,
)

winner_dir = ckpt_root / "best_small_sota"
if winner_dir.exists():
    shutil.rmtree(winner_dir)

if best["ckpt_dir"] is not None:
    shutil.copytree(best["ckpt_dir"], winner_dir)
    # Drop duplicate pytorch_model.bin if safetensors exists to keep download compact
    if (winner_dir / "model.safetensors").exists() and (winner_dir / "pytorch_model.bin").exists():
        (winner_dir / "pytorch_model.bin").unlink()
else:
    from sentence_transformers import SentenceTransformer
    winner_dir.mkdir(parents=True, exist_ok=True)
    m_tmp = SentenceTransformer(best["base_model"], device="cuda")
    m_tmp.save(str(winner_dir))
    del m_tmp
    gc.collect()
    release_accelerator_cache()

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

# Precompute portable full 3,342-passage embeddings + query vectors + graph predictions ON COLAB T4!
print("\n[sota-export] Precomputing full 3,342-passage cache & query vectors for best_small_sota...", flush=True)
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
win_ret.fit(passages)
_, full_mat = win_ret.index.get_matrix()
emb_cache = PersistentEmbeddingCache(cache_export_dir)
npz_path = emb_cache.save_embeddings(
    passages,
    full_mat,
    model_name="best_small_sota",
    model_id="best_small_sota",
    use_contextual=True,
)
print(f"[sota-export] Saved portable corpus embeddings -> {npz_path} (shape={full_mat.shape})", flush=True)

# Precompute preset queries & all ESCO taxonomy query modes into portable SQLite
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
for sk in skills:
    for qmode in ("labels", "labels_synonyms", "full_indicators"):
        preset_queries.append(sk.query_text(qmode))
unique_queries = list(dict.fromkeys(preset_queries))
q_vecs = win_ret.encoder.encode_queries(unique_queries)
vec_cache = PersistentVectorCache(cache_export_dir)
ns = f"q:{best['query_prefix']}"
vec_cache.set_many(
    "best_small_sota",
    ns,
    {q: np.asarray(v, dtype=np.float32) for q, v in zip(unique_queries, q_vecs, strict=True)},
)
print(f"[sota-export] Cached {len(unique_queries)} query vectors in {vec_cache.db_path}", flush=True)

# Precompute top-30 Skill Evidence Graph predictions per ESCO skill
graph_preds = []
for sk in skills:
    q = sk.query_text("full_indicators")
    hits = win_ret.retrieve(q, top_k=30, skill_id=sk.skill_id)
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
print(f"[sota-export] Saved {len(graph_preds)} graph predictions.", flush=True)

del win_ret
gc.collect()
release_accelerator_cache()

# Store manifest copy inside results too
(out_dir / "best_small_sota_manifest.json").write_text(
    json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8"
)

save_progress()
print("\n=== COLAB SOTA HEAD-TO-HEAD COMPLETE! ===", flush=True)
"""
    run([sys.executable, "-c", eval_script], cwd=repo_dir)

    results_tar = "/content/colab_sota_results.tar.gz"
    run(["tar", "-czf", results_tar, "-C", repo_dir, "results/colab_sota"], cwd=repo_dir)
    ckpt_tar = "/content/best_small_sota_ckpt.tar.gz"
    run(["tar", "-czf", ckpt_tar, "-C", repo_dir, "models/checkpoints/best_small_sota"], cwd=repo_dir)

    print(f"\nPACKAGED:\n  - {results_tar}\n  - {ckpt_tar}", flush=True)
    for p in (results_tar, ckpt_tar):
        size_mb = Path(p).stat().st_size / (1024 * 1024)
        print(f"    {p}: {size_mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()

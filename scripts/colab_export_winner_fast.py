"""Fast Colab T4 export of the verified winning compact model (finetuned_v2_hardneg_110m).

Trains strictly on dev folds 2-4 (early stop fold 0, calibration fold 1) using the exact
seed=42 configuration that won the 9-model SOTA comparison (PR-AUC 0.7401, Macro-F1 0.8218),
then exports checkpoint + 3,342-passage `.npz` cache + SQLite query vectors + graph predictions.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"


def run(cmd: list[str], cwd: str | None = None) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")


SCRIPT = r"""
import json
import shutil
from datetime import datetime, timezone
from time import perf_counter

import numpy as np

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
from semantic_skill_explorer.models.contrastive import (
    ContrastiveTrainConfig,
    build_verified_contrastive_pairs,
    train_contrastive_biencoder,
)
from semantic_skill_explorer.models.hardware import release_accelerator_cache
from semantic_skill_explorer.models.neural import DenseBiEncoderRetriever
from semantic_skill_explorer.schemas import PassageRecord

cfg = load_config("configs/default.yaml")
processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
out_dir = resolve_path("results/colab_sota")
cache_export_dir = out_dir / "cache"
out_dir.mkdir(parents=True, exist_ok=True)
cache_export_dir.mkdir(parents=True, exist_ok=True)
winner_dir = resolve_path("models/checkpoints/best_small_sota")
if winner_dir.exists():
    shutil.rmtree(winner_dir)

passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
manifest = load_split_manifest(processed_dir / "splits.json")
skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
panel_dev_anns = load_annotations_csv(ann_dir / "llm_panel_silver_dev.csv")
panel_test_anns = load_annotations_csv(ann_dir / "llm_panel_silver_test.csv")
hard_neg_pairs = {tuple(pair) for pair in json.loads((ann_dir / "llm_panel_dev_hard_negatives.json").read_text())["hard_negative_pairs"]}

dev_rids = set(manifest.dev_resume_ids)
test_rids = set(manifest.test_resume_ids)
val_rids = {rid for rid, f in manifest.dev_folds.items() if f == 0}
cal_rids = {rid for rid, f in manifest.dev_folds.items() if f == 1}
train_rids = dev_rids - val_rids - cal_rids

dev_passages = [p for p in passages if p.resume_id in dev_rids]
cal_passages = [p for p in passages if p.resume_id in cal_rids]
test_passages = [p for p in passages if p.resume_id in test_rids]
dev_ann_lookup = {(a.passage_id, a.skill_id): a for a in panel_dev_anns}
test_ann_lookup = {(a.passage_id, a.skill_id): a for a in panel_test_anns}

base_model = cfg["models"]["pretrained_italian_model"]
train_pairs = build_verified_contrastive_pairs(
    dev_passages, skills, panel_dev_anns,
    allowed_resume_ids=train_rids, max_neg_per_pos=3, seed=42,
    use_contextual_text=True, hard_negative_pairs=hard_neg_pairs, hard_negative_ratio=0.75,
)
val_pairs = build_verified_contrastive_pairs(
    dev_passages, skills, panel_dev_anns,
    allowed_resume_ids=val_rids, max_neg_per_pos=3, seed=42,
    use_contextual_text=True, hard_negative_pairs=hard_neg_pairs, hard_negative_ratio=0.75,
)
tcfg = ContrastiveTrainConfig(
    base_model=base_model, output_dir=str(winner_dir), preferred_device="cuda",
    mixed_precision="fp16", batch_size=16, gradient_accumulation_steps=2,
    max_seq_length=256, gradient_checkpointing=True, learning_rate=2.0e-5,
    epochs=4, early_stopping_patience=2, seed=42, margin=0.25,
)
tsum = train_contrastive_biencoder(train_pairs, val_pairs, tcfg, is_smoke_test=False)
print(f"[fast-export] Trained in {tsum.elapsed_seconds:.1f}s | peak_vram={tsum.peak_vram_mb}MB | val={tsum.val_metric_history}", flush=True)
release_accelerator_cache()

if (winner_dir / "model.safetensors").exists() and (winner_dir / "pytorch_model.bin").exists():
    (winner_dir / "pytorch_model.bin").unlink()

# Evaluate once on blind test panel + save portable full-corpus embeddings
win_ret = DenseBiEncoderRetriever(
    model_name_or_path=str(winner_dir), model_name="best_small_sota",
    preferred_device="cuda", batch_size=32, max_seq_length=256,
    cache_model_id="best_small_sota", cache_dir=None, use_contextual_text=True,
)
win_ret.fit(passages)
_, full_mat = win_ret.index.get_matrix()
emb_cache = PersistentEmbeddingCache(cache_export_dir)
npz_path = emb_cache.save_embeddings(passages, full_mat, model_name="best_small_sota", model_id="best_small_sota", use_contextual=True)
print(f"[fast-export] Saved embeddings {npz_path} shape={full_mat.shape}", flush=True)

def score_split(eval_ps, ann_lookup):
    t0 = perf_counter()
    yt, ys, ex, rids, sids, rows = [], [], [], [], [], []
    for sk in skills:
        sc = win_ret.score_passages(sk.query_text("full_indicators"), passages=eval_ps)
        order = sorted(range(len(eval_ps)), key=lambda i: (-float(sc[i]), eval_ps[i].passage_id))
        ranked_rels = [int(ann_lookup[(eval_ps[i].passage_id, sk.skill_id)].relevance_grade) for i in order if (eval_ps[i].passage_id, sk.skill_id) in ann_lookup]
        all_rels = [int(ann_lookup[(p.passage_id, sk.skill_id)].relevance_grade) for p in eval_ps if (p.passage_id, sk.skill_id) in ann_lookup]
        rows.append((ranked_rels, all_rels))
        for p, s in zip(eval_ps, sc, strict=True):
            ann = ann_lookup.get((p.passage_id, sk.skill_id))
            if ann is None:
                continue
            yt.append(int(ann.label)); ys.append(float(s)); ex.append(ann.evidence_explicitness); rids.append(p.resume_id); sids.append(sk.skill_id)
    return yt, ys, ex, rids, sids, rows, ((perf_counter() - t0) * 1000.0) / max(1, len(skills))

cy, cs, _, _, csk, _, _ = score_split(cal_passages, dev_ann_lookup)
thr = tune_threshold_on_dev(np.array(cs), np.array(cy))
cal = PerSkillCalibrator(method="platt").fit(np.array(cs), np.array(cy), csk)
cp = cal.predict_proba(np.array(cs), csk)
ty, ts, te, tr, tsk, trows, lat = score_split(test_passages, test_ann_lookup)
tp = cal.predict_proba(np.array(ts), tsk)
preds = [int(s >= thr) for s in ts]
cls_m = compute_classification_metrics(ty, preds, explicitness=te)
cal_m = compute_calibration_metrics(ty, tp, raw_scores=ts)
ops = select_operating_points_on_dev(cp, np.array(cy), tp, np.array(ty), eval_explicitness=te)
ranked = {sk.skill_id: r[0] for sk, r in zip(skills, trows, strict=True)}
ideal = {sk.skill_id: r[1] for sk, r in zip(skills, trows, strict=True)}
ret_m = compute_retrieval_metrics(ranked, {sid: sum(g > 0 for g in gs) for sid, gs in ideal.items()}, ideal_relevances_by_query=ideal)
f1_ci = grouped_bootstrap_ci(group_ids=tr, metric_fn=lambda ix: compute_classification_metrics([ty[i] for i in ix], [preds[i] for i in ix])["macro_f1"], n_resamples=1000, seed=42)
pr_ci = grouped_bootstrap_ci(group_ids=tr, metric_fn=lambda ix: compute_calibration_metrics([ty[i] for i in ix], [tp[i] for i in ix], raw_scores=[ts[i] for i in ix])["pr_auc"], n_resamples=1000, seed=42)

row = {
    "model_name": "finetuned_v2_hardneg_110m", "category": "finetuned_compact", "param_count_m": 110.7,
    "hf_model_id": base_model, "is_new_sota_run": True,
    "macro_f1": round(cls_m["macro_f1"], 4), "macro_f1_ci_low": round(f1_ci["ci_low"], 4), "macro_f1_ci_high": round(f1_ci["ci_high"], 4),
    "f1_pos_raw": round(cls_m["f1_pos"], 4), "f1_pos_cal_f1": round(ops["balanced_f1"]["f1_pos"], 4),
    "pr_auc": round(cal_m["pr_auc"], 4), "pr_auc_ci_low": round(pr_ci["ci_low"], 4), "pr_auc_ci_high": round(pr_ci["ci_high"], 4),
    "brier_score": round(cal_m["brier_score"], 4), "ece": round(cal_m["ece"], 4),
    "implicit_recall_raw": cls_m["implicit_recall"], "implicit_recall_cal_f1": ops["balanced_f1"]["implicit_recall"],
    "implicit_recall_cal_f2": ops["high_recall_f2"]["implicit_recall"], "explicit_recall_raw": cls_m["explicit_recall"],
    "mrr": round(ret_m["mrr"], 4), "ndcg@5": round(ret_m["ndcg@5"], 4), "ndcg@10": round(ret_m["ndcg@10"], 4), "p@5": round(ret_m["p@5"], 4),
    "latency_ms": round(lat, 1),
}
print("[fast-export] Winner metrics:", row, flush=True)

manifest_payload = {
    "model_name": "finetuned_v2_hardneg_110m", "base_model": base_model, "param_count_m": 110.7,
    "query_prefix": "", "passage_prefix": "", "max_seq_length": 256,
    "cache_model_id": "best_small_sota", "blind_panel_metrics": row,
    "training_summary": tsum.model_dump(),
    "selected_at": datetime.now(timezone.utc).isoformat(),
    "selection_criterion": "highest blind 25-CV panel PR-AUC (tie-break Macro-F1) among <=300M models",
}
(winner_dir / "sota_selection_manifest.json").write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
(out_dir / "best_small_sota_manifest.json").write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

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
PersistentVectorCache(cache_export_dir).set_many(
    "best_small_sota", "q:",
    {q: np.asarray(v, dtype=np.float32) for q, v in zip(unique_queries, q_vecs, strict=True)},
)

graph_preds = [h.model_dump() for sk in skills for h in win_ret.retrieve(sk.query_text("full_indicators"), top_k=30, skill_id=sk.skill_id)]
(out_dir / "best_small_sota_graph_predictions.json").write_text(
    json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "model_name": "best_small_sota", "selected_variant": "finetuned_v2_hardneg_110m", "base_model": base_model, "predictions": graph_preds}, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print(f"[fast-export] Cached {len(unique_queries)} queries & {len(graph_preds)} graph preds. DONE!", flush=True)
"""


def main() -> None:
    import time

    repo_dir = "/content/semantic-skill-explorer"
    if not os.path.exists(repo_dir):
        run(["git", "clone", "--depth", "1", "https://github.com/ashenclock/semantic-skill-explorer.git", repo_dir])
    run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0", "sentence-transformers>=4.1.0", "gensim", "rank-bm25", "pymupdf", "umap-learn", "pydantic", "pyyaml", "httpx", "accelerate", "protobuf", "sentencepiece"])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=repo_dir)

    worker_path = Path("/content/fast_export_worker.py")
    worker_path.write_text(SCRIPT, encoding="utf-8")
    log_path = Path("/content/fast_export_worker.log")
    print("[fast-export] Launching worker with 20s heartbeat & 420s cap...", flush=True)
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(worker_path)],
            cwd=repo_dir,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        t0 = time.monotonic()
        pos = 0
        while proc.poll() is None:
            time.sleep(15)
            elapsed = time.monotonic() - t0
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            if len(txt) > pos:
                print(txt[pos:], end="", flush=True)
                pos = len(txt)
            print(f"[heartbeat] elapsed={elapsed:.0f}s pid={proc.pid} alive", flush=True)
            if elapsed > 420:
                proc.kill()
                raise TimeoutError("fast_export_worker exceeded 420s safety cap")
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        if len(txt) > pos:
            print(txt[pos:], end="", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Worker failed with exit {proc.returncode}")

    run(["tar", "-czf", "/content/colab_sota_export.tar.gz", "-C", repo_dir, "results/colab_sota"], cwd=repo_dir)
    run(["tar", "-czf", "/content/best_small_sota_ckpt.tar.gz", "-C", repo_dir, "models/checkpoints/best_small_sota"], cwd=repo_dir)
    for p in ("/content/colab_sota_export.tar.gz", "/content/best_small_sota_ckpt.tar.gz"):
        print(f"PACKAGED {p}: {Path(p).stat().st_size / (1024*1024):.1f} MB", flush=True)


if __name__ == "__main__":
    main()

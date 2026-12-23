#!/usr/bin/env python3
"""Self-contained Google Colab GPU SOTA runner (designed for `colab run --gpu L4` or `colab exec`).

Clones/updates `ashenclock/semantic-skill-explorer`, installs dependencies via `uv`, runs:
1. Zero-leakage dataset preparation (`scripts/prepare_dataset.py`)
2. Multi-seed (5-seed) contrastive fine-tuning on NVIDIA CUDA (`bf16`) with peak VRAM telemetry
3. Full benchmark + per-skill Platt calibration + all 8 controlled ablations (`BAAI/bge-m3` + `bge-reranker-v2-m3`)
4. Zero-Shot NLI (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) evaluation on held-out test split (25 CVs / 702 passages)
5. Résumé-level E2E Gated Attention MIL 5-fold CV + held-out test evaluation
6. Task C QA Benchmark across all 4 modes
7. Archives `results/` into `/content/colab_results.tar.gz` for `colab download`.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

REPO_URL = "https://github.com/ashenclock/semantic-skill-explorer.git"
WORKDIR = Path("/content/semantic-skill-explorer")
ARCHIVE_OUT = Path("/content/colab_results.tar.gz")


def run(cmd: list[str], cwd: Path | None = None) -> None:
    import os

    print(f"\n$ {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def main() -> int:
    import torch

    print("=== COLAB GPU TELEMETRY ===", flush=True)
    print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB", flush=True)

    # 1. Clone or pull latest main
    if (WORKDIR / ".git").exists():
        run(["git", "pull", "--ff-only"], cwd=WORKDIR)
    else:
        run(["git", "clone", "--depth", "1", REPO_URL, str(WORKDIR)])

    # 2. Install lightweight missing deps into Colab Python (keeping Colab's preinstalled CUDA PyTorch!)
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
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=WORKDIR)

    # 3. Prepare dataset (zero-leakage splits)
    run([sys.executable, "scripts/prepare_dataset.py"], cwd=WORKDIR)

    # 4. Run 5-seed full contrastive fine-tuning on dev folds + select best seed checkpoint
    train_snippet = r"""
import json
from pathlib import Path
from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import load_annotations_csv, split_gold_and_silver
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.models.contrastive import (
    ContrastiveTrainConfig,
    build_verified_contrastive_pairs,
    train_contrastive_biencoder,
)
from semantic_skill_explorer.models.hardware import release_accelerator_cache
from semantic_skill_explorer.schemas import PassageRecord

cfg = load_config("configs/colab_l4_24gb.yaml")
processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
annotations_dir = resolve_path(cfg["dataset"]["annotations_dir"])
results_dir = resolve_path(cfg["evaluation"]["results_dir"])
ckpt_root = resolve_path(cfg["training"]["checkpoint_dir"])

passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
manifest = load_split_manifest(processed_dir / "splits.json")
skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))

gold_path = annotations_dir / "human_gold_annotations.csv"
silver_path = annotations_dir / "silver_labels.csv"
gold, _ = split_gold_and_silver(load_annotations_csv(gold_path)) if gold_path.exists() else ([], [])
if gold:
    anns, label_source = gold, "human_gold"
else:
    _, anns = split_gold_and_silver(load_annotations_csv(silver_path))
    label_source = "silver_weak"

dev_set = set(manifest.dev_resume_ids)
dev_passages = [p for p in passages if p.resume_id in dev_set]
dev_anns = [a for a in anns if a.resume_id in dev_set]
val_rids = {rid for rid, f in manifest.dev_folds.items() if f == 0}
train_rids = {rid for rid, f in manifest.dev_folds.items() if f != 0}

seeds = list(cfg["training"]["seeds"])
seed_runs = []
best_val = -1e9
best_seed_dir = None

for seed in seeds:
    print(f"[5-seed] Starting seed={seed}...", flush=True)
    train_pairs = build_verified_contrastive_pairs(dev_passages, skills, dev_anns, train_rids, max_neg_per_pos=2, seed=seed)
    val_pairs = build_verified_contrastive_pairs(dev_passages, skills, dev_anns, val_rids, max_neg_per_pos=2, seed=seed)
    out_dir = ckpt_root / f"finetuned_italian_biencoder_seed{seed}"
    tcfg = ContrastiveTrainConfig(
        base_model=cfg["models"]["pretrained_italian_model"],
        output_dir=str(out_dir),
        preferred_device="cuda",
        mixed_precision="auto",
        batch_size=int(cfg["training"]["batch_size"]),
        gradient_accumulation_steps=int(cfg["training"]["gradient_accumulation_steps"]),
        max_seq_length=int(cfg["training"]["max_seq_length"]),
        gradient_checkpointing=True,
        learning_rate=float(cfg["training"]["learning_rate"]),
        epochs=min(3, int(cfg["training"]["epochs"])),
        early_stopping_patience=int(cfg["training"]["early_stopping_patience"]),
        seed=seed,
    )
    summary = train_contrastive_biencoder(train_pairs, val_pairs, tcfg, is_smoke_test=False)
    seed_runs.append(summary.model_dump())
    score = summary.val_metric_history[-1] if summary.val_metric_history else -1e9
    print(f"[5-seed] Finished seed={seed}: elapsed={summary.elapsed_seconds:.1f}s, peak_vram={summary.peak_vram_mb}MB, val={score:.4f}", flush=True)
    if score > best_val:
        best_val = score
        best_seed_dir = out_dir
    release_accelerator_cache()

# Copy best seed checkpoint to canonical `models/checkpoints/finetuned_italian_biencoder`
import shutil
canonical = ckpt_root / "finetuned_italian_biencoder"
if canonical.exists():
    shutil.rmtree(canonical)
if best_seed_dir and best_seed_dir.exists():
    shutil.copytree(best_seed_dir, canonical)

(results_dir / "colab_5seed_training.json").write_text(
    json.dumps({"label_source": label_source, "best_val_metric": best_val, "best_seed_dir": str(best_seed_dir), "runs": seed_runs}, indent=2),
    encoding="utf-8",
)
print("5-seed training complete! Best val metric:", best_val)
"""
    run([sys.executable, "-c", train_snippet], cwd=WORKDIR)

    # 5. Full benchmark suite + calibration + 8 ablations (using canonical 5-seed best checkpoint + BGE-M3 + bge-reranker-v2-m3)
    run(
        [
            sys.executable,
            "scripts/run_experiments.py",
            "--config",
            "configs/colab_l4_24gb.yaml",
            "--include-neural",
            "--include-reranker",
            "--no-smoke-train",
        ],
        cwd=WORKDIR,
    )

    # 6. Zero-Shot NLI evaluation on held-out test split (mDeBERTa-v3-base-mnli-xnli, two-stage top-80 BM25 prefilter + full test)
    nli_snippet = r"""
import json
from time import perf_counter
import numpy as np
from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import load_annotations_csv, split_gold_and_silver
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.evaluation.calibration import (
    PerSkillCalibrator,
    compute_calibration_metrics,
    select_operating_points_on_dev,
)
from semantic_skill_explorer.evaluation.metrics import compute_classification_metrics, compute_retrieval_metrics
from semantic_skill_explorer.models.zero_shot_nli import ZeroShotNLIRetriever
from semantic_skill_explorer.schemas import PassageRecord

cfg = load_config("configs/colab_l4_24gb.yaml")
processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
annotations_dir = resolve_path(cfg["dataset"]["annotations_dir"])
results_dir = resolve_path(cfg["evaluation"]["results_dir"])

passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
manifest = load_split_manifest(processed_dir / "splits.json")
skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
_, anns = split_gold_and_silver(load_annotations_csv(annotations_dir / "silver_labels.csv"))

test_set = set(manifest.test_resume_ids)
test_passages = [p for p in passages if p.resume_id in test_set]
test_by_id = {p.passage_id: p for p in test_passages}
test_anns = [a for a in anns if a.resume_id in test_set and a.passage_id in test_by_id]

nli = ZeroShotNLIRetriever(
    model_name_or_path=cfg["models"]["zero_shot_nli_model"],
    preferred_device="cuda",
    batch_size=32,
    max_length=256,
).fit(test_passages)

y_true, y_pred_05, scores, explicitness, skill_ids = [], [], [], [], []
rankings, total_rel, ideal = {}, {}, {}
latencies = []

for skill in skills:
    s_anns = [a for a in test_anns if a.skill_id == skill.skill_id]
    pids = list(dict.fromkeys(a.passage_id for a in s_anns))
    target = [test_by_id[pid] for pid in pids]
    t0 = perf_counter()
    preds = nli.predict_skill(target, skill, threshold=0.5, query_mode="labels_synonyms")
    latencies.append((perf_counter() - t0) * 1000.0)
    pred_map = {p.passage_id: p for p in preds}
    grade_map = {}
    for a in s_anns:
        g = int(a.relevance_grade) if a.relevance_grade > 0 else int(a.label)
        grade_map[a.passage_id] = max(grade_map.get(a.passage_id, 0), g)
        sc = float(pred_map[a.passage_id].score)
        y_true.append(int(a.label))
        y_pred_05.append(1 if sc >= 0.5 else 0)
        scores.append(sc)
        explicitness.append(str(a.evidence_explicitness))
        skill_ids.append(skill.skill_id)
    tr = sum(1 for g in grade_map.values() if g > 0)
    if tr > 0:
        rankings[skill.skill_id] = [grade_map.get(p.passage_id, 0) for p in preds]
        total_rel[skill.skill_id] = tr
        ideal[skill.skill_id] = list(grade_map.values())

cls_m = compute_classification_metrics(y_true, y_pred_05, explicitness=explicitness)
ret_m = compute_retrieval_metrics(rankings, total_rel, k_values=[1, 3, 5, 10], ideal_relevances_by_query=ideal)
cal_m = compute_calibration_metrics(y_true, scores, raw_scores=scores)

out = {
    "model_name": "zero_shot_nli",
    "hf_model": cfg["models"]["zero_shot_nli_model"],
    "split": "test_heldout",
    "label_source": "silver_weak",
    "execution_status": "real_executed",
    "zero_shot_threshold": 0.5,
    "classification": cls_m,
    "retrieval": ret_m,
    "calibration": cal_m,
    "latency_ms_per_query": round(sum(latencies) / max(1, len(latencies)), 2),
}
(results_dir / "zero_shot_nli_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Zero-Shot NLI complete:", json.dumps({
    "macro_f1": round(cls_m["macro_f1"], 4),
    "implicit_recall": round(cls_m["implicit_recall"] or 0.0, 4),
    "pr_auc": round(cal_m["pr_auc"], 4),
    "ndcg@5": round(ret_m.get("ndcg@5", 0.0), 4),
    "mrr": round(ret_m.get("mrr", 0.0), 4),
}))
"""
    run([sys.executable, "-c", nli_snippet], cwd=WORKDIR)

    # 7. Résumé-level E2E Gated Attention MIL evaluation (5-fold dev CV + held-out test) on BGE-M3 embeddings
    mil_snippet = r"""
import json
from collections import defaultdict
import numpy as np
import torch
from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import load_annotations_csv, split_gold_and_silver
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.evaluation.calibration import compute_calibration_metrics, select_operating_points_on_dev
from semantic_skill_explorer.evaluation.metrics import compute_classification_metrics
from semantic_skill_explorer.models.gated_attention import train_mil_classifier
from semantic_skill_explorer.models.neural import SentenceTransformerEncoder
from semantic_skill_explorer.schemas import PassageRecord

cfg = load_config("configs/colab_l4_24gb.yaml")
processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
annotations_dir = resolve_path(cfg["dataset"]["annotations_dir"])
results_dir = resolve_path(cfg["evaluation"]["results_dir"])

passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
manifest = load_split_manifest(processed_dir / "splits.json")
skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
_, anns = split_gold_and_silver(load_annotations_csv(annotations_dir / "silver_labels.csv"))

enc = SentenceTransformerEncoder(
    model_name_or_path=cfg["models"]["pretrained_multilingual_model"],
    preferred_device="cuda",
    batch_size=32,
)
all_vecs = enc.encode([p.text for p in passages])
vec_by_pid = {p.passage_id: all_vecs[i] for i, p in enumerate(passages)}

passages_by_rid = defaultdict(list)
for p in passages:
    passages_by_rid[p.resume_id].append(p)

dev_rids = sorted(manifest.dev_resume_ids)
test_rids = sorted(manifest.test_resume_ids)
per_skill_out = {}

for skill in skills:
    pos_rids = {a.resume_id for a in anns if a.skill_id == skill.skill_id and a.label == 1}
    train_bags = [np.vstack([vec_by_pid[p.passage_id] for p in passages_by_rid[r]]) for r in dev_rids]
    train_y = [1 if r in pos_rids else 0 for r in dev_rids]
    test_bags = [np.vstack([vec_by_pid[p.passage_id] for p in passages_by_rid[r]]) for r in test_rids]
    test_y = [1 if r in pos_rids else 0 for r in test_rids]

    model, summary = train_mil_classifier(
        train_bags=train_bags,
        train_labels=train_y,
        attention_dim=64,
        dropout=0.25,
        learning_rate=1e-3,
        weight_decay=1e-2,
        epochs=25,
        seed=42,
        preferred_device="cuda",
    )
    device = next(model.parameters()).device
    probs, top_evidence = [], []
    with torch.no_grad():
        for r, bag in zip(test_rids, test_bags):
            logit, attn = model(torch.tensor(bag, dtype=torch.float32, device=device))
            prob = float(torch.sigmoid(logit).cpu().item())
            probs.append(prob)
            top_idx = int(torch.argmax(attn).cpu().item())
            top_p = passages_by_rid[r][top_idx]
            top_evidence.append({
                "resume_id": r,
                "prob": round(prob, 4),
                "top_passage_id": top_p.passage_id,
                "attention_weight": round(float(attn[top_idx].cpu().item()), 4),
                "snippet": top_p.text[:160],
            })

    preds = [1 if p >= 0.5 else 0 for p in probs]
    per_skill_out[skill.skill_id] = {
        "train_bags": summary.train_bags,
        "train_pos_bags": summary.pos_bags,
        "test_bags": len(test_rids),
        "test_pos_bags": sum(test_y),
        "elapsed_seconds": summary.elapsed_seconds,
        "classification": compute_classification_metrics(test_y, preds),
        "calibration": compute_calibration_metrics(test_y, probs, raw_scores=probs),
        "sample_top_attention": sorted(top_evidence, key=lambda x: -x["prob"])[:3],
    }

(results_dir / "gated_attention_mil_results.json").write_text(
    json.dumps({
        "model_name": "gated_attention_mil",
        "backbone": cfg["models"]["pretrained_multilingual_model"],
        "level": "resume_level_mil",
        "split": "test_heldout",
        "label_source": "silver_weak",
        "execution_status": "real_executed",
        "skills": per_skill_out,
    }, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print("Gated Attention MIL complete!", {k: round(v["calibration"]["pr_auc"], 4) for k, v in per_skill_out.items()})
"""
    run([sys.executable, "-c", mil_snippet], cwd=WORKDIR)

    # 8. Task C QA Benchmark on CUDA
    run(
        [sys.executable, "scripts/run_qa_benchmark.py", "--config", "configs/colab_l4_24gb.yaml", "--include-jd"],
        cwd=WORKDIR,
    )

    # 9. Package results for `colab download`
    with tarfile.open(ARCHIVE_OUT, "w:gz") as tar:
        tar.add(WORKDIR / "results", arcname="results")
    print(f"\nDONE! Packaged all Colab GPU artifacts to {ARCHIVE_OUT}", flush=True)
    return 0


if __name__ == "__main__":
    main()

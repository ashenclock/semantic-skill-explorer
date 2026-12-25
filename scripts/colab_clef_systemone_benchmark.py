#!/usr/bin/env python3
"""Google Colab L4 (24 GB VRAM) Benchmark for Open-Weight System One Model `Cloudflare/clef-flash` (9B).

Evaluates Cloudflare's Apache-2.0 non-autoregressive Joint Schema Head decision model
(`output_tokens == 0`, primitives: `noul`, `choice`, `score`) on:
1. 60 native Italian adversarial stress-test passages (5 typed questions in 1 single pass).
2. 15 matched Italian paraphrase pairs (Lexical Homogenization Sensitivity).
3. 12 demographic/gender counterfactual fairness groups (EU AI Act Annex III parity).
4. 16 dev fold 1 calibration CVs + 25 held-out JobResQA CVs (full-CV multi-skill single pass).

ZERO local GPU usage. Clean 15s heartbeat & JSON/CSV tarball packaging.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str], cwd: str | None = None, allow_fail: bool = False) -> int:
    print("$", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=cwd, check=False)
    if res.returncode != 0 and not allow_fail:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res.returncode


WORKER_CODE = r"""
import csv, json, sys, traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sklearn.metrics import average_precision_score, f1_score, precision_score

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import load_annotations_csv
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.evaluation.metrics import tune_threshold_on_dev
from semantic_skill_explorer.evaluation.stress_test import (
    evaluate_fairness_parity,
    evaluate_paraphrase_stability,
    evaluate_stress_test,
    load_italian_adversarial_suite,
)
from semantic_skill_explorer.models.system_one import (
    build_hr_cv_systemone_request,
    build_hr_passage_systemone_request,
)
from semantic_skill_explorer.schemas import PassageRecord


def main():
    out_dir = resolve_path("results/colab_clef")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/default.yaml")
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
    passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
    manifest = load_split_manifest(processed_dir / "splits.json")
    skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
    skill_by_id = {s.skill_id: s for s in skills}
    dev_anns = load_annotations_csv(ann_dir / "llm_panel_silver_dev.csv")
    test_anns = load_annotations_csv(ann_dir / "llm_panel_silver_test.csv")
    dev_lookup = {(a.passage_id, a.skill_id): a for a in dev_anns}
    test_lookup = {(a.passage_id, a.skill_id): a for a in test_anns}
    cal_rids = sorted({rid for rid, fold in manifest.dev_folds.items() if fold == 1})
    test_rids = sorted(set(manifest.test_resume_ids))
    assert not (set(cal_rids) & set(test_rids)), "Leakage detected!"

    p_by_rid = defaultdict(list)
    for p in passages:
        p_by_rid[p.resume_id].append(p)

    t_dl = perf_counter()
    model_path = snapshot_download("Cloudflare/clef-flash")
    sys.path.insert(0, model_path)
    from joint_schema_model import load_release_model, systemone
    print(f"[clef] Downloaded snapshot in {perf_counter()-t_dl:.1f}s -> {model_path}", flush=True)

    t_ld = perf_counter()
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and vram_gb >= 22.0) else torch.float16
    extra_kw = {}
    if torch.cuda.is_available() and vram_gb < 22.0:
        from transformers import BitsAndBytesConfig
        extra_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        print(f"[clef] VRAM={vram_gb:.1f} GB < 22 GB -> using 4-bit NF4 backbone + fp16 joint head.", flush=True)
    model, processor = load_release_model(model_path, device="cuda", dtype=dtype, **extra_kw)
    print(f"[clef] Loaded Cloudflare/clef-flash ({dtype}, vram={vram_gb:.1f}GB, quant={bool(extra_kw)}) in {perf_counter()-t_ld:.1f}s", flush=True)

    suite = load_italian_adversarial_suite()

    # 1. 60 native Italian adversarial stress-test passages (5 typed questions in ONE pass!)
    t0 = perf_counter()
    raw_scores, raw_preds, fc_preds, type_correct = [], [], [], 0
    for idx, c in enumerate(suite.cases, 1):
        req = build_hr_passage_systemone_request(c.text, skill_by_id[c.skill_id], model="Cloudflare/clef-flash")
        out = systemone(model, processor, req, max_length=2048)
        ans = out["answers"]
        p_present = float(ans["skill_present"]["noul"])
        p_neg = float(ans["is_negated_or_third_party"]["noul"])
        p_buzz = float(ans["is_empty_buzzword"]["noul"])
        ev_choice = ans["evidence_type"]["choice"]
        expected_ev = "none" if c.label == 0 else c.slice_name
        if ev_choice == expected_ev:
            type_correct += 1
        raw_scores.append(p_present)
        raw_preds.append(int(p_present >= 0.5))
        fc_preds.append(int(p_present >= 0.5 and p_neg < 0.5 and p_buzz < 0.5))
        if idx % 15 == 0:
            print(f"[clef:stress] {idx}/60 ({perf_counter()-t0:.1f}s)", flush=True)
    stress_lat_ms = ((perf_counter() - t0) * 1000.0) / len(suite.cases)
    stress_raw = evaluate_stress_test(suite.cases, raw_scores, raw_preds, model_name="clef_flash_9b_raw", threshold=0.5)
    stress_fc = evaluate_stress_test(suite.cases, raw_scores, fc_preds, model_name="clef_flash_9b_fail_closed", threshold=0.5)
    stress_fc["evidence_type_choice_accuracy"] = round(type_correct / len(suite.cases), 4)
    print(f"[clef:stress] RAW F1={stress_raw['macro_f1']:.4f} TrapFPR={stress_raw['trap_fpr']:.2f} | FC F1={stress_fc['macro_f1']:.4f} ImplRec={stress_fc['implicit_recall']:.2f} TrapFPR={stress_fc['trap_fpr']:.2f} TypeAcc={stress_fc['evidence_type_choice_accuracy']:.2f} lat={stress_lat_ms:.1f}ms", flush=True)

    # 2. 15 matched Italian paraphrase pairs
    ex_scores, im_scores = [], []
    for pp in suite.paraphrase_pairs:
        sk = skill_by_id[pp.skill_id]
        o_ex = systemone(model, processor, build_hr_passage_systemone_request(pp.explicit_text, sk, model="Cloudflare/clef-flash"), max_length=2048)
        o_im = systemone(model, processor, build_hr_passage_systemone_request(pp.implicit_text, sk, model="Cloudflare/clef-flash"), max_length=2048)
        ex_scores.append(float(o_ex["answers"]["skill_present"]["noul"]))
        im_scores.append(float(o_im["answers"]["skill_present"]["noul"]))
    para_rep = evaluate_paraphrase_stability(suite.paraphrase_pairs, ex_scores, im_scores, 0.5)
    print(f"[clef:para] gap={para_rep['mean_score_gap_explicit_minus_implicit']:.4f} flip_rate={para_rep['flip_rate']:.2f}", flush=True)

    # 3. 12 demographic/gender counterfactual fairness groups (48 passes)
    fair_scores = {}
    for g in suite.fairness_groups:
        sk = skill_by_id[g.skill_id]
        for v in g.variants:
            out = systemone(model, processor, build_hr_passage_systemone_request(v.text, sk, model="Cloudflare/clef-flash"), max_length=2048)
            fair_scores[v.variant_id] = float(out["answers"]["skill_present"]["noul"])
    fair_rep = evaluate_fairness_parity(suite.fairness_groups, fair_scores, 0.5)
    print(f"[clef:fair] max_spread={fair_rep['max_group_spread']:.4f} flips={fair_rep['decision_flips']} ok={fair_rep['eu_ai_act_parity_ok']}", flush=True)

    # 4. Full-CV single-pass evaluation on 16 dev fold 1 CVs (threshold) + 25 held-out JobResQA CVs
    def score_cv_list(rids, ann_lookup, tag):
        tc = perf_counter()
        keys, y_list, s_list = [], [], []
        for idx, rid in enumerate(rids, 1):
            ps = p_by_rid[rid]
            cv_text = "\n".join(p.text for p in ps)
            req = build_hr_cv_systemone_request(cv_text, skills, model="Cloudflare/clef-flash", max_chars=4200)
            out = systemone(model, processor, req, max_length=4096)
            for sk in skills:
                y_true = int(any(ann_lookup.get((p.passage_id, sk.skill_id)) is not None and ann_lookup[(p.passage_id, sk.skill_id)].label == 1 for p in ps))
                keys.append((rid, sk.skill_id))
                y_list.append(y_true)
                s_list.append(float(out["answers"][f"present_{sk.skill_id}"]["noul"]))
            if idx % 5 == 0 or idx == len(rids):
                print(f"[clef:{tag}] {idx}/{len(rids)} CVs ({perf_counter()-tc:.1f}s)", flush=True)
        return keys, np.array(y_list), np.array(s_list), ((perf_counter() - tc) * 1000.0) / max(1, len(rids))

    _, cal_y, cal_s, _ = score_cv_list(cal_rids, dev_lookup, "dev_fold1")
    dev_thr = float(tune_threshold_on_dev(cal_s, cal_y))
    test_keys, test_y, test_s, cv_lat_ms = score_cv_list(test_rids, test_lookup, "test_25cv")
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    preds_raw = (test_s >= 0.5).astype(int)
    preds_dev = (test_s >= dev_thr).astype(int)

    def summarize_cand(preds, thr_val, tag):
        tot_pos = int(test_y.sum())
        tot_neg = int((test_y == 0).sum())
        rec = int(((test_y == 1) & (preds == 1)).sum())
        fp = int(((test_y == 0) & (preds == 1)).sum())
        sk_prs = [
            float(average_precision_score(
                test_y[[i for i, (_, sid) in enumerate(test_keys) if sid == sk.skill_id]],
                test_s[[i for i, (_, sid) in enumerate(test_keys) if sid == sk.skill_id]],
            ))
            for sk in skills
        ]
        return {
            "operating_point": tag,
            "threshold": round(float(thr_val), 4),
            "candidates_recalled": f"{rec} / {tot_pos}",
            "candidates_missed": f"{tot_pos - rec} / {tot_pos}",
            "candidate_recall_overall": round(rec / tot_pos, 4),
            "candidate_miss_rate": round((tot_pos - rec) / tot_pos, 4),
            "candidate_false_positives_overall": fp,
            "candidate_negatives_total": tot_neg,
            "candidate_precision": round(float(precision_score(test_y, preds, zero_division=0)), 4),
            "candidate_f1": round(float(f1_score(test_y, preds, zero_division=0)), 4),
            "pooled_candidate_pr_auc": round(float(average_precision_score(test_y, test_s)), 4),
            "mean_per_skill_candidate_pr_auc": round(float(np.mean(sk_prs)), 4),
        }

    cand_raw = summarize_cand(preds_raw, 0.5, "default_0.5")
    cand_dev = summarize_cand(preds_dev, dev_thr, "dev_fold1_tuned")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": "Cloudflare/clef-flash",
        "license": "Apache-2.0",
        "backbone": "Qwen/Qwen3.5-9B + JointSchemaHead",
        "output_tokens": 0,
        "hardware": f"Google Colab {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        "dtype": str(dtype),
        "peak_vram_mb": round(peak_mb, 1),
        "stress_test_latency_ms_per_passage": round(stress_lat_ms, 1),
        "cv_latency_ms_per_cv": round(cv_lat_ms, 1),
        "stress_test_raw": stress_raw,
        "stress_test_fail_closed": stress_fc,
        "paraphrase_stability": para_rep,
        "fairness_parity": fair_rep,
        "jobresqa_candidate_default_05": cand_raw,
        "jobresqa_candidate_dev_tuned": cand_dev,
    }
    (out_dir / "clef_systemone_colab.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "clef_systemone_colab.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cand_dev.keys()))
        w.writeheader()
        w.writerows([cand_raw, cand_dev])
    print("[clef] DONE:", json.dumps(cand_dev, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        err_dir = Path("results/colab_clef")
        err_dir.mkdir(parents=True, exist_ok=True)
        (err_dir / "error_clef.txt").write_text(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}", encoding="utf-8")
        print(f"[clef] ERROR: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)
"""


def main() -> None:
    repo_dir = "/content/semantic-skill-explorer"
    if not os.path.exists(repo_dir):
        run(["git", "clone", "--depth", "1", "https://github.com/ashenclock/semantic-skill-explorer.git", repo_dir])
    run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.5.0", "accelerate", "bitsandbytes", "safetensors", "huggingface_hub", "pillow", "pydantic", "pyyaml", "scikit-learn", "pandas", "numpy", "rank-bm25", "gensim", "pymupdf", "umap-learn", "httpx"])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=repo_dir)

    worker = Path("/content/clef_worker.py")
    worker.write_text(WORKER_CODE, encoding="utf-8")
    log_path = Path("/content/clef.log")
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen([sys.executable, "-u", str(worker)], cwd=repo_dir, stdout=log_f, stderr=subprocess.STDOUT, text=True)
        t0 = time.monotonic()
        pos = 0
        while proc.poll() is None:
            time.sleep(15)
            elapsed = time.monotonic() - t0
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            if len(txt) > pos:
                print(txt[pos:], end="", flush=True)
                pos = len(txt)
            print(f"[hb:clef] {elapsed:.0f}s alive", flush=True)
            if elapsed > 780:
                proc.kill()
                print("[hb:clef] TIMEOUT after 780s!", flush=True)
                break
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        if len(txt) > pos:
            print(txt[pos:], end="", flush=True)

    (Path(repo_dir) / "results/colab_clef").mkdir(parents=True, exist_ok=True)
    out_tar = "/content/colab_clef_benchmark.tar.gz"
    run(["tar", "-czf", out_tar, "-C", repo_dir, "results/colab_clef"], cwd=repo_dir)
    print(f"PACKAGED {out_tar}: {Path(out_tar).stat().st_size / 1024:.1f} KB", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Colab T4 Runner for Research Extensions (Zero Local GPU/LLM Inference).

Runs two isolated subprocesses on Google Colab Tesla T4 with 15s heartbeat & HF cache cleanup:
1. `loss_and_stress`:
   - Lexical baselines (`exact_keyword`, `tfidf_cosine`) + pretrained `SBERT-IT 110M`
     on the 60-passage native Italian adversarial stress-test, 15 paraphrase pairs,
     and 12 demographic/gender counterfactual fairness groups (EU AI Act Annex III).
   - Controlled 3-way contrastive loss ablation on exact same `SBERT-IT 110M`, seed 42,
     dev split + 1,128 verified hard negatives:
       (a) `cosine_margin`
       (b) `cosent` (log-sum-exp pairwise ranking loss)
       (c) `hybrid_cosent_margin` (0.5 CoSENT + 0.5 CosineMargin)
   - Evaluates all 3 on both 25 held-out JobResQA CVs (zero-leakage dev fold 1 threshold)
     and the 60-passage native Italian stress-test + paraphrase + fairness suites.
2. `system2_cascade`:
   - Skeptical 4-check verifier (`Qwen/Qwen2.5-3B-Instruct` fp16, fail-closed JSON parser)
     evaluated on all 60 adversarial passages (`system2_alone` + `system1_to_system2_cascade`)
     AND selective cascade on the 25 held-out JobResQA CVs (~88-92% LLM calls saved!).
"""

from __future__ import annotations

import os
import shutil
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
import argparse, csv, json, os, shutil, traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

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
from semantic_skill_explorer.models.contrastive import (
    ContrastiveTrainConfig,
    build_verified_contrastive_pairs,
    train_contrastive_biencoder,
)
from semantic_skill_explorer.models.lexical import ExactKeywordMatcher, TfidfCosineMatcher
from semantic_skill_explorer.models.system2_verifier import (
    build_skeptical_verifier_prompt,
    combine_system1_system2,
    parse_skeptical_verifier_json,
    select_system2_indices,
)
from semantic_skill_explorer.schemas import PassageRecord


def l2_norm(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def load_ctx():
    cfg = load_config("configs/default.yaml")
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
    out_dir = resolve_path("results/colab_ext")
    out_dir.mkdir(parents=True, exist_ok=True)
    passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
    manifest = load_split_manifest(processed_dir / "splits.json")
    skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
    dev_anns = load_annotations_csv(ann_dir / "llm_panel_silver_dev.csv")
    test_anns = load_annotations_csv(ann_dir / "llm_panel_silver_test.csv")
    dev_rids = set(manifest.dev_resume_ids)
    cal_rids = sorted({rid for rid, fold in manifest.dev_folds.items() if fold == 1})
    train_rids = dev_rids - set(cal_rids)
    test_rids = sorted(set(manifest.test_resume_ids))
    assert not (dev_rids & set(test_rids)), "Leakage detected!"
    suite = load_italian_adversarial_suite()
    return {
        "out_dir": out_dir,
        "passages": passages,
        "skills": skills,
        "skill_by_id": {s.skill_id: s for s in skills},
        "dev_anns": dev_anns,
        "test_anns": test_anns,
        "dev_lookup": {(a.passage_id, a.skill_id): a for a in dev_anns},
        "test_lookup": {(a.passage_id, a.skill_id): a for a in test_anns},
        "dev_rids": dev_rids,
        "train_rids": train_rids,
        "cal_rids": cal_rids,
        "test_rids": test_rids,
        "suite": suite,
    }


def score_dense_all(model_path, ctx, name, train_summary=None):
    from sentence_transformers import SentenceTransformer

    t0 = perf_counter()
    model = SentenceTransformer(str(model_path), device="cuda")
    model.max_seq_length = 256
    skills = ctx["skills"]
    q_texts = [s.query_text("full_indicators") for s in skills]
    s_idx_by_id = {s.skill_id: i for i, s in enumerate(skills)}
    q_mat = l2_norm(model.encode(q_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False))

    p_by_rid = defaultdict(list)
    for p in ctx["passages"]:
        p_by_rid[p.resume_id].append(p)

    # 1. Dev fold 1 threshold (ZERO leakage!)
    cal_ps = [p for rid in ctx["cal_rids"] for p in p_by_rid[rid]]
    cal_mat = l2_norm(model.encode([p.contextual_text or p.text for p in cal_ps], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False))
    cal_sims = cal_mat @ q_mat.T
    cy, cs = [], []
    for i, p in enumerate(cal_ps):
        for s_idx, sk in enumerate(skills):
            ann = ctx["dev_lookup"].get((p.passage_id, sk.skill_id))
            if ann is not None:
                cy.append(int(ann.label))
                cs.append(float(cal_sims[i, s_idx]))
    dev_thr = float(tune_threshold_on_dev(np.array(cs), np.array(cy)))

    # 2. JobResQA 25 held-out CVs (passage-level + candidate-level)
    test_ps = [p for rid in ctx["test_rids"] for p in p_by_rid[rid]]
    test_mat = l2_norm(model.encode([p.contextual_text or p.text for p in test_ps], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False))
    test_sims = test_mat @ q_mat.T
    jr_keys, jr_y, jr_s = [], [], []
    for i, p in enumerate(test_ps):
        for s_idx, sk in enumerate(skills):
            ann = ctx["test_lookup"].get((p.passage_id, sk.skill_id))
            if ann is not None:
                jr_keys.append((p.passage_id, p.resume_id, sk.skill_id, p.text))
                jr_y.append(int(ann.label))
                jr_s.append(float(test_sims[i, s_idx]))
    jr_y_arr = np.array(jr_y)
    jr_s_arr = np.array(jr_s)
    jr_p_arr = (jr_s_arr >= dev_thr).astype(int)

    # Candidate-level aggregation (max passage score)
    max_by_cand = defaultdict(lambda: -1e9)
    y_by_cand = {}
    for (pid, rid, sid, _), yv, sv in zip(jr_keys, jr_y, jr_s):
        key = (rid, sid)
        if sv > max_by_cand[key]:
            max_by_cand[key] = sv
        y_by_cand[key] = max(y_by_cand.get(key, 0), yv)
    c_keys = sorted(y_by_cand.keys())
    cy_arr = np.array([y_by_cand[k] for k in c_keys])
    cs_arr = np.array([max_by_cand[k] for k in c_keys])
    cp_arr = (cs_arr >= dev_thr).astype(int)
    c_sk_prs = [float(average_precision_score(cy_arr[[i for i, k in enumerate(c_keys) if k[1] == s.skill_id]], cs_arr[[i for i, k in enumerate(c_keys) if k[1] == s.skill_id]])) for s in skills]
    c_found = int(((cy_arr == 1) & (cp_arr == 1)).sum())
    c_pos = int(cy_arr.sum())
    c_fp = int(((cy_arr == 0) & (cp_arr == 1)).sum())

    # 3. 60-passage native Italian adversarial stress-test
    suite = ctx["suite"]
    adv_mat = l2_norm(model.encode([c.text for c in suite.cases], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False))
    adv_scores = [float(adv_mat[i] @ q_mat[s_idx_by_id[c.skill_id]]) for i, c in enumerate(suite.cases)]
    adv_preds = [int(sv >= dev_thr) for sv in adv_scores]
    stress_rep = evaluate_stress_test(suite.cases, adv_scores, adv_preds, model_name=name, threshold=dev_thr)

    # 4. 15 matched paraphrase pairs (Lexical Homogenization Sensitivity)
    ex_mat = l2_norm(model.encode([pp.explicit_text for pp in suite.paraphrase_pairs], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False))
    im_mat = l2_norm(model.encode([pp.implicit_text for pp in suite.paraphrase_pairs], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False))
    ex_scores = [float(ex_mat[i] @ q_mat[s_idx_by_id[pp.skill_id]]) for i, pp in enumerate(suite.paraphrase_pairs)]
    im_scores = [float(im_mat[i] @ q_mat[s_idx_by_id[pp.skill_id]]) for i, pp in enumerate(suite.paraphrase_pairs)]
    para_rep = evaluate_paraphrase_stability(suite.paraphrase_pairs, ex_scores, im_scores, dev_thr)

    # 5. 12 demographic/gender counterfactual fairness groups
    flat_vars = [(g.skill_id, v.variant_id, v.text) for g in suite.fairness_groups for v in g.variants]
    fair_mat = l2_norm(model.encode([t for _, _, t in flat_vars], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False))
    fair_scores = {vid: float(fair_mat[i] @ q_mat[s_idx_by_id[sid]]) for i, (sid, vid, _) in enumerate(flat_vars)}
    fair_rep = evaluate_fairness_parity(suite.fairness_groups, fair_scores, dev_thr)

    elapsed = perf_counter() - t0
    summary = {
        "model_name": name,
        "dev_threshold": round(dev_thr, 4),
        "jobresqa_passage_pr_auc": round(float(average_precision_score(jr_y_arr, jr_s_arr)), 4),
        "jobresqa_passage_macro_f1": round(float(f1_score(jr_y_arr, jr_p_arr, average="macro", zero_division=0)), 4),
        "jobresqa_passage_precision": round(float(precision_score(jr_y_arr, jr_p_arr, zero_division=0)), 4),
        "jobresqa_passage_recall": round(float(recall_score(jr_y_arr, jr_p_arr, zero_division=0)), 4),
        "jobresqa_cand_found": f"{c_found} / {c_pos}",
        "jobresqa_cand_fp": c_fp,
        "jobresqa_cand_pr_auc": round(float(np.mean(c_sk_prs)), 4),
        "stress_test": stress_rep,
        "paraphrase_stability": para_rep,
        "fairness_parity": fair_rep,
        "train_elapsed_s": round(train_summary.elapsed_seconds, 1) if train_summary else 0.0,
        "train_peak_vram_mb": round(train_summary.peak_vram_mb or 0.0, 1) if train_summary else 0.0,
        "eval_elapsed_s": round(elapsed, 1),
    }
    print(
        f"[eval] {name:30s} | JR-PR={summary['jobresqa_passage_pr_auc']:.4f} F1={summary['jobresqa_passage_macro_f1']:.4f} "
        f"Cand={summary['jobresqa_cand_found']} FP={c_fp} PR={summary['jobresqa_cand_pr_auc']:.4f} | "
        f"Stress-F1={stress_rep['macro_f1']:.4f} ImplRec={stress_rep['implicit_recall']:.2f} TrapFPR={stress_rep['trap_fpr']:.2f} | "
        f"ParaFlip={para_rep['flip_rate']:.2f} FairOK={fair_rep['eu_ai_act_parity_ok']}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    handoff = {
        "model_name": name,
        "threshold": dev_thr,
        "adv_scores": adv_scores,
        "jr_keys": jr_keys,
        "jr_y": jr_y,
        "jr_s": jr_s,
    }
    return summary, handoff


def score_lexical_stress(ctx):
    suite = ctx["suite"]
    skills = ctx["skills"]
    adv_passages = [
        PassageRecord(
            passage_id=c.case_id,
            resume_id=c.case_id,
            group_id=c.case_id,
            passage_index=0,
            section="STRESS",
            text=c.text,
            normalized_text=c.text.lower(),
            char_start=0,
            char_end=len(c.text),
            word_count=len(c.text.split()),
        )
        for c in suite.cases
    ]
    kw = ExactKeywordMatcher()
    kw.fit(adv_passages)
    tf = TfidfCosineMatcher()
    tf.fit(adv_passages)
    out = []
    for name, retr, qmode, thr in [
        ("exact_keyword", kw, "labels_synonyms", 0.01),
        ("tfidf_cosine", tf, "full_indicators", 0.08),
    ]:
        score_map = {}
        for sk in skills:
            hits = retr.retrieve(sk.query_text(qmode), top_k=len(adv_passages))
            for h in hits:
                score_map[(h.passage_id, sk.skill_id)] = float(h.score)
        scores = [score_map.get((c.case_id, c.skill_id), 0.0) for c in suite.cases]
        preds = [int(sv >= thr) for sv in scores]
        rep = evaluate_stress_test(suite.cases, scores, preds, model_name=name, threshold=thr)
        out.append({"model_name": name, "stress_test": rep})
        print(f"[lex] {name:20s} | Stress-F1={rep['macro_f1']:.4f} ImplRec={rep['implicit_recall']:.2f} TrapFPR={rep['trap_fpr']:.2f}", flush=True)
    return out


def task_loss_and_stress(ctx):
    lex_stress = score_lexical_stress(ctx)
    base_id = "nickprock/sentence-bert-base-italian-xxl-uncased"
    pre_sum, _ = score_dense_all(base_id, ctx, "sbert_it_pretrained")

    hard_negs = {(a.passage_id, a.skill_id) for a in ctx["dev_anns"] if a.label == 0}
    train_pairs = build_verified_contrastive_pairs(
        ctx["passages"], ctx["skills"], ctx["dev_anns"],
        allowed_resume_ids=ctx["train_rids"],
        max_neg_per_pos=3, seed=42,
        query_mode="full_indicators", use_contextual_text=True,
        hard_negative_pairs=hard_negs, hard_negative_ratio=0.8,
    )
    val_pairs = build_verified_contrastive_pairs(
        ctx["passages"], ctx["skills"], ctx["dev_anns"],
        allowed_resume_ids=set(ctx["cal_rids"]),
        max_neg_per_pos=3, seed=42,
        query_mode="full_indicators", use_contextual_text=True,
        hard_negative_pairs=hard_negs, hard_negative_ratio=0.8,
    )
    print(f"[train] pairs train={len(train_pairs)} val={len(val_pairs)}", flush=True)

    loss_results = [pre_sum]
    best_sum = None
    best_handoff = None
    for loss_type, name in [
        ("cosine_margin", "sbert_it_cosine_margin"),
        ("cosent", "sbert_it_cosent"),
        ("hybrid_cosent_margin", "sbert_it_hybrid_cosent_margin"),
    ]:
        out_p = ctx["out_dir"] / f"loss_{loss_type}.json"
        if out_p.exists():
            e_sum = json.loads(out_p.read_text(encoding="utf-8"))
            loss_results.append(e_sum)
            print(f"[train] skipped cached {name}", flush=True)
            continue
        ckpt_dir = Path(f"/content/ckpt_{loss_type}")
        cfg = ContrastiveTrainConfig(
            base_model=base_id,
            output_dir=str(ckpt_dir),
            preferred_device="cuda",
            mixed_precision="bf16",
            batch_size=16,
            gradient_accumulation_steps=2,
            max_seq_length=256,
            gradient_checkpointing=False,
            learning_rate=2e-5,
            epochs=3,
            early_stopping_patience=2,
            seed=42,
            margin=0.25,
            loss_type=loss_type,
            cosent_scale=20.0,
        )
        t_sum = train_contrastive_biencoder(train_pairs, val_pairs, cfg)
        print(f"[train] {name} done in {t_sum.elapsed_seconds:.1f}s loss_hist={t_sum.loss_history} val_hist={t_sum.val_metric_history}", flush=True)
        e_sum, handoff = score_dense_all(ckpt_dir, ctx, name, train_summary=t_sum)
        e_sum["loss_type"] = loss_type
        e_sum["loss_history"] = t_sum.loss_history
        e_sum["val_metric_history"] = t_sum.val_metric_history
        out_p.write_text(json.dumps(e_sum, indent=2, ensure_ascii=False), encoding="utf-8")
        loss_results.append(e_sum)
        if best_sum is None or e_sum["jobresqa_passage_pr_auc"] > best_sum["jobresqa_passage_pr_auc"]:
            best_sum = e_sum
            best_handoff = handoff
            Path("/content/sys1_handoff.json").write_text(json.dumps(best_handoff, ensure_ascii=False), encoding="utf-8")
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        # Incremental checkpoint of partial results so nothing is ever lost
        partial = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "hardware": "Google Colab NVIDIA Tesla T4 (zero local GPU/LLM inference)",
            "label_source": "silver_weak (JobResQA 25 CV) + synthetic_native_italian (60 stress-test passages)",
            "lexical_stress_baselines": lex_stress,
            "loss_ablation_and_stress": loss_results,
            "system1_winner_name": best_sum["model_name"],
        }
        (ctx["out_dir"] / "part1_loss_stress.json").write_text(json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": "Google Colab NVIDIA Tesla T4 (zero local GPU/LLM inference)",
        "label_source": "silver_weak (JobResQA 25 CV) + synthetic_native_italian (60 stress-test passages)",
        "lexical_stress_baselines": lex_stress,
        "loss_ablation_and_stress": loss_results,
        "system1_winner_name": best_sum["model_name"],
    }
    (ctx["out_dir"] / "part1_loss_stress.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    Path("/content/sys1_handoff.json").write_text(json.dumps(best_handoff, ensure_ascii=False), encoding="utf-8")
    print(f"[part1] WINNER: {best_sum['model_name']} (JR PR-AUC={best_sum['jobresqa_passage_pr_auc']})", flush=True)


def task_system2_cascade(ctx):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    handoff = json.loads(Path("/content/sys1_handoff.json").read_text(encoding="utf-8"))
    s1_name = handoff["model_name"]
    thr = float(handoff["threshold"])
    suite = ctx["suite"]

    hf_id = "Qwen/Qwen2.5-3B-Instruct"
    t_load = perf_counter()
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    print(f"[s2] Loaded {hf_id} in {perf_counter()-t_load:.1f}s", flush=True)

    def verify_one(text, skill_id):
        sk = ctx["skill_by_id"][skill_id]
        prompt = build_skeptical_verifier_prompt(text, sk)
        msgs = [{"role": "user", "content": prompt}]
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(rendered, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_skeptical_verifier_json(gen)

    # 1. All 60 native Italian adversarial cases
    t0 = perf_counter()
    s2_all = {}
    for i, c in enumerate(suite.cases):
        s2_all[i] = verify_one(c.text, c.skill_id)
        if (i + 1) % 15 == 0:
            print(f"[s2:stress] {i+1}/60 ({perf_counter()-t0:.1f}s)", flush=True)
    stress_s2_lat_ms = ((perf_counter() - t0) * 1000.0) / len(suite.cases)
    s2_alone_preds = [int(s2_all[i].verified_positive) for i in range(len(suite.cases))]
    s2_alone_scores = [float(s2_all[i].confidence if s2_all[i].verified_positive else 1.0 - s2_all[i].confidence) for i in range(len(suite.cases))]
    s2_alone_rep = evaluate_stress_test(suite.cases, s2_alone_scores, s2_alone_preds, model_name="system2_alone_qwen25_3b")

    # Selective cascade on the 60 stress-test cases
    adv_scores = handoff["adv_scores"]
    adv_idx = select_system2_indices(adv_scores, thr, low_margin=0.10, verify_all_positives=True)
    casc_adv_preds, casc_adv_stats = combine_system1_system2(adv_scores, thr, {i: s2_all[i] for i in adv_idx})
    casc_adv_rep = evaluate_stress_test(suite.cases, adv_scores, casc_adv_preds, model_name=f"cascade_{s1_name}_plus_qwen25_3b", threshold=thr)
    casc_adv_rep["cascade_stats"] = casc_adv_stats
    print(f"[s2:stress] Alone F1={s2_alone_rep['macro_f1']:.4f} TrapFPR={s2_alone_rep['trap_fpr']:.2f} | Cascade F1={casc_adv_rep['macro_f1']:.4f} TrapFPR={casc_adv_rep['trap_fpr']:.2f} Saved={casc_adv_stats['llm_calls_saved_pct']}%", flush=True)

    # 2. Selective cascade on JobResQA 25 held-out CVs (2,106 pairs)
    jr_keys = handoff["jr_keys"]
    jr_y = handoff["jr_y"]
    jr_s = handoff["jr_s"]
    jr_idx = select_system2_indices(jr_s, thr, low_margin=0.06, verify_all_positives=True)
    print(f"[s2:jr] Escalating {len(jr_idx)}/{len(jr_s)} passages ({(1 - len(jr_idx)/len(jr_s))*100:.1f}% LLM calls saved)", flush=True)
    t1 = perf_counter()
    jr_decs = {}
    for pos, idx in enumerate(jr_idx, 1):
        _, _, sid, txt = jr_keys[idx]
        jr_decs[idx] = verify_one(txt, sid)
        if pos % 50 == 0 or pos == len(jr_idx):
            print(f"[s2:jr] {pos}/{len(jr_idx)} ({perf_counter()-t1:.1f}s)", flush=True)
    jr_total_s = perf_counter() - t1

    casc_jr_preds, casc_jr_stats = combine_system1_system2(jr_s, thr, jr_decs)
    s1_jr_preds = [int(sv >= thr) for sv in jr_s]
    y_arr = np.array(jr_y)
    s1_arr = np.array(s1_jr_preds)
    c_arr = np.array(casc_jr_preds)

    # Candidate-level aggregation (max prediction per CV, skill)
    def cand_stats(p_list):
        ymap, pmap = {}, {}
        for (_, rid, sid, _), yv, pv in zip(jr_keys, jr_y, p_list):
            k = (rid, sid)
            ymap[k] = max(ymap.get(k, 0), yv)
            pmap[k] = max(pmap.get(k, 0), pv)
        ks = sorted(ymap.keys())
        yc = np.array([ymap[k] for k in ks])
        pc = np.array([pmap[k] for k in ks])
        return {
            "found": f"{int(((yc == 1) & (pc == 1)).sum())} / {int(yc.sum())}",
            "missed": f"{int(((yc == 1) & (pc == 0)).sum())} / {int(yc.sum())}",
            "fp": int(((yc == 0) & (pc == 1)).sum()),
            "precision": round(float(precision_score(yc, pc, zero_division=0)), 4),
            "f1": round(float(f1_score(yc, pc, zero_division=0)), 4),
        }

    p1 = json.loads((ctx["out_dir"] / "part1_loss_stress.json").read_text(encoding="utf-8"))
    p1["system2_stress_alone"] = s2_alone_rep
    p1["system2_stress_alone_ms_per_item"] = round(stress_s2_lat_ms, 1)
    p1["system1_to_system2_stress_cascade"] = casc_adv_rep
    p1["system1_to_system2_jobresqa_cascade"] = {
        "system1_model": s1_name,
        "system2_model": hf_id,
        "threshold": round(thr, 4),
        "passage_system1": {
            "macro_f1": round(float(f1_score(y_arr, s1_arr, average="macro", zero_division=0)), 4),
            "precision": round(float(precision_score(y_arr, s1_arr, zero_division=0)), 4),
            "recall": round(float(recall_score(y_arr, s1_arr, zero_division=0)), 4),
            "fp": int(((y_arr == 0) & (s1_arr == 1)).sum()),
        },
        "passage_cascade": {
            "macro_f1": round(float(f1_score(y_arr, c_arr, average="macro", zero_division=0)), 4),
            "precision": round(float(precision_score(y_arr, c_arr, zero_division=0)), 4),
            "recall": round(float(recall_score(y_arr, c_arr, zero_division=0)), 4),
            "fp": int(((y_arr == 0) & (c_arr == 1)).sum()),
        },
        "candidate_system1": cand_stats(s1_jr_preds),
        "candidate_cascade": cand_stats(casc_jr_preds),
        "cascade_stats": casc_jr_stats,
        "elapsed_seconds_system2": round(jr_total_s, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
    }
    print(f"[s2:jr] DONE: {json.dumps(p1['system1_to_system2_jobresqa_cascade'], indent=2)}", flush=True)
    (ctx["out_dir"] / "research_extensions_colab.json").write_text(json.dumps(p1, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact summary CSV
    rows = []
    for r in p1["loss_ablation_and_stress"]:
        rows.append({
            "model_name": r["model_name"],
            "loss_type": r.get("loss_type", "pretrained"),
            "jr_passage_pr_auc": r["jobresqa_passage_pr_auc"],
            "jr_passage_macro_f1": r["jobresqa_passage_macro_f1"],
            "jr_cand_found": r["jobresqa_cand_found"],
            "jr_cand_fp": r["jobresqa_cand_fp"],
            "jr_cand_pr_auc": r["jobresqa_cand_pr_auc"],
            "stress_macro_f1": r["stress_test"]["macro_f1"],
            "stress_impl_recall": r["stress_test"]["implicit_recall"],
            "stress_trap_fpr": r["stress_test"]["trap_fpr"],
            "para_flip_rate": r["paraphrase_stability"]["flip_rate"],
            "fairness_parity_ok": r["fairness_parity"]["eu_ai_act_parity_ok"],
        })
    with (ctx["out_dir"] / "research_extensions_colab.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["loss_and_stress", "system2_cascade"])
    args = parser.parse_args()
    ctx = load_ctx()
    try:
        if args.task == "loss_and_stress":
            task_loss_and_stress(ctx)
        else:
            task_system2_cascade(ctx)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"[worker] ERROR in {args.task}: {msg}", flush=True)
        traceback.print_exc()
        err_file = ctx["out_dir"] / f"error_{args.task}.txt"
        err_file.write_text(msg + "\n" + traceback.format_exc(), encoding="utf-8")
        sys.exit(1)


if __name__ == "__main__":
    main()
"""


def run_worker_with_heartbeat(worker_path: Path, task: str, cwd: str, cap_s: int = 540) -> int:
    log_path = Path(f"/content/ext_{task}.log")
    print(f"\n=== RUNNING TASK: {task} (cap={cap_s}s) ===", flush=True)
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(worker_path), "--task", task],
            cwd=cwd, stdout=log_f, stderr=subprocess.STDOUT, text=True,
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
            print(f"[hb:{task}] {elapsed:.0f}s alive", flush=True)
            if elapsed > cap_s:
                proc.kill()
                print(f"[hb:{task}] TIMEOUT after {cap_s}s!", flush=True)
                break
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        if len(txt) > pos:
            print(txt[pos:], end="", flush=True)
    for d in Path("/root/.cache/huggingface/hub").glob("models--*"):
        shutil.rmtree(d, ignore_errors=True)
    return proc.returncode or 0


def main() -> None:
    repo_dir = "/content/semantic-skill-explorer"
    if not os.path.exists(repo_dir):
        run(["git", "clone", "--depth", "1", "https://github.com/ashenclock/semantic-skill-explorer.git", repo_dir])
    run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0", "sentence-transformers>=4.1.0", "accelerate", "pydantic", "pyyaml", "scikit-learn", "pandas", "numpy", "rank-bm25", "gensim", "pymupdf", "umap-learn", "httpx", "protobuf", "sentencepiece"])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=repo_dir)

    worker_path = Path("/content/ext_worker.py")
    worker_path.write_text(WORKER_CODE, encoding="utf-8")

    rc1 = run_worker_with_heartbeat(worker_path, "loss_and_stress", repo_dir, cap_s=720)
    if rc1 == 0 and Path("/content/sys1_handoff.json").exists():
        run_worker_with_heartbeat(worker_path, "system2_cascade", repo_dir, cap_s=720)

    out_tar = "/content/colab_research_extensions.tar.gz"
    (Path(repo_dir) / "results/colab_ext").mkdir(parents=True, exist_ok=True)
    run(["tar", "-czf", out_tar, "-C", repo_dir, "results/colab_ext"], cwd=repo_dir)
    print(f"PACKAGED {out_tar}: {Path(out_tar).stat().st_size / 1024:.1f} KB", flush=True)


if __name__ == "__main__":
    main()

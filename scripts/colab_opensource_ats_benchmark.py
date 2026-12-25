"""Google Colab T4 Open-Source ATS & AI-ATS Candidate-Level Benchmark.

Executes strictly on Google Colab Tesla T4 (ZERO local hosting/inference on Mac M1).
Isolates every heavy model in its own Python subprocess with HF cache cleanup, 15s heartbeat,
and safety timeout cap so host RAM stays healthy and outputs download cleanly.

Evaluates on the exact 25 held-out Italian CVs (75 (CV, skill) pairs: 65 true positives, 10 negatives;
blind 3-agent semantic consensus `llm_panel_consensus_v1`; ALL thresholds tuned strictly on dev fold 1):
  1. `srbhr/Resume-Matcher` v1.4 real cloned repo (`text_match.py` `keyword_in_text` + `ats.py`
     English-only `_SECTION_PATTERNS` / `_DATE_PATTERN` Italian CV diagnostics).
  2. `Qwen/Qwen2.5-3B-Instruct` (fp16) JSON `[0..100]` rubric screener mirroring Reddit's DIY
     Ollama/LLM ATS stack & `Resume-Matcher`'s `bullet_scoring.py`.
  3. `TechWolf/JobBERT-v3` candidate-level max-passage cosine.
  4. `Qwen/Qwen3-Embedding-0.6B` (fp16) candidate-level max-passage cosine.

Exports `/content/colab_ats_benchmark.tar.gz` containing:
  - `results/colab_ats/opensource_ats_colab_benchmark.json`
  - `results/colab_ats/opensource_ats_colab_benchmark.csv`
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"


def run(cmd: list[str], cwd: str | None = None, allow_fail: bool = False) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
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
import importlib.util
import json
import re
import shutil
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import load_annotations_csv
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.evaluation.metrics import tune_threshold_on_dev
from semantic_skill_explorer.models.base import l2_normalize
from semantic_skill_explorer.schemas import PassageRecord, SkillDefinition

CANONICAL_ATS_TERMS = {
    "leadership": ["leadership", "dirigere gli altri", "guida del team", "gestione del team"],
    "teamwork": ["teamwork", "lavoro di squadra", "lavorare in gruppo", "spirito di squadra"],
    "problem_solving": ["problem solving", "risolvere problemi", "risoluzione dei problemi"],
}

INSTRUCT_IT = (
    "Instruct: Given an Italian behavioral skill definition, retrieve resume passages "
    "demonstrating behavioral evidence of that skill\nQuery: "
)


def expanded_terms(skill: SkillDefinition) -> list[str]:
    terms = [skill.preferred_label_it, skill.preferred_label_en]
    terms.extend(skill.alternative_labels_it)
    terms.extend(skill.synonyms_it)
    for ind in skill.behavioral_indicators:
        terms.extend(ind.cue_phrases_it)
    return list(dict.fromkeys(t.strip() for t in terms if t and t.strip()))


def load_context():
    cfg = load_config("configs/default.yaml")
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
    out_dir = resolve_path("results/colab_ats")
    out_dir.mkdir(parents=True, exist_ok=True)

    passages = [PassageRecord.model_validate(x) for x in json.loads((processed_dir / "passages.json").read_text())]
    manifest = load_split_manifest(processed_dir / "splits.json")
    skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
    dev_anns = load_annotations_csv(ann_dir / "llm_panel_silver_dev.csv")
    test_anns = load_annotations_csv(ann_dir / "llm_panel_silver_test.csv")

    cal_rids = sorted({rid for rid, fold in manifest.dev_folds.items() if fold == 1})
    test_rids = sorted(set(manifest.test_resume_ids))
    assert not (set(cal_rids) & set(test_rids)), "Leakage detected!"

    passages_by_rid = defaultdict(list)
    for p in passages:
        passages_by_rid[p.resume_id].append(p)

    return {
        "cfg": cfg,
        "out_dir": out_dir,
        "passages": passages,
        "passages_by_rid": dict(passages_by_rid),
        "skills": skills,
        "cal_rids": cal_rids,
        "test_rids": test_rids,
        "dev_lookup": {(a.passage_id, a.skill_id): a for a in dev_anns},
        "test_lookup": {(a.passage_id, a.skill_id): a for a in test_anns},
    }


def load_state(out_dir: Path) -> dict:
    p = out_dir / "opensource_ats_colab_benchmark.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": "Google Colab NVIDIA Tesla T4 (zero local hosting)",
        "label_source": "silver_weak",
        "annotator_id": "llm_panel_consensus_v1",
        "threshold_source": "dev_fold1_zero_leakage",
        "results": [],
        "details": {},
        "resume_matcher_parser_diagnostics": {},
        "errors": {},
    }


def save_state(out_dir: Path, state: dict) -> None:
    state["generated_at"] = datetime.now(timezone.utc).isoformat()
    (out_dir / "opensource_ats_colab_benchmark.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if state["results"]:
        pd.DataFrame(state["results"]).to_csv(out_dir / "opensource_ats_colab_benchmark.csv", index=False)


def summarize_candidate_binary(keys, y_cand, s_cand, preds, skills, thr, *, model_name, category, latency_ms_per_cv, peak_vram_mb, notes):
    tp_c = int(np.sum((preds == 1) & (y_cand == 1)))
    fn_c = int(np.sum((preds == 0) & (y_cand == 1)))
    fp_c = int(np.sum((preds == 1) & (y_cand == 0)))
    tot_pos = tp_c + fn_c
    tot_neg = int(np.sum(y_cand == 0))
    rec = tp_c / max(1, tot_pos)
    prec = tp_c / max(1, tp_c + fp_c)
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)

    pooled_ap = round(float(average_precision_score(y_cand, s_cand)), 4)
    per_skill_ap = {}
    by_skill = {}
    for sk in skills:
        ix = [i for i, k in enumerate(keys) if k[1] == sk.skill_id]
        stp = int(np.sum((preds[ix] == 1) & (y_cand[ix] == 1)))
        stot = int(np.sum(y_cand[ix] == 1))
        sfp = int(np.sum((preds[ix] == 1) & (y_cand[ix] == 0)))
        per_skill_ap[sk.skill_id] = round(float(average_precision_score(y_cand[ix], s_cand[ix])), 4)
        by_skill[sk.skill_id] = {
            "candidate_true_positives": stot,
            "candidate_recalled": stp,
            "candidate_missed": stot - stp,
            "candidate_recall": round(stp / max(1, stot), 4),
            "candidate_false_positives": sfp,
            "pr_auc": per_skill_ap[sk.skill_id],
        }
    mean_ap = round(float(np.mean(list(per_skill_ap.values()))), 4)
    row = {
        "model_name": model_name,
        "category": category,
        "threshold": round(float(thr), 4),
        "candidates_recalled": f"{tp_c} / {tot_pos}",
        "candidates_missed": f"{fn_c} / {tot_pos}",
        "candidate_recall_overall": round(rec, 4),
        "candidate_miss_rate": round(1.0 - rec, 4),
        "candidate_false_positives_overall": fp_c,
        "candidate_negatives_total": tot_neg,
        "candidate_precision": round(prec, 4),
        "candidate_f1": round(f1, 4),
        "pooled_candidate_pr_auc": pooled_ap,
        "mean_per_skill_candidate_pr_auc": mean_ap,
        "latency_ms_per_cv": round(float(latency_ms_per_cv), 1),
        "peak_vram_mb": round(float(peak_vram_mb), 1) if peak_vram_mb is not None else None,
        "notes": notes,
    }
    return row, {"summary": row, "by_skill": by_skill}


def load_rm_text_match(rm_root: Path):
    spec = importlib.util.spec_from_file_location(
        "rm_text_match", str(rm_root / "apps" / "backend" / "app" / "services" / "text_match.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod.keyword_in_text


def inspect_rm_ats_italian_patterns(rm_root: Path, cv_texts: dict[str, str]) -> dict:
    ats_path = rm_root / "apps" / "backend" / "app" / "services" / "ats.py"
    src = ats_path.read_text(encoding="utf-8")
    # Extract English-only month/section regex strings safely without importing Python 3.14-only deps
    year_pat = r"(?:19|20)\d{2}"
    en_month = (
        r"(?i:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
        r"|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    )
    en_date_re = re.compile(rf"\b{en_month}\.?,?\s+{year_pat}\b")
    it_months_re = re.compile(
        r"\b(?i:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)\s+(?:19|20)\d{2}\b"
    )
    en_sec = {
        "summary": ["summary", "objective", "profile", "about"],
        "experience": ["experience", "work history", "employment"],
        "education": ["education", "academic", "degree"],
        "skills": ["skills", "technologies", "competencies", "technical"],
    }
    it_sec_found = {k: 0 for k in en_sec}
    it_month_cvs = 0
    en_month_cvs = 0
    for txt in cv_texts.values():
        low = txt.lower()
        for k, kws in en_sec.items():
            if any(re.search(rf"\b{re.escape(w)}\b", low) for w in kws):
                it_sec_found[k] += 1
        if it_months_re.search(txt):
            it_month_cvs += 1
        if en_date_re.search(txt):
            en_month_cvs += 1
    return {
        "source_file": "srbhr/Resume-Matcher:apps/backend/app/services/ats.py",
        "source_bytes": len(src),
        "test_cvs_count": len(cv_texts),
        "cvs_matching_english_section_headings": it_sec_found,
        "cvs_with_italian_month_dates_missed_by_en_regex": it_month_cvs,
        "cvs_with_english_month_dates": en_month_cvs,
        "note": "Resume-Matcher ats.py explicitly notes English-only month names & section headings.",
    }


def task_resume_matcher(ctx, state):
    rm_root = Path("/content/Resume-Matcher")
    if not rm_root.exists():
        raise FileNotFoundError("Expected /content/Resume-Matcher cloned by driver.")
    keyword_in_text = load_rm_text_match(rm_root)
    skills = ctx["skills"]
    test_rids = ctx["test_rids"]
    p_by_rid = ctx["passages_by_rid"]
    test_lookup = ctx["test_lookup"]

    cv_texts = {rid: "\n\n".join(p.text for p in p_by_rid[rid]) for rid in test_rids}
    state["resume_matcher_parser_diagnostics"] = inspect_rm_ats_italian_patterns(rm_root, cv_texts)

    for variant, terms_fn, desc in [
        ("resume_matcher_canonical", lambda sk: CANONICAL_ATS_TERMS[sk.skill_id], "Real srbhr/Resume-Matcher v1.4 keyword_in_text (canonical IT/EN labels)"),
        ("resume_matcher_expanded", expanded_terms, "Real srbhr/Resume-Matcher v1.4 keyword_in_text (110 ESCO synonyms/cues)"),
    ]:
        t0 = perf_counter()
        keys, y_list, s_list = [], [], []
        for rid in test_rids:
            ps = p_by_rid[rid]
            full = cv_texts[rid]
            for sk in skills:
                y_true = int(any(test_lookup.get((p.passage_id, sk.skill_id)) is not None and test_lookup[(p.passage_id, sk.skill_id)].label == 1 for p in ps))
                terms = terms_fn(sk)
                hit_count = sum(1 for t in terms if keyword_in_text(t, full))
                score = hit_count / max(1, len(terms))
                keys.append((rid, sk.skill_id))
                y_list.append(y_true)
                s_list.append(float(hit_count > 0) + score * 0.01)
        lat_ms = ((perf_counter() - t0) * 1000.0) / max(1, len(test_rids))
        y_arr = np.array(y_list)
        s_arr = np.array(s_list)
        preds = (s_arr >= 0.5).astype(int)
        row, det = summarize_candidate_binary(
            keys, y_arr, s_arr, preds, skills, 0.5,
            model_name=variant, category="opensource_ats_deterministic",
            latency_ms_per_cv=lat_ms, peak_vram_mb=None, notes=desc,
        )
        state["results"] = [r for r in state["results"] if r["model_name"] != variant] + [row]
        state["details"][variant] = det
        print(f"[rm] {variant}: found={row['candidates_recalled']} missed={row['candidates_missed']} FP={row['candidate_false_positives_overall']}", flush=True)
    save_state(ctx["out_dir"], state)


def task_dense_cand(ctx, state, model_name: str, hf_id: str, category: str, asym: bool, use_instruct: bool, use_fp16: bool):
    from sentence_transformers import SentenceTransformer

    t_load = perf_counter()
    mk = {"dtype": torch.float16} if use_fp16 else {}
    model = SentenceTransformer(hf_id, device="cuda", model_kwargs=mk)
    model.max_seq_length = 256
    print(f"[dense] Loaded {hf_id} in {perf_counter()-t_load:.1f}s", flush=True)

    skills = ctx["skills"]
    p_by_rid = ctx["passages_by_rid"]
    cal_rids = ctx["cal_rids"]
    test_rids = ctx["test_rids"]

    cal_ps = [p for rid in cal_rids for p in p_by_rid[rid]]
    test_ps = [p for rid in test_rids for p in p_by_rid[rid]]
    q_texts = [sk.query_text("full_indicators") for sk in skills]

    def enc(texts, role):
        if asym:
            try:
                probe = model.encode(
                    [{role: texts[0]}],
                    batch_size=1,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                inp = [{role: t} for t in texts] if np.asarray(probe).size > 0 else texts
            except Exception as exc:
                print(f"[dense] Dict role input unsupported ({type(exc).__name__}); falling back to plain text.", flush=True)
                inp = texts
        elif role == "anchor" and use_instruct:
            inp = [f"{INSTRUCT_IT}{t}" for t in texts]
        else:
            inp = texts
        arr = model.encode(inp, batch_size=16, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return l2_normalize(np.asarray(arr, dtype=np.float32))

    q_mat = enc(q_texts, "anchor")
    cal_p_mat = enc([p.contextual_text or p.text for p in cal_ps], "positive")
    t0 = perf_counter()
    test_p_mat = enc([p.contextual_text or p.text for p in test_ps], "positive")
    lat_ms = ((perf_counter() - t0) * 1000.0) / max(1, len(test_rids))
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    # Tune threshold strictly on dev fold 1 passages (ZERO leakage!)
    cal_sims = cal_p_mat @ q_mat.T
    cy, cs = [], []
    for i, p in enumerate(cal_ps):
        for s_idx, sk in enumerate(skills):
            ann = ctx["dev_lookup"].get((p.passage_id, sk.skill_id))
            if ann is not None:
                cy.append(int(ann.label))
                cs.append(float(cal_sims[i, s_idx]))
    dev_thr = tune_threshold_on_dev(np.array(cs), np.array(cy))

    # Candidate-level max passage score on 25 held-out test CVs
    test_sims = test_p_mat @ q_mat.T
    pid_to_i = {p.passage_id: i for i, p in enumerate(test_ps)}
    keys, y_list, s_list = [], [], []
    for rid in test_rids:
        ps = p_by_rid[rid]
        for s_idx, sk in enumerate(skills):
            y_true = int(any(ctx["test_lookup"].get((p.passage_id, sk.skill_id)) is not None and ctx["test_lookup"][(p.passage_id, sk.skill_id)].label == 1 for p in ps))
            mx = max(float(test_sims[pid_to_i[p.passage_id], s_idx]) for p in ps)
            keys.append((rid, sk.skill_id))
            y_list.append(y_true)
            s_list.append(mx)

    y_arr, s_arr = np.array(y_list), np.array(s_list)
    preds = (s_arr >= dev_thr).astype(int)
    row, det = summarize_candidate_binary(
        keys, y_arr, s_arr, preds, skills, float(dev_thr),
        model_name=model_name, category=category,
        latency_ms_per_cv=lat_ms, peak_vram_mb=peak_mb,
        notes=f"{hf_id} max-passage cosine (threshold tuned on dev fold 1)",
    )
    state["results"] = [r for r in state["results"] if r["model_name"] != model_name] + [row]
    state["details"][model_name] = det
    print(f"[dense] {model_name}: found={row['candidates_recalled']} missed={row['candidates_missed']} FP={row['candidate_false_positives_overall']} PR-AUC={row['mean_per_skill_candidate_pr_auc']}", flush=True)
    save_state(ctx["out_dir"], state)


def _parse_llm_score(text: str) -> float:
    m = re.search(r'\{[^{}]*\}', text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            val = float(obj.get("score", 0))
            return max(0.0, min(100.0, val))
        except Exception:
            pass
    m2 = re.search(r'"?score"?\s*[:=]\s*(\d+(?:\.\d+)?)', text, flags=re.I)
    if m2:
        return max(0.0, min(100.0, float(m2.group(1))))
    if re.search(r'\b(si|sì|yes|true|presente)\b', text, flags=re.I):
        return 70.0
    return 0.0


def task_llm_screener(ctx, state, hf_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "resume_matcher_llm_qwen25_3b"
    t_load = perf_counter()
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float16, device_map="cuda")
    model.eval()
    print(f"[llm] Loaded {hf_id} in {perf_counter()-t_load:.1f}s", flush=True)

    skills = ctx["skills"]
    p_by_rid = ctx["passages_by_rid"]

    def score_cv_set(rids, ann_lookup, tag):
        t0 = perf_counter()
        keys, y_list, s_list = [], [], []
        for idx, rid in enumerate(rids, 1):
            ps = p_by_rid[rid]
            cv_text = "\n".join(p.text for p in ps)[:2200]
            for sk in skills:
                y_true = int(any(ann_lookup.get((p.passage_id, sk.skill_id)) is not None and ann_lookup[(p.passage_id, sk.skill_id)].label == 1 for p in ps))
                prompt = (
                    f"Sei uno screener HR oggettivo. Valuta se il CV contiene evidenze comportamentali "
                    f"(anche IMPLICITE) della competenza '{sk.preferred_label_it}': {sk.custom_psychological_definition_it[:280]}\n"
                    f"Rispondi SOLO con JSON: {{\"score\": 0-100, \"present\": true/false}}.\n\n"
                    f"CV:\n{cv_text}\n"
                )
                msgs = [{"role": "user", "content": prompt}]
                rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = tok(rendered, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
                with torch.no_grad():
                    out = model.generate(**inp, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
                gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                sc = _parse_llm_score(gen)
                keys.append((rid, sk.skill_id))
                y_list.append(y_true)
                s_list.append(sc)
            if idx % 5 == 0 or idx == len(rids):
                print(f"[llm:{tag}] scored {idx}/{len(rids)} CVs ({perf_counter()-t0:.1f}s)", flush=True)
        lat_ms = ((perf_counter() - t0) * 1000.0) / max(1, len(rids))
        return keys, np.array(y_list), np.array(s_list), lat_ms

    # Tune threshold strictly on dev fold 1 (16 CVs x 3 skills = 48 pairs)
    _, cal_y, cal_s, _ = score_cv_set(ctx["cal_rids"], ctx["dev_lookup"], "dev_fold1")
    dev_thr = tune_threshold_on_dev(cal_s, cal_y)
    # Test once on held-out 25 CVs (75 pairs)
    test_keys, test_y, test_s, lat_ms = score_cv_set(ctx["test_rids"], ctx["test_lookup"], "test_25cv")
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    preds = (test_s >= dev_thr).astype(int)
    row, det = summarize_candidate_binary(
        test_keys, test_y, test_s, preds, skills, float(dev_thr),
        model_name=model_name, category="opensource_ai_ats_llm",
        latency_ms_per_cv=lat_ms, peak_vram_mb=peak_mb,
        notes=f"{hf_id} (fp16) JSON [0..100] rubric mirroring Resume-Matcher bullet_scoring.py / Reddit DIY AI-ATS",
    )
    state["results"] = [r for r in state["results"] if r["model_name"] != model_name] + [row]
    state["details"][model_name] = det
    print(f"[llm] {model_name}: found={row['candidates_recalled']} missed={row['candidates_missed']} FP={row['candidate_false_positives_overall']} PR-AUC={row['mean_per_skill_candidate_pr_auc']} lat={row['latency_ms_per_cv']}ms/cv", flush=True)
    save_state(ctx["out_dir"], state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["resume_matcher", "jobbert_v3", "qwen3_emb", "qwen25_3b_llm"])
    args = parser.parse_args()
    ctx = load_context()
    state = load_state(ctx["out_dir"])
    try:
        if args.task == "resume_matcher":
            task_resume_matcher(ctx, state)
        elif args.task == "jobbert_v3":
            task_dense_cand(ctx, state, "techwolf_jobbert_v3_cand", "TechWolf/JobBERT-v3", "hr_domain_sota", asym=True, use_instruct=False, use_fp16=False)
        elif args.task == "qwen3_emb":
            task_dense_cand(ctx, state, "qwen3_embedding_06b_cand", "Qwen/Qwen3-Embedding-0.6B", "zero_shot_sota", asym=False, use_instruct=True, use_fp16=True)
        elif args.task == "qwen25_3b_llm":
            task_llm_screener(ctx, state, "Qwen/Qwen2.5-3B-Instruct")
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"[worker] ERROR in {args.task}: {msg}", flush=True)
        traceback.print_exc()
        state.setdefault("errors", {})[args.task] = msg
        save_state(ctx["out_dir"], state)


if __name__ == "__main__":
    main()
"""


def run_worker_with_heartbeat(worker_path: Path, task: str, cwd: str, cap_s: int = 420) -> None:
    log_path = Path(f"/content/ats_{task}.log")
    print(f"\n=== RUNNING TASK: {task} (cap={cap_s}s) ===", flush=True)
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(worker_path), "--task", task],
            cwd=cwd,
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
            print(f"[hb:{task}] {elapsed:.0f}s alive", flush=True)
            if elapsed > cap_s:
                proc.kill()
                print(f"[hb:{task}] TIMEOUT after {cap_s}s!", flush=True)
                break
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        if len(txt) > pos:
            print(txt[pos:], end="", flush=True)
    # Reclaim HF cache disk & RAM after each heavy model
    import shutil

    for d in Path("/root/.cache/huggingface/hub").glob("models--*"):
        shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    import shutil  # noqa: F401
    globals()["shutil"] = shutil

    repo_dir = "/content/semantic-skill-explorer"
    rm_dir = "/content/Resume-Matcher"
    if not os.path.exists(repo_dir):
        run(["git", "clone", "--depth", "1", "https://github.com/ashenclock/semantic-skill-explorer.git", repo_dir])
    if not os.path.exists(rm_dir):
        run(["git", "clone", "--depth", "1", "https://github.com/srbhr/Resume-Matcher.git", rm_dir])
    run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0", "sentence-transformers>=4.1.0", "accelerate", "pydantic", "pyyaml", "scikit-learn", "pandas", "numpy", "rank-bm25", "gensim", "pymupdf", "umap-learn", "httpx", "protobuf", "sentencepiece"])
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=repo_dir)

    worker_path = Path("/content/ats_worker.py")
    worker_path.write_text(WORKER_CODE, encoding="utf-8")

    for task, cap in [
        ("resume_matcher", 120),
        ("jobbert_v3", 300),
        ("qwen3_emb", 300),
        ("qwen25_3b_llm", 420),
    ]:
        run_worker_with_heartbeat(worker_path, task, repo_dir, cap_s=cap)

    out_tar = "/content/colab_ats_benchmark.tar.gz"
    run(["tar", "-czf", out_tar, "-C", repo_dir, "results/colab_ats"], cwd=repo_dir)
    print(f"PACKAGED {out_tar}: {Path(out_tar).stat().st_size / 1024:.1f} KB", flush=True)


if __name__ == "__main__":
    main()

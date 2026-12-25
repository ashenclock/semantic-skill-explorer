#!/usr/bin/env python3
"""Transparent Lexical-ATS Filter Gap Analysis (Proxy — NOT a Live Third-Party ATS API Call).

Quantifies how many qualified held-out candidates (25 CVs, 702 passages, 2,106 passage-skill pairs
from the blind 3-agent semantic panel `llm_panel_consensus_v1`) are silently missed by:
1. `ats_sql_like_canonical`: Standard keyword/SQL-LIKE ATS filter matching only canonical ESCO
   Italian/English skill labels (mirrors Frappe HR `like` / Zoho `word` REST filters).
2. `ats_boolean_expanded`: Manually engineered boolean OR filter covering all ESCO synonyms,
   alternative labels, and behavioral cue phrases.

Compares these strictly separated lexical proxies against Semantic Skill Explorer's semantic
pipelines (`finetuned_v2_hardneg`, `gated_fusion_ensemble`, `tri_it_mlx_multi` GatedAttentionMIL).
NEVER fabricates live ATS API scores: `execution_mode='lexical_ats_semantics_proxy'`.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from semantic_skill_explorer.app.clustering import load_cached_model_matrices
from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import load_annotations_csv
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.evaluation.calibration import (
    PerSkillCalibrator,
    select_operating_points_on_dev,
)
from semantic_skill_explorer.evaluation.metrics import tune_threshold_on_dev
from semantic_skill_explorer.schemas import PassageRecord, SkillDefinition

# Canonical IT/EN skill labels reflecting realistic recruiter keyword queries in SQL/LIKE ATS filters
CANONICAL_ATS_TERMS: dict[str, list[str]] = {
    "leadership": ["leadership", "dirigere gli altri", "guida del team", "gestione del team"],
    "teamwork": ["teamwork", "lavoro di squadra", "lavorare in gruppo", "spirito di squadra"],
    "problem_solving": ["problem solving", "risolvere problemi", "risoluzione dei problemi"],
}


def _match_any(text: str, terms: list[str]) -> bool:
    low = (text or "").lower()
    for term in terms:
        norm = term.strip().lower()
        if not norm:
            continue
        pattern = rf"(?<!\w){re.escape(norm)}(?!\w)"
        if re.search(pattern, low):
            return True
    return False


def _expanded_terms(skill: SkillDefinition) -> list[str]:
    terms: list[str] = [skill.preferred_label_it, skill.preferred_label_en]
    terms.extend(skill.alternative_labels_it)
    terms.extend(skill.synonyms_it)
    for ind in skill.behavioral_indicators:
        terms.extend(ind.cue_phrases_it)
    return list(dict.fromkeys(t.strip() for t in terms if t and t.strip()))


def _score_filter(
    name: str,
    description: str,
    terms_by_skill: dict[str, list[str]],
    passages_by_rid: dict[str, list[PassageRecord]],
    test_anns: list[Any],
    skills: list[SkillDefinition],
) -> dict[str, Any]:
    ann_by_key = {(a.passage_id, a.skill_id): a for a in test_anns}
    per_skill: dict[str, Any] = {}
    tot_pos_pass = tot_hit_pass = tot_imp_pass = tot_imp_hit = 0
    tot_pos_cand = tot_hit_cand = tot_fp_cand = 0

    for sk in skills:
        terms = terms_by_skill[sk.skill_id]
        s_pos_pass = s_hit_pass = s_imp_pass = s_imp_hit = 0
        s_pos_cand = s_hit_cand = s_fp_cand = 0

        for rid, ps in sorted(passages_by_rid.items()):
            cand_true_pos = any(
                ann_by_key.get((p.passage_id, sk.skill_id)) is not None
                and ann_by_key[(p.passage_id, sk.skill_id)].label == 1
                for p in ps
            )
            cand_hit = any(_match_any(p.text, terms) for p in ps)

            if cand_true_pos:
                s_pos_cand += 1
                if cand_hit:
                    s_hit_cand += 1
            elif cand_hit:
                s_fp_cand += 1

            for p in ps:
                ann = ann_by_key.get((p.passage_id, sk.skill_id))
                if ann is None or ann.label != 1:
                    continue
                s_pos_pass += 1
                p_hit = _match_any(p.text, terms)
                if p_hit:
                    s_hit_pass += 1
                if ann.evidence_explicitness == "implicit":
                    s_imp_pass += 1
                    if p_hit:
                        s_imp_hit += 1

        tot_pos_pass += s_pos_pass
        tot_hit_pass += s_hit_pass
        tot_imp_pass += s_imp_pass
        tot_imp_hit += s_imp_hit
        tot_pos_cand += s_pos_cand
        tot_hit_cand += s_hit_cand
        tot_fp_cand += s_fp_cand

        per_skill[sk.skill_id] = {
            "candidate_true_positives": s_pos_cand,
            "candidate_recalled": s_hit_cand,
            "candidate_missed": s_pos_cand - s_hit_cand,
            "candidate_recall": round(s_hit_cand / max(1, s_pos_cand), 4),
            "candidate_false_positives": s_fp_cand,
            "passage_recall": round(s_hit_pass / max(1, s_pos_pass), 4),
            "passage_implicit_recall": round(s_imp_hit / max(1, s_imp_pass), 4),
            "terms_count": len(terms),
        }

    return {
        "filter_name": name,
        "description": description,
        "candidate_recall_overall": round(tot_hit_cand / max(1, tot_pos_cand), 4),
        "candidates_missed_overall": f"{tot_pos_cand - tot_hit_cand} / {tot_pos_cand}",
        "candidate_miss_rate": round((tot_pos_cand - tot_hit_cand) / max(1, tot_pos_cand), 4),
        "candidate_false_positives_overall": tot_fp_cand,
        "passage_recall_overall": round(tot_hit_pass / max(1, tot_pos_pass), 4),
        "passage_implicit_recall_overall": round(tot_imp_hit / max(1, tot_imp_pass), 4),
        "by_skill": per_skill,
    }


def _summarize_candidate_preds(
    keys: list[tuple[str, str]],
    y_cand: np.ndarray,
    preds: np.ndarray,
    skills: list[SkillDefinition],
    threshold_value: float,
) -> dict[str, Any]:
    tp_c = int(np.sum((preds == 1) & (y_cand == 1)))
    fn_c = int(np.sum((preds == 0) & (y_cand == 1)))
    fp_c = int(np.sum((preds == 1) & (y_cand == 0)))
    tot_pos = tp_c + fn_c
    rec = tp_c / max(1, tot_pos)
    prec = tp_c / max(1, tp_c + fp_c)
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    by_skill: dict[str, Any] = {}
    for sk in skills:
        ix = [i for i, k in enumerate(keys) if k[1] == sk.skill_id]
        stp = int(np.sum((preds[ix] == 1) & (y_cand[ix] == 1)))
        stot = int(np.sum(y_cand[ix] == 1))
        sfp = int(np.sum((preds[ix] == 1) & (y_cand[ix] == 0)))
        by_skill[sk.skill_id] = {
            "candidate_true_positives": stot,
            "candidate_recalled": stp,
            "candidate_missed": stot - stp,
            "candidate_recall": round(stp / max(1, stot), 4),
            "candidate_false_positives": sfp,
        }
    return {
        "threshold": round(float(threshold_value), 4),
        "candidates_recalled": f"{tp_c} / {tot_pos}",
        "candidates_missed": f"{fn_c} / {tot_pos}",
        "candidate_recall_overall": round(rec, 4),
        "candidate_miss_rate": round(1.0 - rec, 4),
        "candidate_false_positives_overall": fp_c,
        "candidate_precision": round(prec, 4),
        "candidate_f1": round(f1, 4),
        "by_skill": by_skill,
    }


def _score_cached_sota_candidate_level(
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    processed_dir: Any,
    ann_dir: Any,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Evaluate cached `best_small_sota` at candidate level using dev-fold-1 thresholds only."""
    dev_csv = ann_dir / "llm_panel_silver_dev.csv"
    test_csv = ann_dir / "llm_panel_silver_test.csv"
    split_path = processed_dir / "splits.json"
    if not (dev_csv.exists() and test_csv.exists() and split_path.exists()):
        return None
    try:
        p_mat, q_mat, p_src, q_src = load_cached_model_matrices(
            "best_small_sota", passages, skills, config=cfg
        )
    except FileNotFoundError:
        return None

    manifest = load_split_manifest(split_path)
    dev_anns = load_annotations_csv(dev_csv)
    test_anns = load_annotations_csv(test_csv)
    cal_rids = {rid for rid, fold in manifest.dev_folds.items() if fold == 1}
    test_rids = set(manifest.test_resume_ids)
    dev_lookup = {(a.passage_id, a.skill_id): a for a in dev_anns}
    test_lookup = {(a.passage_id, a.skill_id): a for a in test_anns}
    pid_to_idx = {p.passage_id: i for i, p in enumerate(passages)}
    sims = p_mat @ q_mat.T

    cy, cs, csk = [], [], []
    for p in passages:
        if p.resume_id not in cal_rids:
            continue
        for s_idx, sk in enumerate(skills):
            ann = dev_lookup.get((p.passage_id, sk.skill_id))
            if ann is not None:
                cy.append(int(ann.label))
                cs.append(float(sims[pid_to_idx[p.passage_id], s_idx]))
                csk.append(sk.skill_id)

    raw_dev_thr = tune_threshold_on_dev(np.array(cs), np.array(cy))
    cal = PerSkillCalibrator(method="platt").fit(np.array(cs), np.array(cy), csk)
    cp = cal.predict_proba(np.array(cs), csk)

    ty, ts, tsk, te, t_pids = [], [], [], [], []
    for p in passages:
        if p.resume_id not in test_rids:
            continue
        for s_idx, sk in enumerate(skills):
            ann = test_lookup.get((p.passage_id, sk.skill_id))
            if ann is not None:
                ty.append(int(ann.label))
                ts.append(float(sims[pid_to_idx[p.passage_id], s_idx]))
                tsk.append(sk.skill_id)
                te.append(ann.evidence_explicitness)
                t_pids.append((p.resume_id, p.passage_id, sk.skill_id))

    tp = cal.predict_proba(np.array(ts), tsk)
    ops = select_operating_points_on_dev(cp, np.array(cy), tp, np.array(ty), eval_explicitness=te)

    by_cand_raw: dict[tuple[str, str], float] = {}
    by_cand_prob: dict[tuple[str, str], float] = {}
    by_cand_true: dict[tuple[str, str], int] = {}
    for (rid, _, sid), y, s, pr in zip(t_pids, ty, ts, tp, strict=True):
        key = (rid, sid)
        by_cand_raw[key] = max(by_cand_raw.get(key, -1e9), s)
        by_cand_prob[key] = max(by_cand_prob.get(key, -1e9), float(pr))
        by_cand_true[key] = max(by_cand_true.get(key, 0), y)

    keys = sorted(by_cand_true.keys())
    y_cand = np.array([by_cand_true[k] for k in keys])
    s_cand = np.array([by_cand_raw[k] for k in keys])
    p_cand = np.array([by_cand_prob[k] for k in keys])

    per_skill_pr_auc = {
        sk.skill_id: round(
            float(
                average_precision_score(
                    y_cand[[i for i, k in enumerate(keys) if k[1] == sk.skill_id]],
                    s_cand[[i for i, k in enumerate(keys) if k[1] == sk.skill_id]],
                )
            ),
            4,
        )
        for sk in skills
    }
    f2_thr = float(ops["high_recall_f2"]["threshold_prob"])

    return {
        "level": "candidate_resume_level",
        "model_name": "best_small_sota",
        "matrix_source": p_src,
        "skill_vector_source": q_src,
        "threshold_source": "dev_fold1_zero_leakage",
        "total_candidate_skill_pairs": len(keys),
        "true_positives": int(y_cand.sum()),
        "true_negatives": int((1 - y_cand).sum()),
        "pooled_candidate_pr_auc": round(float(average_precision_score(y_cand, s_cand)), 4),
        "mean_per_skill_candidate_pr_auc": round(float(np.mean(list(per_skill_pr_auc.values()))), 4),
        "per_skill_pr_auc": per_skill_pr_auc,
        "raw_dev_threshold": _summarize_candidate_preds(
            keys, y_cand, (s_cand >= raw_dev_thr).astype(int), skills, float(raw_dev_thr)
        ),
        "calibrated_f2_operating_point": _summarize_candidate_preds(
            keys, y_cand, (p_cand >= f2_thr).astype(int), skills, f2_thr
        ),
    }


def main() -> None:
    cfg = load_config("configs/default.yaml")
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
    results_dir = resolve_path(cfg["evaluation"]["results_dir"])

    passages = [
        PassageRecord.model_validate(x)
        for x in json.loads((processed_dir / "passages.json").read_text(encoding="utf-8"))
    ]
    skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
    test_anns = load_annotations_csv(ann_dir / "llm_panel_silver_test.csv")

    test_rids = {a.resume_id for a in test_anns}
    passages_by_rid: dict[str, list[PassageRecord]] = {}
    for p in passages:
        if p.resume_id in test_rids:
            passages_by_rid.setdefault(p.resume_id, []).append(p)

    sql_like_report = _score_filter(
        name="ats_sql_like_canonical",
        description=(
            "Simulates keyword/SQL-LIKE ATS REST search (`Frappe HR like`, `Zoho Recruit word`) "
            "using canonical IT/EN skill labels only. NOT a live third-party API call."
        ),
        terms_by_skill={sk.skill_id: CANONICAL_ATS_TERMS[sk.skill_id] for sk in skills},
        passages_by_rid=passages_by_rid,
        test_anns=test_anns,
        skills=skills,
    )

    boolean_report = _score_filter(
        name="ats_boolean_expanded",
        description=(
            "Simulates manually engineered boolean OR ATS filter using all ESCO synonyms, "
            "alternative labels, and behavioral cue phrases. NOT a live third-party API call."
        ),
        terms_by_skill={sk.skill_id: _expanded_terms(sk) for sk in skills},
        passages_by_rid=passages_by_rid,
        test_anns=test_anns,
        skills=skills,
    )

    # Pull real semantic comparison metrics when available
    semantic_refs: dict[str, Any] = {}
    ens_path = results_dir / "gated_ensemble_blind_panel.json"
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        semantic_refs["gated_fusion_ensemble"] = ens["gated_fusion_ensemble"]["summary"]
        tri_mil = ens.get("gated_attention_mil_blind_panel", {}).get("tri_it_mlx_multi", {})
        if tri_mil:
            tot_pos = sum(v["test_pos_bags"] for v in tri_mil["skills"].values())
            tot_rec = sum(
                round(v["classification"]["recall_pos"] * v["test_pos_bags"])
                for v in tri_mil["skills"].values()
            )
            semantic_refs["tri_backbone_gated_mil"] = {
                "level": "candidate_resume_level",
                "mean_pr_auc": tri_mil["mean_pr_auc"],
                "mean_macro_f1": tri_mil["mean_macro_f1"],
                "candidate_recall_overall": round(tot_rec / max(1, tot_pos), 4),
                "candidates_recalled": f"{tot_rec} / {tot_pos}",
            }

    v2_path = resolve_path("results/colab_v2/results/colab_v2/blind_panel_benchmark.json")
    if not v2_path.exists():
        v2_path = results_dir / "blind_panel_benchmark.json"
    if v2_path.exists():
        v2_data = json.loads(v2_path.read_text(encoding="utf-8"))
        for row in v2_data.get("summary", []):
            if row.get("model_name") in ("finetuned_v2_hardneg", "hybrid_rrf_v2", "hybrid_rrf_v2_rerank", "bge_m3_zeroshot"):
                semantic_refs[row["model_name"]] = row

    sota_cand = _score_cached_sota_candidate_level(passages, skills, processed_dir, ann_dir, cfg)
    if sota_cand is not None:
        semantic_refs["best_small_sota_candidate_level"] = sota_cand

    os_ats_path = results_dir / "opensource_ats_colab_benchmark.json"
    os_ats_payload: dict[str, Any] = {}
    if os_ats_path.exists():
        os_ats_payload = json.loads(os_ats_path.read_text(encoding="utf-8"))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "lexical_ats_semantics_proxy",
        "is_live_ats_api_call": False,
        "label_source": "silver_weak",
        "annotator_id": "llm_panel_consensus_v1",
        "heldout_resumes": len(passages_by_rid),
        "disclaimer": (
            "Proxy simulation of keyword-only ATS search semantics (SQL LIKE / Zoho word / Boolean OR) "
            "run locally on the 25 held-out Italian CVs (`llm_panel_consensus_v1`). None of the audited "
            "ATS platforms (Harly, Frappe HR, Zoho Recruit, OpenCATS) exposes a public passage-level "
            "semantic matching REST API for live same-task benchmarking. No Workday replication claimed."
        ),
        "lexical_ats_filters": [sql_like_report, boolean_report],
        "semantic_pipeline_references": semantic_refs,
        "opensource_ats_colab_results": os_ats_payload.get("results", []),
        "opensource_ats_parser_diagnostics": os_ats_payload.get("resume_matcher_parser_diagnostics", {}),
        "opensource_ats_errors": os_ats_payload.get("errors", {}),
    }
    out_path = results_dir / "ats_lexical_gap_analysis.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["lexical_ats_filters"], indent=2, ensure_ascii=False))
    if "tri_backbone_gated_mil" in semantic_refs:
        print("Semantic ref (tri_backbone_gated_mil):", semantic_refs["tri_backbone_gated_mil"])
    if "best_small_sota_candidate_level" in semantic_refs:
        print("Semantic ref (best_small_sota_candidate_level):", json.dumps(semantic_refs["best_small_sota_candidate_level"], indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

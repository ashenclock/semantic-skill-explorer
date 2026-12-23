#!/usr/bin/env python3
"""Aggregate multi-agent semantic panel annotations into leak-free consensus CSVs & agreement stats.

Strict Scientific Integrity Rules:
1. NEVER writes to `human_gold_annotations.csv`. Every agent-derived annotation is tagged
   `label_source='silver_weak'` with explicit `annotator_id='llm_panel_consensus_v1'` (or individual
   persona IDs) and stored in `data/annotations/llm_panel_silver_*.csv`.
2. Enforces 100% split separation (`dev_resume_ids` vs `test_resume_ids`, zero overlap).
3. Computes exact pairwise Cohen's kappa and 3-rater Fleiss' kappa on the blind 702-passage
   held-out test set (2,106 passage-skill pairs) and exports all 2-vs-1 disagreements as a
   prioritized Human Review Queue (`data/annotations/human_priority_review_queue.csv`) for the
   psychologist in Annotation Studio.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import save_annotations_csv
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.schemas import AnnotationRecord, PassageRecord

SKILLS: tuple[str, ...] = ("leadership", "teamwork", "problem_solving")


def compute_fleiss_kappa(vote_matrix: list[list[int]]) -> float:
    """Compute Fleiss' kappa over N items rated by k raters into binary categories [0, 1]."""
    n_items = len(vote_matrix)
    if n_items == 0:
        return 0.0
    k = len(vote_matrix[0])
    if k < 2:
        return 1.0

    # Counts per category (0 and 1) for each item
    n0_list = [row.count(0) for row in vote_matrix]
    n1_list = [row.count(1) for row in vote_matrix]

    total_ratings = float(n_items * k)
    p0 = sum(n0_list) / total_ratings
    p1 = sum(n1_list) / total_ratings
    p_e = p0 * p0 + p1 * p1
    if abs(1.0 - p_e) < 1e-12:
        return float("nan")

    p_i_sum = 0.0
    denom = float(k * (k - 1))
    for c0, c1 in zip(n0_list, n1_list, strict=True):
        p_i_sum += (c0 * (c0 - 1) + c1 * (c1 - 1)) / denom
    p_bar = p_i_sum / float(n_items)
    return float((p_bar - p_e) / (1.0 - p_e))


def rounded_kappa(value: float) -> float | None:
    return round(value, 4) if math.isfinite(value) else None


def _load_panel_files(
    shards: list[tuple[Path, set[str]]],
    valid_passages: dict[str, PassageRecord],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load merged positive annotations across shards for a single persona."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for path, expected_ids in shards:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("reviewed_passage_count") != len(expected_ids):
            raise ValueError(f"{path.name}: reviewed passage count does not match its input shard")
        for item in payload["positives"]:
            pid = str(item["passage_id"])
            sid = str(item["skill_id"])
            if pid not in expected_ids or sid not in SKILLS or (pid, sid) in merged:
                raise ValueError(f"{path.name}: unexpected or duplicate pair {pid}/{sid}")
            expl = str(item.get("evidence_explicitness", "implicit")).lower()
            if expl not in ("explicit", "implicit"):
                expl = "implicit"
            grade = int(item.get("relevance_grade", 1))
            grade = 2 if grade >= 2 else 1
            merged[(pid, sid)] = {
                "passage_id": pid,
                "resume_id": valid_passages[pid].resume_id,
                "skill_id": sid,
                "evidence_explicitness": expl,
                "relevance_grade": grade,
                "rationale": str(item.get("rationale", "")).strip(),
            }
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "panel_dir", type=Path, help="Directory containing input and completed reviewer shards"
    )
    scratch = parser.parse_args().panel_dir
    cfg = load_config("configs/default.yaml")
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    ann_dir = resolve_path(cfg["dataset"]["annotations_dir"])
    results_dir = resolve_path(cfg["evaluation"]["results_dir"])
    passages = [
        PassageRecord.model_validate(x)
        for x in json.loads((processed_dir / "passages.json").read_text(encoding="utf-8"))
    ]
    manifest = load_split_manifest(processed_dir / "splits.json")
    test_rids = set(manifest.test_resume_ids)
    dev_rids = set(manifest.dev_resume_ids)
    assert not (test_rids & dev_rids)

    test_passages = [p for p in passages if p.resume_id in test_rids]
    dev_passages = [p for p in passages if p.resume_id in dev_rids]
    test_by_id = {p.passage_id: p for p in test_passages}
    dev_by_id = {p.passage_id: p for p in dev_passages}

    def read_shard_ids(name: str, valid: dict[str, PassageRecord]) -> set[str]:
        rows = json.loads((scratch / name).read_text(encoding="utf-8"))
        ids = {row["passage_id"] for row in rows}
        if len(ids) != len(rows) or not ids <= valid.keys():
            raise ValueError(f"{name}: duplicate or out-of-split passage IDs")
        return ids

    test_shards = [read_shard_ids(f"test_blind_shard{i}.json", test_by_id) for i in (1, 2)]
    dev_shards = [read_shard_ids(f"dev_cand_shard{i}.json", dev_by_id) for i in (1, 2)]
    if test_shards[0] & test_shards[1] or set.union(*test_shards) != test_by_id.keys():
        raise ValueError("Test shards must cover the held-out split exactly once")
    if dev_shards[0] & dev_shards[1]:
        raise ValueError("Development shards overlap")

    def reviewer_shards(prefix: str, shards: list[set[str]]) -> list[tuple[Path, set[str]]]:
        return [(scratch / f"{prefix}_s{i}.json", ids) for i, ids in enumerate(shards, start=1)]

    reviewer_files = [
        path
        for prefix, shards in (
            ("test_psych", test_shards),
            ("test_skeptic", test_shards),
            ("test_linguist", test_shards),
            ("dev_psych", dev_shards),
            ("dev_skeptic", dev_shards),
        )
        for path, _ in reviewer_shards(prefix, shards)
        if not path.is_file()
    ]
    if reviewer_files:
        parser.error("missing reviewer files: " + ", ".join(path.name for path in reviewer_files))

    # ------------------------------------------------------------------
    # 1. Held-Out BLIND Test Panel (3 independent personas x 702 passages)
    # ------------------------------------------------------------------
    test_personas = {
        "psychometrician": _load_panel_files(
            reviewer_shards("test_psych", test_shards), test_by_id
        ),
        "skeptic": _load_panel_files(reviewer_shards("test_skeptic", test_shards), test_by_id),
        "linguist": _load_panel_files(reviewer_shards("test_linguist", test_shards), test_by_id),
    }

    persona_names = ["psychometrician", "skeptic", "linguist"]
    vectors: dict[str, list[int]] = {name: [] for name in persona_names}
    vote_matrix: list[list[int]] = []
    skill_votes: dict[str, list[list[int]]] = {s: [] for s in SKILLS}

    test_consensus_records: list[AnnotationRecord] = []
    disagreement_rows: list[dict[str, Any]] = []
    test_stats: dict[str, Any] = {
        "total_pairs": 0,
        "consensus_pos": 0,
        "unanimous_pos": 0,
        "majority_2of3_pos": 0,
        "disagreement_pairs": 0,
        "by_skill": {},
    }

    now_iso = datetime.now(timezone.utc).isoformat()
    for p in test_passages:
        for sid in SKILLS:
            key = (p.passage_id, sid)
            votes = [1 if key in test_personas[name] else 0 for name in persona_names]
            for name, v in zip(persona_names, votes, strict=True):
                vectors[name].append(v)
            vote_matrix.append(votes)
            skill_votes[sid].append(votes)

            pos_votes = sum(votes)
            is_pos = 1 if pos_votes >= 2 else 0
            test_stats["total_pairs"] += 1
            if is_pos:
                test_stats["consensus_pos"] += 1
                if pos_votes == 3:
                    test_stats["unanimous_pos"] += 1
                else:
                    test_stats["majority_2of3_pos"] += 1
            if pos_votes in (1, 2):
                test_stats["disagreement_pairs"] += 1
                voter_notes = [
                    f"{name}: {test_personas[name][key]['rationale']}"
                    for name in persona_names
                    if key in test_personas[name]
                ]
                disagreement_rows.append(
                    {
                        "passage_id": p.passage_id,
                        "resume_id": p.resume_id,
                        "section": p.section,
                        "skill_id": sid,
                        "panel_pos_votes": pos_votes,
                        "proposed_label": is_pos,
                        "text": p.text,
                        "panel_rationales": " | ".join(voter_notes),
                        "human_gold_label": "",
                        "human_explicitness": "",
                        "human_annotator_id": "",
                        "human_notes": "",
                    }
                )

            if is_pos:
                voters = [
                    test_personas[name][key] for name in persona_names if key in test_personas[name]
                ]
                expl_counts = Counter(v["evidence_explicitness"] for v in voters)
                expl = (
                    "explicit" if expl_counts["explicit"] >= expl_counts["implicit"] else "implicit"
                )
                # Grade 2 if majority of positive voters gave grade 2, else 1
                g2_votes = sum(1 for v in voters if v["relevance_grade"] == 2)
                grade = 2 if g2_votes >= (len(voters) / 2.0) else 1
                rationale = f"[panel {pos_votes}/3] " + voters[0]["rationale"]
            else:
                expl = "none"
                grade = 0
                rationale = f"[panel {pos_votes}/3] Nessuna evidenza comportamentale verificata."

            test_consensus_records.append(
                AnnotationRecord(
                    annotation_id=f"panel_test_{p.passage_id}_{sid}",
                    passage_id=p.passage_id,
                    resume_id=p.resume_id,
                    skill_id=sid,
                    label=is_pos,  # type: ignore[arg-type]
                    evidence_explicitness=expl,  # type: ignore[arg-type]
                    relevance_grade=grade,  # type: ignore[arg-type]
                    label_source="silver_weak",  # Strictly separated from human_gold!
                    annotator_id="llm_panel_consensus_v1",
                    rationale=rationale,
                    created_at=now_iso,
                )
            )

    pairwise_kappa: dict[str, float | None] = {}
    for i in range(len(persona_names)):
        for j in range(i + 1, len(persona_names)):
            a, b = persona_names[i], persona_names[j]
            pairwise_kappa[f"{a}_vs_{b}"] = rounded_kappa(
                float(cohen_kappa_score(vectors[a], vectors[b]))
            )

    fleiss_overall = rounded_kappa(compute_fleiss_kappa(vote_matrix))
    fleiss_by_skill = {s: rounded_kappa(compute_fleiss_kappa(skill_votes[s])) for s in SKILLS}

    for sid in SKILLS:
        s_recs = [r for r in test_consensus_records if r.skill_id == sid]
        pos_recs = [r for r in s_recs if r.label == 1]
        test_stats["by_skill"][sid] = {
            "total": len(s_recs),
            "positive": len(pos_recs),
            "explicit": sum(1 for r in pos_recs if r.evidence_explicitness == "explicit"),
            "implicit": sum(1 for r in pos_recs if r.evidence_explicitness == "implicit"),
            "grade_2": sum(1 for r in pos_recs if r.relevance_grade == 2),
            "fleiss_kappa": fleiss_by_skill[sid],
        }

    # ------------------------------------------------------------------
    # 2. DEV-ONLY Panel (2 independent personas x 531 pooled candidates)
    #    Produces verified positives + verified hard negatives
    # ------------------------------------------------------------------
    dev_cand_ids = set.union(*dev_shards)

    dev_personas = {
        "psychometrician": _load_panel_files(reviewer_shards("dev_psych", dev_shards), dev_by_id),
        "skeptic": _load_panel_files(reviewer_shards("dev_skeptic", dev_shards), dev_by_id),
    }

    dev_vec_p: list[int] = []
    dev_vec_s: list[int] = []
    dev_consensus_records: list[AnnotationRecord] = []
    hard_negative_pairs: set[tuple[str, str]] = set()
    dev_pos_count = 0
    dev_hard_neg_pairs = 0

    for p in dev_passages:
        if p.passage_id not in dev_cand_ids:
            continue
        for sid in SKILLS:
            key = (p.passage_id, sid)
            vp = 1 if key in dev_personas["psychometrician"] else 0
            vs = 1 if key in dev_personas["skeptic"] else 0
            dev_vec_p.append(vp)
            dev_vec_s.append(vs)

            # High-precision dev positive: either both agree (2/2), OR Psychometrician gave grade 2
            # High-precision dev hard negative: BOTH agree label==0 (0/2) inside retrieval pool!
            if vp == 1 and vs == 1:
                is_pos = 1
                voters = [dev_personas["psychometrician"][key], dev_personas["skeptic"][key]]
                expl = (
                    "explicit"
                    if any(v["evidence_explicitness"] == "explicit" for v in voters)
                    else "implicit"
                )
                grade = 2 if any(v["relevance_grade"] == 2 for v in voters) else 1
                rationale = "[dev panel 2/2] " + voters[0]["rationale"]
                dev_pos_count += 1
            elif (
                vp == 1 and vs == 0 and dev_personas["psychometrician"][key]["relevance_grade"] == 2
            ):
                # Strong implicit behavioral evidence caught by I/O psychometrician
                is_pos = 1
                v = dev_personas["psychometrician"][key]
                expl = v["evidence_explicitness"]
                grade = 1
                rationale = "[dev panel psych-g2] " + v["rationale"]
                dev_pos_count += 1
            elif vp == 0 and vs == 1 and dev_personas["skeptic"][key]["relevance_grade"] == 2:
                is_pos = 1
                v = dev_personas["skeptic"][key]
                expl = v["evidence_explicitness"]
                grade = 1
                rationale = "[dev panel skeptic-g2] " + v["rationale"]
                dev_pos_count += 1
            elif vp == 0 and vs == 0:
                is_pos = 0
                expl = "none"
                grade = 0
                rationale = "[dev panel 0/2 VERIFIED HARD NEGATIVE]"
                hard_negative_pairs.add(key)
                dev_hard_neg_pairs += 1
            else:
                # Ambiguous 1/2 grade-1 disagreement on dev -> exclude from positive/hard-neg noise
                continue
            dev_consensus_records.append(
                AnnotationRecord(
                    annotation_id=f"panel_dev_{p.passage_id}_{sid}",
                    passage_id=p.passage_id,
                    resume_id=p.resume_id,
                    skill_id=sid,
                    label=is_pos,  # type: ignore[arg-type]
                    evidence_explicitness=expl,  # type: ignore[arg-type]
                    relevance_grade=grade,  # type: ignore[arg-type]
                    label_source="silver_weak",  # Strictly separated from human_gold!
                    annotator_id="llm_panel_consensus_v1",
                    rationale=rationale,
                    created_at=now_iso,
                )
            )

    dev_kappa = rounded_kappa(float(cohen_kappa_score(dev_vec_p, dev_vec_s)))

    # Zero leakage assertions before saving!
    assert {r.resume_id for r in dev_consensus_records}.issubset(dev_rids)
    assert {r.resume_id for r in test_consensus_records}.issubset(test_rids)
    assert not (
        {r.resume_id for r in dev_consensus_records} & {r.resume_id for r in test_consensus_records}
    )
    assert all(
        r.label_source == "silver_weak" for r in [*dev_consensus_records, *test_consensus_records]
    )

    # Save strictly separated files (NEVER touch human_gold_annotations.csv!)
    results_dir.mkdir(parents=True, exist_ok=True)
    all_consensus = [*dev_consensus_records, *test_consensus_records]
    save_annotations_csv(all_consensus, ann_dir / "llm_panel_silver_consensus.csv")
    save_annotations_csv(test_consensus_records, ann_dir / "llm_panel_silver_test.csv")
    save_annotations_csv(dev_consensus_records, ann_dir / "llm_panel_silver_dev.csv")

    # Export hard-negative passage IDs for v2 contrastive fine-tuning
    (ann_dir / "llm_panel_dev_hard_negatives.json").write_text(
        json.dumps(
            {
                "generated_at": now_iso,
                "split": "dev_only",
                "hard_negative_pairs": sorted(hard_negative_pairs),
                "hard_negative_pairs_count": dev_hard_neg_pairs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Export Human Priority Review Queue (disagreements on held-out test set for Annotation Studio)
    queue_path = ann_dir / "human_priority_review_queue.csv"
    with queue_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = [
            "passage_id",
            "resume_id",
            "section",
            "skill_id",
            "panel_pos_votes",
            "proposed_label",
            "text",
            "panel_rationales",
            "human_gold_label",
            "human_explicitness",
            "human_annotator_id",
            "human_notes",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in disagreement_rows:
            writer.writerow(row)

    agreement_report = {
        "generated_at": now_iso,
        "label_source": "silver_weak",
        "provenance_warning": (
            "Multi-agent LLM semantic panel consensus (`llm_panel_consensus_v1`). "
            "Strictly separated from human psychologist validation (`human_gold_annotations.csv`)."
        ),
        "heldout_test_panel": {
            "num_resumes": len(test_rids),
            "num_passages": len(test_passages),
            "num_pairs": test_stats["total_pairs"],
            "personas": persona_names,
            "fleiss_kappa_overall": fleiss_overall,
            "fleiss_kappa_by_skill": fleiss_by_skill,
            "pairwise_cohen_kappa": pairwise_kappa,
            **test_stats,
        },
        "dev_candidate_panel": {
            "num_resumes": len(dev_rids),
            "candidate_passages_reviewed": len(dev_cand_ids),
            "personas": ["psychometrician", "skeptic"],
            "cohen_kappa": dev_kappa,
            "verified_positive_pairs": dev_pos_count,
            "verified_hard_negative_pairs": dev_hard_neg_pairs,
            "unique_hard_negative_passages": len({pid for pid, _ in hard_negative_pairs}),
        },
        "human_review_queue_path": str(queue_path),
        "human_review_queue_items": len(disagreement_rows),
    }

    report_path = results_dir / "panel_agreement_report.json"
    report_path.write_text(
        json.dumps(agreement_report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(agreement_report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

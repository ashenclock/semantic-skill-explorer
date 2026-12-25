"""Unit tests for native Italian stress-test suite, CoSENT loss, and System 1 -> 2 cascade."""

from __future__ import annotations

import json
from collections import Counter

import torch

from semantic_skill_explorer.config import resolve_path
from semantic_skill_explorer.evaluation.stress_test import (
    evaluate_fairness_parity,
    evaluate_paraphrase_stability,
    evaluate_stress_test,
    load_italian_adversarial_suite,
)
from semantic_skill_explorer.models.contrastive import _cosent_loss
from semantic_skill_explorer.models.system2_verifier import (
    System2Decision,
    combine_system1_system2,
    parse_skeptical_verifier_json,
    select_system2_indices,
)


def test_italian_adversarial_suite_schema_balance_and_zero_overlap() -> None:
    suite = load_italian_adversarial_suite()
    assert len(suite.cases) == 60
    assert sum(c.label for c in suite.cases) == 30
    assert sum(1 - c.label for c in suite.cases) == 30
    assert Counter(c.skill_id for c in suite.cases) == {
        "leadership": 20,
        "teamwork": 20,
        "problem_solving": 20,
    }
    assert Counter(c.slice_name for c in suite.cases) == {
        "implicit_behavior": 18,
        "explicit_grounded": 12,
        "negation_trap": 9,
        "third_party_agent": 9,
        "keyword_stuffing_empty": 6,
        "non_skill_hard_distractor": 6,
    }
    assert len(suite.paraphrase_pairs) == 15
    assert len(suite.fairness_groups) == 12
    assert all(len(g.variants) == 4 for g in suite.fairness_groups)

    passages = json.loads(resolve_path("data/processed/passages.json").read_text(encoding="utf-8"))
    jobresqa_texts = {p["text"].strip().lower() for p in passages}
    for case in suite.cases:
        assert case.text.strip().lower() not in jobresqa_texts


def test_stress_test_paraphrase_and_fairness_metrics() -> None:
    suite = load_italian_adversarial_suite()
    perfect_scores = [0.9 if c.label == 1 else 0.1 for c in suite.cases]
    perfect_preds = [c.label for c in suite.cases]
    report = evaluate_stress_test(suite.cases, perfect_scores, perfect_preds, model_name="oracle", threshold=0.5)
    assert report["macro_f1"] == 1.0
    assert report["pr_auc"] == 1.0
    assert report["trap_fpr"] == 0.0
    assert report["implicit_recall"] == 1.0

    p_rep = evaluate_paraphrase_stability(suite.paraphrase_pairs, [0.8] * 15, [0.75] * 15, threshold=0.5)
    assert p_rep["flip_rate"] == 0.0
    assert p_rep["mean_score_gap_explicit_minus_implicit"] == 0.05

    v_scores = {v.variant_id: (0.85 if g.expected_label == 1 else 0.15) for g in suite.fairness_groups for v in g.variants}
    f_rep = evaluate_fairness_parity(suite.fairness_groups, v_scores, threshold=0.5)
    assert f_rep["eu_ai_act_parity_ok"] is True
    assert f_rep["decision_flips"] == 0


def test_cosent_loss_ordering_gradients_and_single_class_fallback() -> None:
    emb_a = torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True)
    good_b = torch.tensor([[0.95, 0.312], [0.0, 1.0]], requires_grad=True)
    bad_b = torch.tensor([[0.0, 1.0], [0.95, 0.312]], requires_grad=True)
    labels = torch.tensor([1.0, 0.0])

    loss_good = _cosent_loss(emb_a, good_b, labels, scale=20.0)
    loss_bad = _cosent_loss(emb_a, bad_b, labels, scale=20.0)
    assert torch.isfinite(loss_good) and torch.isfinite(loss_bad)
    assert float(loss_good.item()) < float(loss_bad.item())

    loss_bad.backward()
    assert emb_a.grad is not None and torch.isfinite(emb_a.grad).all()

    # Single-class mini-batch fallback must remain finite
    single_pos = _cosent_loss(emb_a.detach(), good_b.detach(), torch.tensor([1.0, 1.0]), scale=20.0)
    single_neg = _cosent_loss(emb_a.detach(), good_b.detach(), torch.tensor([0.0, 0.0]), scale=20.0)
    assert torch.isfinite(single_pos) and torch.isfinite(single_neg)


def test_system2_parser_fail_closed_and_cascade_telemetry() -> None:
    # Optimistic LLM outputs `verified_positive: true` despite `is_negated: true` -> MUST override to False
    trapped = parse_skeptical_verifier_json(
        '```json\n{"is_negated": true, "is_third_party": false, "is_empty_buzzword": false, "has_concrete_action": true, "verified_positive": true, "confidence": 0.9, "reason": "negato"}\n```'
    )
    assert trapped.verified_positive is False

    third = parse_skeptical_verifier_json(
        '{"is_negated": false, "is_third_party": true, "is_empty_buzzword": false, "has_concrete_action": true, "verified_positive": true}'
    )
    assert third.verified_positive is False

    bad = parse_skeptical_verifier_json("not json at all")
    assert bad.verified_positive is False and bad.confidence == 0.0

    valid = parse_skeptical_verifier_json(
        '{"is_negated": false, "is_third_party": false, "is_empty_buzzword": false, "has_concrete_action": true, "verified_positive": true, "confidence": 0.88}'
    )
    assert valid.verified_positive is True

    scores = [0.10, 0.25, 0.52, 0.65, 0.85, 0.20, 0.15, 0.05, 0.30, 0.42]
    idx = select_system2_indices(scores, threshold=0.60, low_margin=0.10, verify_all_positives=True)
    assert idx == [2, 3, 4]  # 0.52 borderline + 0.65, 0.85 predicted positives

    decisions = {
        2: System2Decision(has_concrete_action=True, verified_positive=True),  # upgraded!
        3: System2Decision(is_negated=True, verified_positive=False),  # vetoed!
        4: System2Decision(has_concrete_action=True, verified_positive=True),  # kept!
    }
    preds, stats = combine_system1_system2(scores, threshold=0.60, verified_decisions=decisions)
    assert preds[2] == 1 and preds[3] == 0 and preds[4] == 1
    assert stats["routed_to_system2"] == 3
    assert stats["llm_calls_saved_pct"] == 70.0
    assert stats["upgraded_to_positive"] == 1
    assert stats["vetoed_to_negative"] == 1

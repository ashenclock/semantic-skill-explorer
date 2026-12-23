"""Unit tests for probabilistic score calibration, Zero-Shot NLI, and Gated Attention Pooling / MIL."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from semantic_skill_explorer.evaluation.calibration import (
    PerSkillCalibrator,
    ScoreCalibrator,
    compute_calibration_metrics,
    compute_ece,
    select_operating_points_on_dev,
)
from semantic_skill_explorer.models.gated_attention import (
    GatedAttentionPooling,
    train_mil_classifier,
)
from semantic_skill_explorer.models.lexical import ExactKeywordMatcher
from semantic_skill_explorer.models.zero_shot_nli import (
    ZeroShotNLIRetriever,
    format_italian_nli_hypothesis,
    resolve_entailment_contradiction_indices,
)
from semantic_skill_explorer.schemas import BehavioralIndicator, PassageRecord, SkillDefinition


def _sample_skill() -> SkillDefinition:
    return SkillDefinition(
        skill_id="leadership",
        esco_uri="http://data.europa.eu/esco/skill/75d8e5d9-bef3-418b-9011-01bff9f27207",
        preferred_label_it="dirigere gli altri",
        preferred_label_en="lead others",
        esco_description_it="Guidare e coordinare persone verso un obiettivo comune.",
        synonyms_it=["leadership", "gestione del team"],
        psychological_construct="Leadership",
        custom_psychological_definition_it="Coordinamento e guida operativa di un team.",
        behavioral_indicators=[
            BehavioralIndicator(
                indicator_id="lead_1",
                label="Coordinamento team",
                description="Coordina risorse e attività",
                cue_phrases_it=["coordinato un team"],
                evidence_type="implicit",
            )
        ],
    )


def test_platt_and_isotonic_calibrators_and_metrics() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 80 + [1] * 20, dtype=int)
    raw = np.concatenate([rng.normal(0.15, 0.12, size=80), rng.normal(0.75, 0.15, size=20)])

    for method in ("platt", "isotonic"):
        cal = ScoreCalibrator(method=method).fit(raw, y)  # type: ignore[arg-type]
        probs = cal.predict_proba(raw)
        assert probs.shape == raw.shape
        assert float(probs.min()) >= 0.0
        assert float(probs.max()) <= 1.0
        assert float(probs[y == 1].mean()) > float(probs[y == 0].mean())

        m = compute_calibration_metrics(y, probs, raw_scores=raw)
        assert m["pr_auc"] > 0.90
        assert m["brier_score"] < 0.12
        assert 0.0 <= m["ece"] <= 0.20


def test_per_skill_calibrator_and_operating_points_tradeoff() -> None:
    rng = np.random.default_rng(7)
    y_a = np.array([0] * 60 + [1] * 15, dtype=int)
    s_a = np.concatenate([rng.normal(1.0, 0.8, 60), rng.normal(5.0, 1.0, 15)])  # BM25-like scale
    y_b = np.array([0] * 60 + [1] * 15, dtype=int)
    s_b = np.concatenate([rng.normal(0.2, 0.1, 60), rng.normal(0.65, 0.1, 15)])  # cosine scale

    y = np.concatenate([y_a, y_b])
    s = np.concatenate([s_a, s_b])
    skills = ["leadership"] * 75 + ["teamwork"] * 75
    explicitness = ["none" if t == 0 else "implicit" for t in y]

    per_skill = PerSkillCalibrator(method="platt").fit(s, y, skills)
    probs = per_skill.predict_proba(s, skills)
    assert probs.shape == (150,)
    assert compute_ece(y, probs) < 0.15

    ops = select_operating_points_on_dev(
        dev_probs=probs,
        dev_y=y,
        eval_probs=probs,
        eval_y=y,
        eval_explicitness=explicitness,
    )
    assert set(ops.keys()) == {"balanced_f1", "high_recall_f2", "high_precision_f05"}
    assert ops["high_recall_f2"]["recall_pos"] >= ops["high_precision_f05"]["recall_pos"]  # type: ignore[operator]
    assert ops["high_recall_f2"]["threshold_prob"] <= ops["high_precision_f05"]["threshold_prob"]  # type: ignore[operator]
    assert ops["high_recall_f2"]["implicit_recall"] is not None


def test_gated_attention_pooling_respects_padding_mask() -> None:
    torch.manual_seed(0)
    pool = GatedAttentionPooling(hidden_size=16, attention_dim=8, dropout=0.0)
    x = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.long)

    pooled, weights = pool(x, attention_mask=mask)
    assert pooled.shape == (2, 16)
    assert weights.shape == (2, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert float(weights[0, 3:].detach().max()) < 1e-6
    assert float(weights[1, 2:].detach().max()) < 1e-6


def test_gated_attention_mil_classifier_learns_separable_bags_and_highlights_signal() -> None:
    rng = np.random.default_rng(42)
    signal_vec = np.array([2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    bags: list[np.ndarray] = []
    labels: list[int] = []
    for i in range(24):
        noise = rng.normal(0.0, 0.25, size=(6, 8)).astype(np.float32)
        if i % 2 == 0:
            noise[2] += signal_vec  # single key evidence passage inside the résumé
            labels.append(1)
        else:
            labels.append(0)
        bags.append(noise)

    model, summary = train_mil_classifier(
        train_bags=bags,
        train_labels=labels,
        attention_dim=16,
        dropout=0.0,
        learning_rate=2e-2,
        epochs=25,
        seed=42,
        preferred_device="cpu",
    )
    assert summary.epochs_completed == 25
    assert summary.loss_history[-1] < summary.loss_history[0]

    # Verify positive bag ranks higher than negative bag and attention focuses on passage 2
    with torch.no_grad():
        pos_logit, pos_attn = model(torch.tensor(bags[0], dtype=torch.float32))
        neg_logit, _ = model(torch.tensor(bags[1], dtype=torch.float32))
    assert float(pos_logit) > float(neg_logit)
    assert int(torch.argmax(pos_attn).item()) == 2
    assert pytest.approx(float(pos_attn.sum().item()), abs=1e-5) == 1.0


def test_zero_shot_nli_hypothesis_label_resolution_and_prefilter(monkeypatch: pytest.MonkeyPatch) -> None:
    skill = _sample_skill()
    h_label = format_italian_nli_hypothesis(skill, query_mode="labels")
    h_syns = format_italian_nli_hypothesis(skill, query_mode="labels_synonyms")
    h_full = format_italian_nli_hypothesis(skill, query_mode="full_indicators")
    assert "dirigere gli altri" in h_label
    assert "leadership" in h_syns
    assert "Coordinamento" in h_full

    ent, con = resolve_entailment_contradiction_indices({0: "entailment", 1: "neutral", 2: "contradiction"})
    assert (ent, con) == (0, 2)
    ent2, con2 = resolve_entailment_contradiction_indices({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"})
    assert (ent2, con2) == (2, 0)

    passages = [
        PassageRecord(
            passage_id="p1",
            resume_id="r1",
            group_id="g1",
            section="ESPERIENZA",
            passage_index=0,
            text="Ho guidato e coordinato un team di cinque ingegneri.",
            normalized_text="ho guidato e coordinato un team di cinque ingegneri",
            char_start=0,
            char_end=51,
            word_count=9,
        ),
        PassageRecord(
            passage_id="p2",
            resume_id="r1",
            group_id="g1",
            section="ISTRUZIONE",
            passage_index=1,
            text="Diploma di maturità scientifica.",
            normalized_text="diploma di maturita scientifica",
            char_start=52,
            char_end=84,
            word_count=4,
        ),
    ]

    prefilter = ExactKeywordMatcher().fit(passages)
    nli = ZeroShotNLIRetriever(candidate_prefilter=prefilter, prefilter_top_n=1).fit(passages)

    def _fake_score(premises: list[str], hypothesis: str) -> np.ndarray:
        assert len(premises) == 1
        return np.array([0.92 if "coordinato" in premises[0] else 0.08], dtype=np.float32)

    monkeypatch.setattr(nli, "score_premises_against_hypothesis", _fake_score)
    preds = nli.predict_skill(passages, skill, threshold=0.5)
    assert preds[0].passage_id == "p1"
    assert preds[0].predicted_label == 1
    assert preds[0].score == pytest.approx(0.92, abs=1e-4)
    assert preds[1].score == 0.0

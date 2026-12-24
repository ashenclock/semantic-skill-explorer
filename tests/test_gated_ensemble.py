"""Unit tests for context-gated multi-retriever score fusion & dual-backbone embedding concat."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from semantic_skill_explorer.models.gated_ensemble import (
    PerSkillGatedFusion,
    concat_normalized_embeddings,
    extract_section_features,
    fit_gated_score_fusion,
    predict_gated_score_fusion,
)
from semantic_skill_explorer.schemas import PassageRecord


def test_gated_score_fusion_learns_signal_over_noise() -> None:
    rng = np.random.default_rng(42)
    n = 300
    y = rng.integers(0, 2, size=n).astype(np.float32)
    strong_signal = y * 2.0 + rng.normal(0.0, 0.5, size=n)
    weak_signal = y * 0.6 + rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.5, size=n)
    scores = np.column_stack([noise, strong_signal, weak_signal]).astype(np.float32)
    ctx = np.column_stack([y * 0.3 + rng.normal(0.0, 0.5, size=n), rng.normal(0.0, 1.0, size=n)]).astype(np.float32)

    state = fit_gated_score_fusion(
        scores[:200],
        y[:200],
        ["noise_model", "strong_model", "weak_model"],
        context_features=ctx[:200],
        epochs=200,
        seed=42,
    )
    probs, gates = predict_gated_score_fusion(state, scores[200:], context_features=ctx[200:])

    assert probs.shape == (100,)
    assert gates.shape == (100, 3)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(gates.sum(axis=1), 1.0, atol=1e-5)

    # Strong model must strictly beat pure noise in mean gate weight and fused PR-AUC
    assert state.mean_gate_weights["strong_model"] > state.mean_gate_weights["noise_model"]
    ap_fused = average_precision_score(y[200:], probs)
    ap_noise = average_precision_score(y[200:], scores[200:, 0])
    assert ap_fused > ap_noise + 0.30


def test_per_skill_gated_fusion_and_section_features() -> None:
    passages = [
        PassageRecord(
            passage_id=f"p{i}",
            resume_id="r1",
            group_id="g1",
            section=sec,
            passage_index=i,
            text="testo di esempio",
            normalized_text="testo di esempio",
            char_start=0,
            char_end=16,
            word_count=3,
        )
        for i, sec in enumerate(["ESPERIENZA", "COMPETENZE", "ISTRUZIONE", "CONTATTI"])
    ]
    sec_feats = extract_section_features(passages)
    assert sec_feats.shape == (4, 4)
    assert np.allclose(sec_feats, np.eye(4, dtype=np.float32))

    rng = np.random.default_rng(7)
    n = 60
    s_mat = rng.normal(0.0, 1.0, size=(n, 2)).astype(np.float32)
    y = (s_mat[:, 0] + 0.5 * s_mat[:, 1] > 0.2).astype(np.float32)
    skills = ["leadership"] * 30 + ["teamwork"] * 30
    ctx = np.tile(sec_feats, (15, 1))

    model = PerSkillGatedFusion(["bm25", "dense"], epochs=120, seed=7).fit(
        s_mat, y, skills, context_features=ctx
    )
    probs, gates = model.predict_proba(s_mat, skills, context_features=ctx)
    assert probs.shape == (n,)
    assert gates.shape == (n, 2)
    summary = model.gate_weights_summary()
    assert set(summary["by_skill"].keys()) == {"leadership", "teamwork"}
    assert "sec_experience_or_projects" in summary["section_weights_by_skill"]["leadership"]


def test_concat_normalized_embeddings_contract() -> None:
    a = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    b = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32)
    out = concat_normalized_embeddings([a, b])
    assert out.shape == (2, 5)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="Row mismatch"):
        concat_normalized_embeddings([a, b[:1]])

"""Context-gated multi-retriever score fusion ensemble & dual-backbone Gated Attention MIL.

Provides two low-resource, strictly leakage-free neural aggregation architectures tailored for
80-CV development splits:
1. `GatedScoreFusion` / `PerSkillGatedFusion`:
   Learns soft input-dependent Mixture-of-Experts gates `g(x) = softmax(W_g x + b_g)` conditioned
   on standardized base-retriever scores + structural CV section indicators, combining lexical
   (BM25, TF-IDF) and dense (SBERT-IT, Multilingual MiniLM, Apple MLX E5) evidence signals into
   calibrated passage-level probabilities.
2. `build_dual_backbone_bags`:
   Concatenates L2-normalized passage embeddings across complementary pretrained backbones
   (e.g. Italian SBERT + Apple MLX Multilingual E5) for résumé-level `GatedAttentionMILClassifier`
   (Ilse et al., ICML 2018).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from semantic_skill_explorer.schemas import PassageRecord

SECTION_FEATURE_NAMES: tuple[str, ...] = (
    "sec_experience_or_projects",
    "sec_skills_or_summary",
    "sec_education_or_certs",
    "sec_other_or_contact",
)


def extract_section_features(passages: list[PassageRecord]) -> np.ndarray:
    """Encode passage structural section into a 4-dim float32 one-hot context matrix `[N, 4]`."""
    feats = np.zeros((len(passages), len(SECTION_FEATURE_NAMES)), dtype=np.float32)
    for i, p in enumerate(passages):
        sec = (p.section or "GENERALE").strip().upper()
        if sec in ("ESPERIENZA", "PROGETTI", "VOLONTARIATO"):
            feats[i, 0] = 1.0
        elif sec in ("COMPETENZE", "SINTESI"):
            feats[i, 1] = 1.0
        elif sec in ("ISTRUZIONE", "CERTIFICAZIONI", "PUBBLICAZIONI"):
            feats[i, 2] = 1.0
        else:
            feats[i, 3] = 1.0
    return feats


class GatedScoreFusion(nn.Module):
    """Differentiable context-gated Mixture-of-Experts fusion over M standardized retriever scores."""

    def __init__(self, num_models: int, num_context_features: int = 0) -> None:
        super().__init__()
        if num_models < 2:
            raise ValueError(f"GatedScoreFusion requires >= 2 base models, got {num_models}.")
        self.num_models = num_models
        self.num_context_features = num_context_features
        in_dim = num_models + num_context_features

        # Gate network decides per-passage which base retriever(s) to trust
        self.gate_linear = nn.Linear(in_dim, num_models)
        # Positive-initialized linear scaling per model (avoids sign inversion at init)
        self.score_scale = nn.Parameter(torch.ones(num_models, dtype=torch.float32))
        self.context_linear = nn.Linear(num_context_features, 1, bias=False) if num_context_features > 0 else None
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(
        self,
        std_scores: torch.Tensor,
        context_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits [N], gate_weights [N, M])` where gate weights sum to 1 along dim=-1."""
        if self.num_context_features > 0:
            if context_features is None:
                context_features = torch.zeros(
                    (std_scores.shape[0], self.num_context_features),
                    dtype=std_scores.dtype,
                    device=std_scores.device,
                )
            gate_in = torch.cat([std_scores, context_features], dim=-1)
        else:
            gate_in = std_scores

        gates = F.softmax(self.gate_linear(gate_in), dim=-1)  # [N, M]
        weighted_scores = gates * (std_scores * F.softplus(self.score_scale))
        logits = torch.sum(weighted_scores, dim=-1) + self.bias
        if self.context_linear is not None and context_features is not None:
            logits = logits + self.context_linear(context_features).squeeze(-1)
        return logits, gates


@dataclass
class GatedFusionModelState:
    model_names: list[str]
    num_context_features: int
    score_mean: np.ndarray
    score_std: np.ndarray
    module: GatedScoreFusion
    loss_history: list[float] = field(default_factory=list)
    mean_gate_weights: dict[str, float] = field(default_factory=dict)
    section_weights: dict[str, float] = field(default_factory=dict)


def fit_gated_score_fusion(
    scores_matrix: np.ndarray,
    y_true: np.ndarray,
    model_names: list[str],
    context_features: np.ndarray | None = None,
    *,
    epochs: int = 250,
    learning_rate: float = 0.05,
    weight_decay: float = 0.05,
    seed: int = 42,
) -> GatedFusionModelState:
    """Fit `GatedScoreFusion` strictly on development/calibration folds (CPU deterministic)."""
    s_raw = np.asarray(scores_matrix, dtype=np.float32)
    y_raw = np.asarray(y_true, dtype=np.float32).reshape(-1)
    if s_raw.ndim != 2 or s_raw.shape[0] != y_raw.shape[0] or s_raw.shape[1] != len(model_names):
        raise ValueError("Invalid shapes for fit_gated_score_fusion.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    mean = s_raw.mean(axis=0, keepdims=True)
    std = np.maximum(s_raw.std(axis=0, keepdims=True), 1e-6)
    s_std = (s_raw - mean) / std

    ctx_np: np.ndarray | None = None
    num_ctx = 0
    if context_features is not None:
        ctx_np = np.asarray(context_features, dtype=np.float32)
        if ctx_np.ndim != 2 or ctx_np.shape[0] != s_raw.shape[0]:
            raise ValueError("context_features row count must match scores_matrix.")
        num_ctx = int(ctx_np.shape[1])

    module = GatedScoreFusion(num_models=len(model_names), num_context_features=num_ctx)
    s_t = torch.tensor(s_std, dtype=torch.float32)
    y_t = torch.tensor(y_raw, dtype=torch.float32)
    ctx_t = torch.tensor(ctx_np, dtype=torch.float32) if ctx_np is not None else None

    pos = float(np.sum(y_raw == 1.0))
    neg = float(np.sum(y_raw == 0.0))
    pos_weight = torch.tensor([min(8.0, max(1.0, neg / max(1.0, pos)))], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(module.parameters(), lr=learning_rate, weight_decay=weight_decay)

    loss_history: list[float] = []
    module.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits, gates = module(s_t, ctx_t)
        # Small entropy regularizer keeps gates from collapsing onto a single model on tiny splits
        gate_ent = -torch.sum(gates * torch.log(torch.clamp(gates, min=1e-7)), dim=-1).mean()
        loss = criterion(logits, y_t) - 0.01 * gate_ent
        loss.backward()
        optimizer.step()
        loss_history.append(round(float(loss.item()), 6))

    module.eval()
    with torch.no_grad():
        _, final_gates = module(s_t, ctx_t)
    mean_g = final_gates.mean(dim=0).numpy()
    mean_gate_map = {m: round(float(w), 4) for m, w in zip(model_names, mean_g, strict=True)}
    sec_map: dict[str, float] = {}
    if module.context_linear is not None and num_ctx == len(SECTION_FEATURE_NAMES):
        w_sec = module.context_linear.weight.detach().squeeze(0).numpy()
        sec_map = {n: round(float(v), 4) for n, v in zip(SECTION_FEATURE_NAMES, w_sec, strict=True)}

    return GatedFusionModelState(
        model_names=list(model_names),
        num_context_features=num_ctx,
        score_mean=mean,
        score_std=std,
        module=module,
        loss_history=loss_history,
        mean_gate_weights=mean_gate_map,
        section_weights=sec_map,
    )


def predict_gated_score_fusion(
    state: GatedFusionModelState,
    scores_matrix: np.ndarray,
    context_features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(probabilities [N], gate_weights [N, M])` using fitted scaler and gates."""
    s_raw = np.asarray(scores_matrix, dtype=np.float32)
    s_std = (s_raw - state.score_mean) / state.score_std
    s_t = torch.tensor(s_std, dtype=torch.float32)
    ctx_t = (
        torch.tensor(np.asarray(context_features, dtype=np.float32), dtype=torch.float32)
        if context_features is not None and state.num_context_features > 0
        else None
    )
    state.module.eval()
    with torch.no_grad():
        logits, gates = state.module(s_t, ctx_t)
        probs = torch.sigmoid(logits).numpy()
        gate_arr = gates.numpy()
    return np.clip(probs.astype(np.float64), 0.0, 1.0), gate_arr.astype(np.float64)


class PerSkillGatedFusion:
    """Fits one context-gated fusion ensemble per ESCO skill strictly on dev/calibration folds."""

    def __init__(
        self,
        model_names: list[str],
        epochs: int = 250,
        learning_rate: float = 0.05,
        weight_decay: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.model_names = list(model_names)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed
        self.states: dict[str, GatedFusionModelState] = {}
        self.fallback_state: GatedFusionModelState | None = None

    def fit(
        self,
        scores_matrix: np.ndarray,
        y_true: np.ndarray,
        skill_ids: list[str],
        context_features: np.ndarray | None = None,
    ) -> PerSkillGatedFusion:
        s = np.asarray(scores_matrix, dtype=np.float32)
        y = np.asarray(y_true, dtype=np.float32)
        if not (s.shape[0] == y.size == len(skill_ids)):
            raise ValueError("scores_matrix, y_true, and skill_ids must have matching lengths.")

        self.fallback_state = fit_gated_score_fusion(
            s,
            y,
            self.model_names,
            context_features=context_features,
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            seed=self.seed,
        )
        self.states = {}
        for sid in sorted(set(skill_ids)):
            mask = np.array([item == sid for item in skill_ids], dtype=bool)
            sub_y = y[mask]
            if np.unique(sub_y).size < 2:
                self.states[sid] = self.fallback_state
                continue
            sub_ctx = context_features[mask] if context_features is not None else None
            self.states[sid] = fit_gated_score_fusion(
                s[mask],
                sub_y,
                self.model_names,
                context_features=sub_ctx,
                epochs=self.epochs,
                learning_rate=self.learning_rate,
                weight_decay=self.weight_decay,
                seed=self.seed,
            )
        return self

    def predict_proba(
        self,
        scores_matrix: np.ndarray,
        skill_ids: list[str],
        context_features: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.fallback_state is None:
            raise RuntimeError("PerSkillGatedFusion must be fitted before predict_proba().")
        s = np.asarray(scores_matrix, dtype=np.float32)
        probs = np.zeros((s.shape[0],), dtype=np.float64)
        gates = np.zeros((s.shape[0], len(self.model_names)), dtype=np.float64)
        for sid in sorted(set(skill_ids)):
            mask = np.array([item == sid for item in skill_ids], dtype=bool)
            state = self.states.get(sid, self.fallback_state)
            sub_ctx = context_features[mask] if context_features is not None else None
            p_sub, g_sub = predict_gated_score_fusion(state, s[mask], context_features=sub_ctx)
            probs[mask] = p_sub
            gates[mask] = g_sub
        return probs, gates

    def gate_weights_summary(self) -> dict[str, Any]:
        return {
            "overall": self.fallback_state.mean_gate_weights if self.fallback_state else {},
            "by_skill": {sid: st.mean_gate_weights for sid, st in self.states.items()},
            "section_weights_by_skill": {
                sid: st.section_weights for sid, st in self.states.items() if st.section_weights
            },
        }


def concat_normalized_embeddings(matrices: list[np.ndarray]) -> np.ndarray:
    """Concatenate and L2-normalize multiple aligned passage embedding matrices `[N, D_i]`."""
    if not matrices:
        raise ValueError("Need at least one embedding matrix.")
    n_rows = matrices[0].shape[0]
    normed: list[np.ndarray] = []
    for mat in matrices:
        arr = np.asarray(mat, dtype=np.float32)
        if arr.shape[0] != n_rows:
            raise ValueError(f"Row mismatch in concat_normalized_embeddings: {arr.shape[0]} vs {n_rows}")
        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        normed.append(arr / norms)
    combined = np.concatenate(normed, axis=1)
    comb_norms = np.maximum(np.linalg.norm(combined, axis=1, keepdims=True), 1e-12)
    return (combined / comb_norms).astype(np.float32, copy=False)

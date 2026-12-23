"""Gated Attention Pooling (Ilse et al., ICML 2018) for token-level pooling & E2E résumé MIL.

Supports two complementary end-to-end research architectures:
1. `GatedAttentionPooling`: Drop-in token-level pooling head replacing uniform mean pooling so
   behavioral action verbs receive higher attention weight than résumé boilerplate/placeholders.
2. `GatedAttentionMILClassifier`: End-to-end Multiple Instance Learning (MIL) classifier over
   variable-length bags of résumé passage embeddings `[M, D]`, outputting both a résumé-level
   evidence probability and interpretable per-passage attention weights `a_m` summing to 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from semantic_skill_explorer.models.hardware import detect_hardware


class GatedAttentionPooling(nn.Module):
    """Masked Gated Attention Pooling (Ilse et al., ICML 2018): a_i = softmax(w^T (tanh(Vh_i) * sigm(Uh_i)))."""

    def __init__(self, hidden_size: int, attention_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.attention_v = nn.Linear(hidden_size, attention_dim)
        self.attention_u = nn.Linear(hidden_size, attention_dim)
        self.dropout = nn.Dropout(dropout)
        self.attention_w = nn.Linear(attention_dim, 1, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool `[B, L, D]` -> `([B, D], [B, L])` attention weights."""
        if hidden_states.ndim == 2:
            hidden_states = hidden_states.unsqueeze(0)
            squeeze_batch = True
        else:
            squeeze_batch = False

        gated = torch.tanh(self.attention_v(hidden_states)) * torch.sigmoid(
            self.attention_u(hidden_states)
        )
        scores = self.attention_w(self.dropout(gated)).squeeze(-1)  # [B, L]

        if attention_mask is not None:
            mask = attention_mask.to(dtype=torch.bool, device=scores.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            scores = scores.masked_fill(~mask, -1e9)

        weights = F.softmax(scores, dim=-1)  # [B, L]
        pooled = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)  # [B, D]
        if squeeze_batch:
            return pooled.squeeze(0), weights.squeeze(0)
        return pooled, weights


class GatedAttentionMILClassifier(nn.Module):
    """End-to-end résumé-level MIL classifier with interpretable per-passage attention weights.

    Designed for low-resource regimes (80 dev résumés): lightweight gated attention + linear head
    over frozen or partially fine-tuned passage embeddings to avoid overfitting while remaining
    100% differentiable end-to-end when combined with a bi-encoder backbone.
    """

    def __init__(
        self,
        embedding_dim: int,
        attention_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.pool = GatedAttentionPooling(
            hidden_size=embedding_dim,
            attention_dim=attention_dim,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(
        self,
        bag_embeddings: torch.Tensor,
        bag_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on `[M, D]` or `[B, M, D]` passage embeddings -> `(logits, passage_weights)`."""
        pooled, weights = self.pool(bag_embeddings, attention_mask=bag_mask)
        logits = self.classifier(self.dropout(pooled)).squeeze(-1)
        return logits, weights


@dataclass
class MILTrainResult:
    device: str
    epochs_completed: int
    loss_history: list[float]
    elapsed_seconds: float
    train_bags: int
    pos_bags: int


def train_mil_classifier(
    train_bags: list[np.ndarray],
    train_labels: list[int],
    attention_dim: int = 64,
    dropout: float = 0.25,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-2,
    epochs: int = 15,
    seed: int = 42,
    preferred_device: str = "auto",
) -> tuple[GatedAttentionMILClassifier, MILTrainResult]:
    """Train a lightweight résumé-level GatedAttentionMILClassifier on precomputed passage bags."""
    if not train_bags or len(train_bags) != len(train_labels):
        raise ValueError("train_bags and train_labels must be non-empty and equal length.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    hw = detect_hardware(preferred_device)
    device = hw.selected_torch_device
    emb_dim = int(train_bags[0].shape[-1])

    model = GatedAttentionMILClassifier(
        embedding_dim=emb_dim,
        attention_dim=attention_dim,
        dropout=dropout,
    ).to(device)

    pos_count = sum(1 for y in train_labels if int(y) == 1)
    neg_count = len(train_labels) - pos_count
    pos_weight = torch.tensor([max(1.0, neg_count / max(1, pos_count))], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    rng = np.random.default_rng(seed)
    loss_history: list[float] = []
    start = perf_counter()
    model.train()

    for _ in range(epochs):
        order = rng.permutation(len(train_bags))
        epoch_losses: list[float] = []
        for idx in order:
            bag = torch.tensor(train_bags[int(idx)], dtype=torch.float32, device=device)
            if bag.ndim == 1:
                bag = bag.unsqueeze(0)
            target = torch.tensor(float(train_labels[int(idx)]), dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            logit, _ = model(bag)
            loss = criterion(logit.reshape(1), target.reshape(1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        loss_history.append(round(float(np.mean(epoch_losses)), 6))

    model.eval()
    result = MILTrainResult(
        device=device,
        epochs_completed=epochs,
        loss_history=loss_history,
        elapsed_seconds=round(perf_counter() - start, 4),
        train_bags=len(train_bags),
        pos_bags=pos_count,
    )
    return model, result

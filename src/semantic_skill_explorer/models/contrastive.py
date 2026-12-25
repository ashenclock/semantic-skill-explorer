"""Leakage-free verified-pair construction and PyTorch contrastive bi-encoder fine-tuning."""

from __future__ import annotations

import json
import random
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from semantic_skill_explorer.data.cache import passage_encoding_text
from semantic_skill_explorer.models.hardware import (
    detect_hardware,
    measure_compute,
    resolve_mixed_precision,
)
from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    PassageRecord,
    SkillDefinition,
    TrainingRunSummary,
)


class ContrastiveTrainConfig(BaseModel):
    """Configuration for hardware-aware contrastive bi-encoder fine-tuning."""

    base_model: str = "nickprock/sentence-bert-base-italian-xxl-uncased"
    output_dir: str = "models/checkpoints/finetuned_italian_biencoder"
    preferred_device: str = "auto"
    mixed_precision: str = "auto"
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 256
    gradient_checkpointing: bool = True
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 3
    early_stopping_patience: int = 2
    seed: int = 42
    max_steps: int | None = None
    margin: float = 0.25
    loss_type: Literal["cosine_margin", "cosent", "hybrid_cosent_margin"] = "cosine_margin"
    cosent_scale: float = 20.0
    query_mode: Literal["labels", "labels_synonyms", "full_indicators"] = "full_indicators"
    query_prefix: str = ""
    passage_prefix: str = ""
    local_files_only: bool = False


class VerifiedPair(BaseModel):
    """Single explicitly verified contrastive training/validation pair."""

    anchor_text: str
    candidate_text: str
    label: float
    skill_id: str
    resume_id: str
    pair_type: Literal["verified_positive", "verified_negative"]
    label_source: str
    passage_id: str = ""


def build_verified_contrastive_pairs(
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    annotations: list[AnnotationRecord],
    allowed_resume_ids: set[str],
    max_neg_per_pos: int = 2,
    seed: int = 42,
    query_mode: Literal["labels", "labels_synonyms", "full_indicators"] = "full_indicators",
    use_contextual_text: bool = False,
    hard_negative_pairs: set[tuple[str, str]] | None = None,
    hard_negative_ratio: float = 0.7,
    query_prefix: str = "",
    passage_prefix: str = "",
) -> list[VerifiedPair]:
    """Build contrastive pairs strictly from explicitly verified `label==1` and `label==0` records.

    Guarantees:
    - Unannotated `(passage, skill)` pairs are NEVER treated as negatives.
    - Every pair belongs strictly to `allowed_resume_ids` (zero held-out test leakage).
    - When `hard_negative_pairs` is provided, prioritizes verified hard negatives
      (passages retrieved near the top but explicitly confirmed `label==0`) mixed with
      other reviewed negatives.
    """
    passage_by_id = {p.passage_id: p for p in passages}
    skill_by_id = {s.skill_id: s for s in skills}
    rng = random.Random(seed)
    if not 0.0 <= hard_negative_ratio <= 1.0:
        raise ValueError("hard_negative_ratio must be between 0 and 1")
    hard_pairs = hard_negative_pairs or set()

    pos_by_skill: dict[str, list[AnnotationRecord]] = {}
    neg_by_skill: dict[str, list[AnnotationRecord]] = {}

    for ann in annotations:
        if ann.resume_id not in allowed_resume_ids:
            continue
        passage = passage_by_id.get(ann.passage_id)
        if passage is None or passage.resume_id not in allowed_resume_ids:
            continue
        if passage.resume_id != ann.resume_id:
            continue
        if ann.skill_id not in skill_by_id:
            continue

        if ann.label == 1:
            pos_by_skill.setdefault(ann.skill_id, []).append(ann)
        elif ann.label == 0:
            neg_by_skill.setdefault(ann.skill_id, []).append(ann)

    pairs: list[VerifiedPair] = []
    all_skill_ids = sorted(set(pos_by_skill.keys()) | set(neg_by_skill.keys()))

    for skill_id in all_skill_ids:
        skill = skill_by_id[skill_id]
        anchor = f"{query_prefix}{skill.query_text(mode=query_mode)}"
        pos_anns = sorted(pos_by_skill.get(skill_id, []), key=lambda a: a.annotation_id)
        neg_anns = sorted(neg_by_skill.get(skill_id, []), key=lambda a: a.annotation_id)

        for ann in pos_anns:
            passage = passage_by_id[ann.passage_id]
            pairs.append(
                VerifiedPair(
                    anchor_text=anchor,
                    candidate_text=f"{passage_prefix}{passage_encoding_text(passage, use_contextual=use_contextual_text)}",
                    label=1.0,
                    skill_id=skill_id,
                    resume_id=ann.resume_id,
                    pair_type="verified_positive",
                    label_source=ann.label_source,
                    passage_id=ann.passage_id,
                )
            )

        if neg_anns and max_neg_per_pos > 0:
            cap = max_neg_per_pos * len(pos_anns) if pos_anns else max_neg_per_pos
            if len(neg_anns) > cap:
                if hard_pairs:
                    hard_pool = [a for a in neg_anns if (a.passage_id, skill_id) in hard_pairs]
                    easy_pool = [a for a in neg_anns if (a.passage_id, skill_id) not in hard_pairs]
                    target_hard = round(cap * hard_negative_ratio)
                    hard_count = max(cap - len(easy_pool), min(len(hard_pool), target_hard))
                    selected_negs = [
                        *rng.sample(hard_pool, k=hard_count),
                        *rng.sample(easy_pool, k=cap - hard_count),
                    ]
                else:
                    selected_negs = rng.sample(neg_anns, k=cap)
            else:
                selected_negs = neg_anns

            for ann in selected_negs:
                passage = passage_by_id[ann.passage_id]
                pairs.append(
                    VerifiedPair(
                        anchor_text=anchor,
                        candidate_text=f"{passage_prefix}{passage_encoding_text(passage, use_contextual=use_contextual_text)}",
                        label=0.0,
                        skill_id=skill_id,
                        resume_id=ann.resume_id,
                        pair_type="verified_negative",
                        label_source=ann.label_source,
                        passage_id=ann.passage_id,
                    )
                )

    rng.shuffle(pairs)
    return pairs


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def _encode_batch(
    backbone: torch.nn.Module,
    tokenizer: AutoTokenizer,
    texts: list[str],
    max_seq_length: int,
    device: str,
) -> torch.Tensor:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    outputs = backbone(**enc)
    pooled = _mean_pool(outputs.last_hidden_state, enc["attention_mask"])
    return F.normalize(pooled, p=2, dim=-1)


def _cosine_contrastive_loss(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.25,
) -> torch.Tensor:
    """Pairwise cosine contrastive loss using ONLY verified labels (no false in-batch negatives)."""
    cos_sim = torch.sum(emb_a * emb_b, dim=-1)
    pos_term = labels * torch.pow(1.0 - cos_sim, 2)
    neg_term = (1.0 - labels) * torch.pow(torch.clamp(cos_sim - margin, min=0.0), 2)
    return 0.5 * torch.mean(pos_term + neg_term)


def _cosent_loss(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    labels: torch.Tensor,
    scale: float = 20.0,
    fallback_margin: float = 0.25,
) -> torch.Tensor:
    """Numerically stable CoSENT pairwise ranking loss over verified positives and negatives.

    Falls back cleanly to `_cosine_contrastive_loss` on single-class mini-batches so gradients
    always stay finite without introducing unverified in-batch negatives.
    """
    cos_sim = torch.sum(emb_a.float() * emb_b.float(), dim=-1)
    pos = cos_sim[labels >= 0.5]
    neg = cos_sim[labels < 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return _cosine_contrastive_loss(emb_a, emb_b, labels, margin=fallback_margin)
    diffs = scale * (neg.unsqueeze(1) - pos.unsqueeze(0)).reshape(-1)
    zero = torch.zeros(1, device=diffs.device, dtype=diffs.dtype)
    return torch.logsumexp(torch.cat([zero, diffs], dim=0), dim=0)


def _compute_contrastive_loss(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    labels: torch.Tensor,
    cfg: ContrastiveTrainConfig,
) -> torch.Tensor:
    if cfg.loss_type == "cosent":
        return _cosent_loss(emb_a, emb_b, labels, scale=cfg.cosent_scale, fallback_margin=cfg.margin)
    if cfg.loss_type == "hybrid_cosent_margin":
        return 0.5 * _cosent_loss(emb_a, emb_b, labels, scale=cfg.cosent_scale, fallback_margin=cfg.margin) + 0.5 * _cosine_contrastive_loss(emb_a, emb_b, labels, margin=cfg.margin)
    return _cosine_contrastive_loss(emb_a, emb_b, labels, margin=cfg.margin)


def _save_sentence_transformer_checkpoint(
    backbone: AutoModel,
    tokenizer: AutoTokenizer,
    output_dir: Path,
) -> None:
    """Save HF weights + tokenizer + SentenceTransformer mean-pooling metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    hidden_size = int(getattr(backbone.config, "hidden_size", 768))
    pooling_dir = output_dir / "1_Pooling"
    pooling_dir.mkdir(parents=True, exist_ok=True)
    pooling_cfg = {
        "word_embedding_dimension": hidden_size,
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": True,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
        "pooling_mode_weightedmean_tokens": False,
        "pooling_mode_lasttoken": False,
        "include_prompt": True,
    }
    (pooling_dir / "config.json").write_text(json.dumps(pooling_cfg, indent=2), encoding="utf-8")

    modules_cfg = [
        {
            "idx": 0,
            "name": "0",
            "path": "",
            "type": "sentence_transformers.models.Transformer",
        },
        {
            "idx": 1,
            "name": "1",
            "path": "1_Pooling",
            "type": "sentence_transformers.models.Pooling",
        },
    ]
    (output_dir / "modules.json").write_text(json.dumps(modules_cfg, indent=2), encoding="utf-8")


@torch.no_grad()
def _evaluate_pairs(
    backbone: AutoModel,
    tokenizer: AutoTokenizer,
    val_pairs: list[VerifiedPair],
    cfg: ContrastiveTrainConfig,
    device: str,
) -> tuple[float, float]:
    """Return `(val_loss, val_selection_metric)` where higher selection metric is better."""
    if not val_pairs:
        return 0.0, 0.0

    backbone.eval()
    losses: list[float] = []
    pos_sims: list[float] = []
    neg_sims: list[float] = []

    for start in range(0, len(val_pairs), cfg.batch_size):
        batch = val_pairs[start : start + cfg.batch_size]
        anchors = [p.anchor_text for p in batch]
        cands = [p.candidate_text for p in batch]
        labels = torch.tensor([p.label for p in batch], dtype=torch.float32, device=device)

        emb_a = _encode_batch(backbone, tokenizer, anchors, cfg.max_seq_length, device)
        emb_b = _encode_batch(backbone, tokenizer, cands, cfg.max_seq_length, device)
        loss = _compute_contrastive_loss(emb_a, emb_b, labels, cfg)
        losses.append(float(loss.item()))

        sims = torch.sum(emb_a * emb_b, dim=-1).detach().cpu().tolist()
        for sim_val, pair in zip(sims, batch, strict=True):
            if pair.label >= 0.5:
                pos_sims.append(float(sim_val))
            else:
                neg_sims.append(float(sim_val))

    mean_loss = float(np.mean(losses)) if losses else 0.0
    if pos_sims and neg_sims:
        # Cosine separation between verified positives and verified negatives
        val_metric = float(np.mean(pos_sims) - np.mean(neg_sims))
    else:
        val_metric = -mean_loss
    return mean_loss, val_metric


def train_contrastive_biencoder(
    train_pairs: list[VerifiedPair],
    val_pairs: list[VerifiedPair],
    cfg: ContrastiveTrainConfig,
    is_smoke_test: bool = False,
) -> TrainingRunSummary:
    """Fine-tune a bi-encoder with verified-pair contrastive loss across CUDA, MPS, or CPU."""
    run_id = f"contrastive_{uuid.uuid4().hex[:8]}"
    hw = detect_hardware(cfg.preferred_device)
    device = hw.selected_torch_device
    mp_mode = resolve_mixed_precision(device, cfg.mixed_precision)
    _set_seed(cfg.seed)

    if not train_pairs:
        return TrainingRunSummary(
            run_id=run_id,
            status="skipped",
            model_name=cfg.base_model,
            device=device,
            mixed_precision=mp_mode,
            seed=cfg.seed,
            train_pairs_count=0,
            val_pairs_count=len(val_pairs),
            batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            max_seq_length=cfg.max_seq_length,
            gradient_checkpointing=cfg.gradient_checkpointing,
            epochs_completed=0,
            steps_completed=0,
            elapsed_seconds=0.0,
            notes="Skipped: no explicitly verified training pairs available.",
        )

    output_dir = Path(cfg.output_dir)
    loss_history: list[float] = []
    val_metric_history: list[float] = []
    epochs_completed = 0
    steps_completed = 0
    saved_checkpoint: str | None = None

    with measure_compute(device) as stats:
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.base_model, local_files_only=cfg.local_files_only
        )
        backbone = AutoModel.from_pretrained(
            cfg.base_model, local_files_only=cfg.local_files_only
        )

        if cfg.gradient_checkpointing:
            if hasattr(backbone, "config") and hasattr(backbone.config, "use_cache"):
                backbone.config.use_cache = False
            if hasattr(backbone, "activation_checkpointing_enable"):
                try:
                    backbone.activation_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    backbone.activation_checkpointing_enable()
            elif hasattr(backbone, "gradient_checkpointing_enable"):
                try:
                    backbone.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    backbone.gradient_checkpointing_enable()

        backbone.to(device)

        grad_accum = max(1, cfg.gradient_accumulation_steps)
        batches_per_epoch = max(1, (len(train_pairs) + cfg.batch_size - 1) // cfg.batch_size)
        est_steps = max(1, (batches_per_epoch * cfg.epochs + grad_accum - 1) // grad_accum)
        total_steps = min(est_steps, cfg.max_steps) if cfg.max_steps is not None else est_steps
        warmup_steps = int(total_steps * cfg.warmup_ratio)

        optimizer = torch.optim.AdamW(
            backbone.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(total_steps, 1),
        )

        use_cuda_amp = device == "cuda" and mp_mode in ("bf16", "fp16")
        use_mps_amp = device == "mps" and mp_mode == "fp16"
        amp_dtype = torch.bfloat16 if mp_mode == "bf16" else torch.float16
        use_scaler = device == "cuda" and mp_mode == "fp16"
        scaler = torch.amp.GradScaler("cuda") if use_scaler else None

        rng = random.Random(cfg.seed)
        best_val_metric = float("-inf")
        patience_counter = 0
        reached_max_steps = False

        for epoch in range(1, cfg.epochs + 1):
            backbone.train()
            epoch_pairs = list(train_pairs)
            rng.shuffle(epoch_pairs)

            optimizer.zero_grad(set_to_none=True)
            epoch_losses: list[float] = []
            micro_step = 0

            for start in range(0, len(epoch_pairs), cfg.batch_size):
                batch = epoch_pairs[start : start + cfg.batch_size]
                anchors = [p.anchor_text for p in batch]
                cands = [p.candidate_text for p in batch]
                labels = torch.tensor(
                    [p.label for p in batch], dtype=torch.float32, device=device
                )

                autocast_ctx = (
                    torch.amp.autocast(device_type=device, dtype=amp_dtype)
                    if (use_cuda_amp or use_mps_amp)
                    else nullcontext()
                )
                with autocast_ctx:
                    emb_a = _encode_batch(backbone, tokenizer, anchors, cfg.max_seq_length, device)
                    emb_b = _encode_batch(backbone, tokenizer, cands, cfg.max_seq_length, device)
                    raw_loss = _compute_contrastive_loss(emb_a, emb_b, labels, cfg)
                    scaled_loss = raw_loss / float(grad_accum)

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                epoch_losses.append(float(raw_loss.detach().item()))
                micro_step += 1

                is_last_batch = (start + cfg.batch_size) >= len(epoch_pairs)
                if micro_step % grad_accum == 0 or is_last_batch:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=1.0)
                        optimizer.step()

                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps_completed += 1

                    if cfg.max_steps is not None and steps_completed >= cfg.max_steps:
                        reached_max_steps = True
                        break

            epochs_completed = epoch
            mean_train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            loss_history.append(round(mean_train_loss, 6))

            if val_pairs:
                _, val_metric = _evaluate_pairs(backbone, tokenizer, val_pairs, cfg, device)
                val_metric_history.append(round(val_metric, 6))
                if val_metric > best_val_metric:
                    best_val_metric = val_metric
                    patience_counter = 0
                    _save_sentence_transformer_checkpoint(backbone, tokenizer, output_dir)
                    saved_checkpoint = str(output_dir)
                else:
                    patience_counter += 1
                    if patience_counter >= cfg.early_stopping_patience:
                        break
            else:
                _save_sentence_transformer_checkpoint(backbone, tokenizer, output_dir)
                saved_checkpoint = str(output_dir)

            if reached_max_steps:
                break

        if saved_checkpoint is None:
            _save_sentence_transformer_checkpoint(backbone, tokenizer, output_dir)
            saved_checkpoint = str(output_dir)

    status: Literal["completed", "smoke_test", "pending", "skipped"] = (
        "smoke_test" if (is_smoke_test or cfg.max_steps is not None) else "completed"
    )
    notes = (
        f"Verified-pair contrastive fine-tuning ({status}) on {device} ({mp_mode}); "
        f"loss_type={cfg.loss_type}, train_pairs={len(train_pairs)}, val_pairs={len(val_pairs)}, steps={steps_completed}."
    )
    return TrainingRunSummary(
        run_id=run_id,
        status=status,
        model_name=cfg.base_model,
        device=device,
        mixed_precision=mp_mode,
        seed=cfg.seed,
        train_pairs_count=len(train_pairs),
        val_pairs_count=len(val_pairs),
        batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_seq_length=cfg.max_seq_length,
        gradient_checkpointing=cfg.gradient_checkpointing,
        epochs_completed=epochs_completed,
        steps_completed=steps_completed,
        elapsed_seconds=stats.elapsed_seconds,
        peak_vram_mb=stats.peak_vram_mb,
        peak_rss_mb=stats.peak_rss_mb,
        loss_history=loss_history,
        val_metric_history=val_metric_history,
        checkpoint_path=saved_checkpoint,
        notes=notes,
    )

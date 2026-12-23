"""Zero-Shot Natural Language Inference (NLI) classifier for Italian behavioral skill evidence.

Evaluates `(premise=passage, hypothesis=Italian behavioral hypothesis)` using multilingual NLI
models such as `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` without requiring any labeled training
examples or lexical silver-label supervision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from semantic_skill_explorer.data.cache import PersistentPairScoreCache
from semantic_skill_explorer.models.base import BaseRetriever
from semantic_skill_explorer.models.hardware import detect_hardware
from semantic_skill_explorer.schemas import EvidenceScore, PassageRecord, SkillDefinition

DEFAULT_ZERO_SHOT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"


def format_italian_nli_hypothesis(
    skill_or_query: SkillDefinition | str,
    query_mode: Literal["labels", "labels_synonyms", "full_indicators"] = "labels_synonyms",
) -> str:
    """Build a natural Italian NLI hypothesis for behavioral textual evidence detection."""
    if isinstance(skill_or_query, SkillDefinition):
        if query_mode == "labels":
            desc = skill_or_query.preferred_label_it
        elif query_mode == "labels_synonyms":
            syns = ", ".join(skill_or_query.synonyms_it[:3])
            desc = f"{skill_or_query.preferred_label_it} ({syns})" if syns else skill_or_query.preferred_label_it
        else:
            desc = (
                f"{skill_or_query.preferred_label_it}: "
                f"{skill_or_query.custom_psychological_definition_it}"
            )
        return (
            f"Questo passaggio del curriculum contiene evidenza comportamentale della competenza: {desc}."
        )
    return f"Questo passaggio del curriculum dimostra evidenza pertinente a: {skill_or_query}."


def resolve_entailment_contradiction_indices(id2label: dict[int, str]) -> tuple[int, int | None]:
    """Identify entailment and contradiction logit indices across HuggingFace NLI checkpoints."""
    entail_idx: int | None = None
    contra_idx: int | None = None
    for idx, label in id2label.items():
        low = str(label).lower()
        if "entail" in low:
            entail_idx = int(idx)
        elif "contra" in low:
            contra_idx = int(idx)
    if entail_idx is None:
        # Standard MNLI fallback (0=entailment, 1=neutral, 2=contradiction)
        entail_idx = 0
    return entail_idx, contra_idx


class ZeroShotNLIRetriever(BaseRetriever):
    """Zero-shot NLI passage-level evidence scorer with optional candidate pre-filtering."""

    model_name: str = "zero_shot_nli"
    track: Literal["university", "research"] = "research"

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_ZERO_SHOT_NLI_MODEL,
        preferred_device: str = "auto",
        batch_size: int = 16,
        max_length: int = 256,
        candidate_prefilter: BaseRetriever | None = None,
        prefilter_top_n: int = 60,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.preferred_device = preferred_device
        self.batch_size = batch_size
        self.max_length = max_length
        self.candidate_prefilter = candidate_prefilter
        self.prefilter_top_n = prefilter_top_n
        self.local_files_only = local_files_only
        self.pair_cache = PersistentPairScoreCache(cache_dir) if cache_dir else None
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._entail_idx: int = 0
        self._contra_idx: int | None = 2

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is None or self._tokenizer is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            hw = detect_hardware(self.preferred_device)
            self._device = hw.selected_torch_device
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path,
                local_files_only=self.local_files_only,
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name_or_path,
                local_files_only=self.local_files_only,
            )
            self._model.to(self._device)
            self._model.eval()
            id2label = getattr(self._model.config, "id2label", {0: "entailment", 1: "neutral", 2: "contradiction"})
            self._entail_idx, self._contra_idx = resolve_entailment_contradiction_indices(id2label)
        return self._tokenizer, self._model

    def fit(self, passages: list[PassageRecord]) -> ZeroShotNLIRetriever:
        self._passages = list(passages)
        if self.candidate_prefilter is not None and self._passages:
            self.candidate_prefilter.fit(self._passages)
        return self

    @torch.no_grad()
    def score_premises_against_hypothesis(self, premises: list[str], hypothesis: str) -> np.ndarray:
        """Return entailment probability P(entailment | premise, hypothesis) in [0, 1] (SQLite cached)."""
        if not premises:
            return np.zeros((0,), dtype=np.float32)

        pairs = [(p, hypothesis) for p in premises]
        cache_model_id = f"nli:{self.model_name_or_path}"
        cached_map = self.pair_cache.get_many(cache_model_id, pairs) if self.pair_cache else {}
        missing_premises = list(dict.fromkeys(p for p in premises if (p, hypothesis) not in cached_map))

        if missing_premises:
            tokenizer, model = self._ensure_loaded()
            out_scores: list[float] = []
            for start in range(0, len(missing_premises), self.batch_size):
                batch_p = missing_premises[start : start + self.batch_size]
                batch_h = [hypothesis] * len(batch_p)
                enc = tokenizer(
                    batch_p,
                    batch_h,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                logits = model(**enc).logits
                if self._contra_idx is not None and logits.shape[-1] >= 2:
                    pair_logits = logits[:, [self._entail_idx, self._contra_idx]]
                    probs = F.softmax(pair_logits, dim=-1)[:, 0]
                else:
                    probs = F.softmax(logits, dim=-1)[:, self._entail_idx]
                out_scores.extend(probs.detach().cpu().float().tolist())
            newly_scored = {
                (p, hypothesis): float(sc)
                for p, sc in zip(missing_premises, out_scores, strict=True)
            }
            cached_map.update(newly_scored)
            if self.pair_cache is not None:
                self.pair_cache.set_many(cache_model_id, newly_scored)

        return np.asarray([cached_map[(p, hypothesis)] for p in premises], dtype=np.float32)

    def score_passages(
        self,
        query: str,
        passages: list[PassageRecord] | None = None,
    ) -> np.ndarray:
        target = self._resolve_passages(passages)
        if not target:
            return np.zeros((0,), dtype=np.float32)

        hypothesis = format_italian_nli_hypothesis(query)
        if self.candidate_prefilter is not None and len(target) > self.prefilter_top_n:
            pre_scores = self.candidate_prefilter.score_passages(query, target)
            top_indices = np.argsort(-pre_scores)[: self.prefilter_top_n]
            nli_scores = self.score_premises_against_hypothesis(
                [target[i].text for i in top_indices], hypothesis
            )
            full = np.zeros((len(target),), dtype=np.float32)
            for idx_pos, orig_idx in enumerate(top_indices):
                full[int(orig_idx)] = nli_scores[idx_pos]
            return full

        return self.score_premises_against_hypothesis([p.text for p in target], hypothesis)

    def predict_skill(
        self,
        passages: list[PassageRecord],
        skill: SkillDefinition,
        threshold: float = 0.5,
        query_mode: str = "labels_synonyms",
    ) -> list[EvidenceScore]:
        if not passages:
            return []
        hypothesis = format_italian_nli_hypothesis(skill, query_mode=query_mode)  # type: ignore[arg-type]
        if self.candidate_prefilter is not None and len(passages) > self.prefilter_top_n:
            pre_scores = self.candidate_prefilter.score_passages(
                skill.query_text(mode=query_mode),  # type: ignore[arg-type]
                passages,
            )
            top_indices = np.argsort(-pre_scores)[: self.prefilter_top_n]
            nli_scores = self.score_premises_against_hypothesis(
                [passages[i].text for i in top_indices], hypothesis
            )
            scores = np.zeros((len(passages),), dtype=np.float32)
            for idx_pos, orig_idx in enumerate(top_indices):
                scores[int(orig_idx)] = nli_scores[idx_pos]
        else:
            scores = self.score_premises_against_hypothesis([p.text for p in passages], hypothesis)

        order = sorted(range(len(passages)), key=lambda i: (-float(scores[i]), passages[i].passage_id))
        return [
            EvidenceScore(
                passage_id=passages[idx].passage_id,
                resume_id=passages[idx].resume_id,
                skill_id=skill.skill_id,
                query=hypothesis,
                score=float(scores[idx]),
                rank=rank,
                predicted_label=1 if float(scores[idx]) >= threshold else 0,
                model_name=self.model_name,
                track=self.track,
                text_snippet=passages[idx].text[:240],
            )
            for rank, idx in enumerate(order, start=1)
        ]

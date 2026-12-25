"""System 1 -> System 2 skeptical verifier cascade for behavioral skill evidence."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from semantic_skill_explorer.schemas import SkillDefinition

JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class System2Decision(BaseModel):
    """Structured fail-closed audit produced by the skeptical System 2 verifier."""

    is_negated: bool = False
    is_third_party: bool = False
    is_empty_buzzword: bool = False
    has_concrete_action: bool = False
    verified_positive: bool = False
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = ""


def build_skeptical_verifier_prompt(passage_text: str, skill: SkillDefinition) -> str:
    """Build a strict 4-check skeptical Italian verification prompt for System 2 LLM."""
    return (
        f"Sei un revisore psicometrico SCETTICO. Devi verificare se il seguente estratto di CV "
        f"fornisce una PROVA COMPORTAMENTALE REALE (anche implicita) della competenza "
        f"'{skill.preferred_label_it}': {skill.custom_psychological_definition_it[:260]}\n\n"
        f"Controlla rigorosamente questi 4 punti:\n"
        f"1. is_negated: la frase nega o esclude esplicitamente questa azione? (es. 'non ho mai...', 'senza ruoli di...')\n"
        f"2. is_third_party: l'azione è svolta da un responsabile, collega o consulente invece che dal candidato?\n"
        f"3. is_empty_buzzword: è solo una parola chiave, un titolo isolato o un aggettivo generico senza fatti concreti?\n"
        f"4. has_concrete_action: descrive un comportamento concreto svolto dal candidato?\n\n"
        f"Se anche UNO tra is_negated, is_third_party o is_empty_buzzword è true, verified_positive DEVE essere false.\n"
        f"Rispondi SOLO con JSON valido:\n"
        f'{{"is_negated": false, "is_third_party": false, "is_empty_buzzword": false, '
        f'"has_concrete_action": true, "verified_positive": true, "confidence": 0.9, "reason": "breve motivo"}}\n\n'
        f"ESTRATTO CV:\n{passage_text[:700]}\n"
    )


def parse_skeptical_verifier_json(raw_text: str) -> System2Decision:
    """Parse LLM JSON defensively and enforce fail-closed override rules."""
    cleaned = (raw_text or "").strip()
    match = JSON_BLOCK_RE.search(cleaned)
    if not match:
        return System2Decision(verified_positive=False, confidence=0.0, reason="unparseable_output_fail_closed")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return System2Decision(verified_positive=False, confidence=0.0, reason="invalid_json_fail_closed")

    def _as_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes", "si", "sì")
        return bool(v)

    is_neg = _as_bool(payload.get("is_negated", False))
    is_third = _as_bool(payload.get("is_third_party", False))
    is_buzz = _as_bool(payload.get("is_empty_buzzword", False))
    has_act = _as_bool(payload.get("has_concrete_action", False))
    raw_pos = _as_bool(payload.get("verified_positive", False))
    try:
        conf = max(0.0, min(1.0, float(payload.get("confidence", 0.5))))
    except (TypeError, ValueError):
        conf = 0.5

    # Fail-closed guard: traps always override optimistic positive flags
    verified = bool(raw_pos and has_act and not (is_neg or is_third or is_buzz))
    return System2Decision(
        is_negated=is_neg,
        is_third_party=is_third,
        is_empty_buzzword=is_buzz,
        has_concrete_action=has_act,
        verified_positive=verified,
        confidence=conf,
        reason=str(payload.get("reason", ""))[:200],
    )


def select_system2_indices(
    scores: list[float],
    threshold: float,
    *,
    low_margin: float = 0.10,
    verify_all_positives: bool = True,
) -> list[int]:
    """Return indices escalated from fast System 1 bi-encoder to skeptical System 2 LLM.

    Routes predicted positives (to strip false-positive traps) and borderline cases inside
    `[threshold - low_margin, threshold)` (to rescue subtle implicit evidence).
    """
    low_cut = threshold - low_margin
    selected: list[int] = []
    for idx, sc in enumerate(scores):
        if verify_all_positives and sc >= threshold:
            selected.append(idx)
        elif low_cut <= sc < threshold:
            selected.append(idx)
    return selected


def combine_system1_system2(
    scores: list[float],
    threshold: float,
    verified_decisions: dict[int, System2Decision],
) -> tuple[list[int], dict[str, Any]]:
    """Fuse fast System 1 scores with selective System 2 decisions and compute savings telemetry."""
    final_preds: list[int] = []
    upgraded = 0
    vetoed = 0
    for idx, sc in enumerate(scores):
        sys1_pred = int(sc >= threshold)
        if idx in verified_decisions:
            s2_pred = int(verified_decisions[idx].verified_positive)
            if sys1_pred == 0 and s2_pred == 1:
                upgraded += 1
            elif sys1_pred == 1 and s2_pred == 0:
                vetoed += 1
            final_preds.append(s2_pred)
        else:
            final_preds.append(sys1_pred)

    total = len(scores)
    routed = len(verified_decisions)
    saved_pct = (1.0 - (routed / max(1, total))) * 100.0
    stats = {
        "total_items": total,
        "routed_to_system2": routed,
        "llm_calls_saved_pct": round(saved_pct, 2),
        "upgraded_to_positive": upgraded,
        "vetoed_to_negative": vetoed,
    }
    return final_preds, stats

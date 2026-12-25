"""Jev / Cloudflare Clef-compatible System One typed-decision models & adapters.

Implements the exact `/v1/systemone` schema (primitives: `noul`, `choice`, `score`,
`usage.output_tokens == 0`) so local zero-GPU engines, Cloudflare Workers AI
(`@cf/cloudflare/clef-flash`), TypeSafe AI (`Jev`), and self-hosted `Cloudflare/clef-flash`
share one interchangeable interface.
"""

from __future__ import annotations

import os
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from semantic_skill_explorer.schemas import SkillDefinition

NEGATION_RE = re.compile(
    r"\b(?:non\s+ho\s+mai|non\s+gestiv[oa]|non\s+ho\s+collaborat[oa]|nessun[ao]\s+responsabilit|"
    r"senza\s+ruoli?\s+di|senza\s+autonomia|in\s+totale\s+isolamento|senza\s+confronto\s+di\s+gruppo|"
    r"preferit[oa]\s+non\s+partecipare|esclusivamente\s+per\s+conto\s+mio|non\s+interveniv[oa]|"
    r"mi\s+limitav[oa]\s+ad\s+avvisare|non\s+ho\s+mai\s+svolt[oa])\b",
    re.IGNORECASE,
)

THIRD_PARTY_RE = re.compile(
    r"\b(?:il\s+responsabile|la\s+caposala|il\s+capoturno|il\s+dirigente|i\s+responsabili|"
    r"la\s+squadra\s+di\s+manutenzione|l'ufficio\s+qualit[aà]|il\s+consulente\s+esterno|"
    r"i\s+tecnici\s+dell'assistenza|affiancav[oa]\s+il\s+capoturno|mentre\s+io\s+(?:ricevev|smistav|protocollav|archiv))",
    re.IGNORECASE,
)

ACTION_VERB_RE = re.compile(
    r"\b(?:ho\s+\w+at[oa]|ho\s+\w+it[oa]|ho\s+\w+ut[oa]|ho\s+divis[oa]|ho\s+ridott[oa]|"
    r"ho\s+gestit[oa]|ho\s+guidat[oa]|ho\s+format[oa]|ho\s+riorganizzat[oa]|ho\s+definit[oa]|"
    r"ho\s+individuat[oa]|ho\s+isolat[oa]|ho\s+tracciat[oa]|ho\s+ricostruit[oa]|ho\s+applicat[oa]|"
    r"ho\s+negoziat[oa]|ho\s+presiedut[oa]|ho\s+seguit[oa]|ho\s+sincronizzat[oa]|ho\s+condivis[oa]|"
    r"ho\s+affiancat[oa]|scambiav[oa]\s+consegne|abbiamo\s+condivis[oa]|riducendo|dimezzando|azzerando|abbattendo)\b",
    re.IGNORECASE,
)

METRIC_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|ore|minuti|secondi|ms|persone|addetti|risorse|coperti|pratiche|cantieri|padiglioni)(?=\s|[.,;:!?\)]|$)",
    re.IGNORECASE,
)


class SystemOneQuestion(BaseModel):
    """Single typed decision question following the Jev / Clef `/v1/systemone` schema."""

    type: Literal["noul", "choice", "score"]
    instructions: str | None = None
    criteria: dict[str, str] | list[str] | None = None


class SystemOneRequest(BaseModel):
    """`/v1/systemone` request payload (text/JSON state + bounded question schema)."""

    model: str = "local-systemone-esco"
    state: Any
    questions: dict[str, SystemOneQuestion] = Field(..., min_length=1)


class SystemOneResponse(BaseModel):
    """`/v1/systemone` response payload with guaranteed zero generated output tokens."""

    model: str
    answers: dict[str, dict[str, Any]]
    usage: dict[str, int] = Field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    clipped = {k: max(0.0, float(v)) for k, v in probs.items()}
    total = sum(clipped.values())
    if total <= 1e-12:
        n = max(1, len(clipped))
        return {k: 1.0 / n for k in clipped}
    return {k: v / total for k, v in clipped.items()}


def format_systemone_answer(question: SystemOneQuestion | dict[str, Any], probabilities: dict[str, float]) -> dict[str, Any]:
    """Convert per-option probabilities into Cloudflare Clef / TypeSafe Jev answer shape."""
    q = question if isinstance(question, SystemOneQuestion) else SystemOneQuestion.model_validate(question)
    if q.type == "noul":
        norm = _normalize_probs({"true": probabilities.get("true", 0.5), "false": probabilities.get("false", 1.0 - probabilities.get("true", 0.5))})
        return {"type": "noul", "noul": round(norm["true"], 4)}

    if q.type == "choice":
        if not isinstance(q.criteria, dict) or not q.criteria:
            raise ValueError("choice question requires non-empty dict `criteria`")
        options = [str(k) for k in q.criteria]
        norm = _normalize_probs({opt: probabilities.get(opt, 0.0) for opt in options})
        winner = max(options, key=norm.__getitem__)
        return {
            "type": "choice",
            "choice": winner,
            "confidence": round(norm[winner], 4),
            "probabilities": {opt: round(norm[opt], 4) for opt in options},
        }

    # score
    if not isinstance(q.criteria, list) or not q.criteria:
        raise ValueError("score question requires non-empty list `criteria`")
    levels = [str(i) for i in range(len(q.criteria))]
    norm = _normalize_probs({lvl: probabilities.get(lvl, 0.0) for lvl in levels})
    exp_score = sum(i * norm[str(i)] for i in range(len(q.criteria)))
    return {
        "type": "score",
        "score": round(exp_score, 4),
        "confidence": round(max(norm.values()), 4),
        "legend": dict(zip(levels, q.criteria, strict=True)),
        "probabilities": {lvl: round(norm[lvl], 4) for lvl in levels},
    }


def build_hr_passage_systemone_request(
    passage_text: str,
    skill: SkillDefinition,
    *,
    model: str = "Cloudflare/clef-flash",
) -> dict[str, Any]:
    """Build a 5-question single-pass System One schema for Italian behavioral evidence."""
    return {
        "model": model,
        "state": {
            "estratto_cv": passage_text,
            "competenza_target": skill.preferred_label_it,
            "definizione_operativa": skill.custom_psychological_definition_it[:320],
        },
        "questions": {
            "skill_present": {
                "type": "noul",
                "instructions": (
                    f"L'estratto di CV fornisce una prova comportamentale concreta (anche implicita) "
                    f"svolta personalmente dal candidato per la competenza '{skill.preferred_label_it}'? "
                    f"Rispondi falso se è una negazione, un'azione di terzi o solo parole chiave vuote."
                ),
            },
            "evidence_type": {
                "type": "choice",
                "instructions": f"Classifica il tipo di evidenza per '{skill.preferred_label_it}' nell'estratto.",
                "criteria": {
                    "explicit_grounded": "Nomina esplicitamente la competenza accompagnata da un'azione concreta o risultato.",
                    "implicit_behavior": "Non nomina la competenza ma descrive un comportamento reale e osservabile del candidato.",
                    "none": "Nessuna prova valida (negazione, azione altrui, titolo/buzzword vuoti o attività estranea).",
                },
            },
            "evidence_strength": {
                "type": "score",
                "instructions": f"Valuta la forza della prova STAR per '{skill.preferred_label_it}' svolta dal candidato.",
                "criteria": [
                    "Nessuna prova o negazione / azione di terzi / slogan vuoto",
                    "Indizio debole o generico senza risultato chiaro",
                    "Azione concreta svolta dal candidato nel ruolo",
                    "Azione concreta con contesto chiaro e risultato misurabile",
                ],
            },
            "is_negated_or_third_party": {
                "type": "noul",
                "instructions": (
                    "La frase nega esplicitamente la competenza (es. 'non ho mai...') "
                    "oppure attribuisce l'azione a un responsabile, collega, squadra esterna o consulente?"
                ),
            },
            "is_empty_buzzword": {
                "type": "noul",
                "instructions": (
                    "La frase è soltanto un elenco di parole chiave generiche, aggettivi autocelebrativi "
                    "o titoli di ruolo isolati privi di episodi o azioni concrete?"
                ),
            },
        },
    }


def build_hr_cv_systemone_request(
    cv_text: str,
    skills: list[SkillDefinition],
    *,
    model: str = "Cloudflare/clef-flash",
    max_chars: int = 3800,
) -> dict[str, Any]:
    """Build a single-pass full-CV System One schema scoring all target skills jointly."""
    questions: dict[str, Any] = {}
    choice_criteria: dict[str, str] = {}
    for sk in skills:
        questions[f"present_{sk.skill_id}"] = {
            "type": "noul",
            "instructions": (
                f"Il CV contiene almeno una prova comportamentale concreta (anche implicita) "
                f"svolta dal candidato per '{sk.preferred_label_it}'?"
            ),
        }
        questions[f"strength_{sk.skill_id}"] = {
            "type": "score",
            "instructions": f"Forza complessiva delle evidenze reali di '{sk.preferred_label_it}' nel CV.",
            "criteria": [
                "Assente o solo parola chiave vuota",
                "Evidenza debole o indiretta",
                "Evidenza comportamentale chiara",
                "Più evidenze concrete con risultati misurabili",
            ],
        }
        choice_criteria[sk.skill_id] = sk.preferred_label_it
    choice_criteria["none"] = "Nessuna evidenza comportamentale chiara"
    questions["dominant_skill"] = {
        "type": "choice",
        "instructions": "Quale competenza mostra le evidenze comportamentali più forti in questo CV?",
        "criteria": choice_criteria,
    }
    return {
        "model": model,
        "state": {"cv_italiano": (cv_text or "")[:max_chars]},
        "questions": questions,
    }


def _extract_state_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        for key in ("estratto_cv", "cv_italiano", "text"):
            if key in state and isinstance(state[key], str):
                return state[key]
        return " ".join(str(v) for v in state.values())
    return str(state)


class LocalSystemOneEngine:
    """Zero-GPU local `/v1/systemone` engine using structural Italian detectors + ESCO cues."""

    def __init__(self, skills: list[SkillDefinition], model_id: str = "local-systemone-esco-cpu") -> None:
        self.skills = skills
        self.model_id = model_id
        self._skill_terms: dict[str, set[str]] = {}
        self._skill_cues: dict[str, set[str]] = {}
        canonical_explicit = {
            "leadership": {"leadership", "team lead", "guida del team", "dirigere gli altri"},
            "teamwork": {"teamwork", "lavoro di squadra", "spirito di squadra", "lavorare in gruppo"},
            "problem_solving": {"problem solving", "risolvere problemi", "risoluzione dei problemi"},
        }
        for sk in skills:
            explicit = {
                sk.preferred_label_it.lower(),
                sk.preferred_label_en.lower(),
                *(s.lower() for s in sk.alternative_labels_it),
                *canonical_explicit.get(sk.skill_id, set()),
            }
            cues = {*(s.lower() for s in sk.synonyms_it)}
            for ind in sk.behavioral_indicators:
                cues.update(c.lower() for c in ind.cue_phrases_it)
            self._skill_terms[sk.skill_id] = {t for t in explicit if len(t) >= 3}
            self._skill_cues[sk.skill_id] = {t for t in cues if len(t) >= 4}

    def _score_skill_text(self, text: str, skill_id: str | None) -> dict[str, float]:
        low = text.lower()
        is_neg = bool(NEGATION_RE.search(low))
        is_third = bool(THIRD_PARTY_RE.search(low))
        has_action = bool(ACTION_VERB_RE.search(low))
        has_metric = bool(METRIC_RE.search(low))
        word_count = len(low.split())

        exp_hits = 0
        cue_hits = 0
        if skill_id and skill_id in self._skill_terms:
            exp_hits = sum(1 for t in self._skill_terms[skill_id] if t in low)
            cue_hits = sum(1 for c in self._skill_cues[skill_id] if c in low)
        else:
            exp_hits = sum(1 for ts in self._skill_terms.values() for t in ts if t in low)
            cue_hits = sum(1 for cs in self._skill_cues.values() for c in cs if c in low)

        is_buzzword = (exp_hits > 0 or word_count <= 14) and not has_action and not has_metric and not is_neg and not is_third
        neg_or_third = 0.92 if (is_neg or is_third) else 0.06
        buzz_prob = 0.88 if is_buzzword else 0.08

        if is_neg or is_third or is_buzzword:
            present = 0.07
            p_exp, p_imp, p_none = 0.04, 0.05, 0.91
            lvl = [0.88, 0.08, 0.03, 0.01]
        elif has_action and (exp_hits > 0 or cue_hits > 0 or has_metric):
            present = 0.88 if has_metric else 0.78
            if exp_hits > 0:
                p_exp, p_imp, p_none = 0.82, 0.14, 0.04
            else:
                p_exp, p_imp, p_none = 0.08, 0.84, 0.08
            lvl = [0.03, 0.10, 0.30, 0.57] if has_metric else [0.05, 0.18, 0.55, 0.22]
        elif exp_hits > 0:
            present = 0.38
            p_exp, p_imp, p_none = 0.32, 0.12, 0.56
            lvl = [0.35, 0.40, 0.18, 0.07]
        else:
            present = 0.15
            p_exp, p_imp, p_none = 0.03, 0.14, 0.83
            lvl = [0.76, 0.17, 0.05, 0.02]

        return {
            "present": present,
            "neg_or_third": neg_or_third,
            "buzz": buzz_prob,
            "p_exp": p_exp,
            "p_imp": p_imp,
            "p_none": p_none,
            "lvl0": lvl[0],
            "lvl1": lvl[1],
            "lvl2": lvl[2],
            "lvl3": lvl[3],
        }

    def _infer_skill_id(self, qid: str, q: SystemOneQuestion) -> str | None:
        blob = f"{qid} {q.instructions or ''}".lower()
        for sk in self.skills:
            if sk.skill_id in blob or sk.preferred_label_it.lower() in blob:
                return sk.skill_id
        if "leadership" in blob:
            return "leadership"
        if "squadra" in blob or "teamwork" in blob:
            return "teamwork"
        if "problem" in blob:
            return "problem_solving"
        return None

    def decide(self, request: SystemOneRequest | dict[str, Any]) -> SystemOneResponse:
        req = request if isinstance(request, SystemOneRequest) else SystemOneRequest.model_validate(request)
        text = _extract_state_text(req.state)
        answers: dict[str, dict[str, Any]] = {}

        for qid, q in req.questions.items():
            sid = self._infer_skill_id(qid, q)
            sc = self._score_skill_text(text, sid)
            if q.type == "noul":
                if "negat" in qid or "third" in qid:
                    answers[qid] = format_systemone_answer(q, {"true": sc["neg_or_third"], "false": 1.0 - sc["neg_or_third"]})
                elif "buzz" in qid:
                    answers[qid] = format_systemone_answer(q, {"true": sc["buzz"], "false": 1.0 - sc["buzz"]})
                else:
                    answers[qid] = format_systemone_answer(q, {"true": sc["present"], "false": 1.0 - sc["present"]})
            elif q.type == "choice":
                if isinstance(q.criteria, dict) and {"explicit_grounded", "implicit_behavior", "none"} <= set(q.criteria.keys()):
                    answers[qid] = format_systemone_answer(
                        q,
                        {"explicit_grounded": sc["p_exp"], "implicit_behavior": sc["p_imp"], "none": sc["p_none"]},
                    )
                elif isinstance(q.criteria, dict):
                    probs: dict[str, float] = {}
                    for opt in q.criteria:
                        if opt in self._skill_terms:
                            probs[opt] = self._score_skill_text(text, opt)["present"]
                        else:
                            probs[opt] = 0.22
                    answers[qid] = format_systemone_answer(q, probs)
            else:
                answers[qid] = format_systemone_answer(
                    q,
                    {"0": sc["lvl0"], "1": sc["lvl1"], "2": sc["lvl2"], "3": sc["lvl3"]},
                )

        return SystemOneResponse(
            model=self.model_id,
            answers=answers,
            usage={"input_tokens": len(text.split()), "output_tokens": 0},
        )


class CloudflareClefWorkersAdapter:
    """REST adapter for Cloudflare Workers AI `@cf/cloudflare/clef-flash` (env-var configured)."""

    def __init__(
        self,
        *,
        account_id: str | None = None,
        api_token: str | None = None,
        model_slug: str = "@cf/cloudflare/clef-flash",
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.account_id = account_id or os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
        self.api_token = api_token or os.getenv("CLOUDFLARE_API_TOKEN", "")
        self.model_slug = model_slug
        self._transport = transport
        self.timeout = timeout

    def decide(self, request: SystemOneRequest | dict[str, Any]) -> SystemOneResponse:
        if not self.account_id or not self.api_token:
            raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN environment variables.")
        req = request if isinstance(request, SystemOneRequest) else SystemOneRequest.model_validate(request)
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run/{self.model_slug}"
        headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
        body = req.model_dump(exclude_none=True)
        body["model"] = self.model_slug
        with httpx.Client(transport=self._transport, timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            raw = resp.json()
        payload = raw.get("result", raw) if isinstance(raw, dict) else raw
        return SystemOneResponse.model_validate(payload)


class TypeSafeJevAdapter:
    """REST adapter for TypeSafe AI Jev `/v1/systemone` API (env-var configured)."""

    def __init__(
        self,
        *,
        api_url: str | None = None,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_url = (api_url or os.getenv("JEV_API_URL", "https://api.typesafe.ai/v1/systemone")).rstrip("/")
        self.api_key = api_key or os.getenv("JEV_API_KEY", "")
        self._transport = transport
        self.timeout = timeout

    def decide(self, request: SystemOneRequest | dict[str, Any]) -> SystemOneResponse:
        if not self.api_key:
            raise RuntimeError("Missing JEV_API_KEY environment variable.")
        req = request if isinstance(request, SystemOneRequest) else SystemOneRequest.model_validate(request)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(transport=self._transport, timeout=self.timeout) as client:
            resp = client.post(self.api_url, headers=headers, json=req.model_dump(exclude_none=True))
            resp.raise_for_status()
            return SystemOneResponse.model_validate(resp.json())

"""Authentic Avature JobResQA G-Eval protocol (arXiv:2601.23183) + transparent offline proxy.

Verbatim evaluation steps, formatting helpers, and 4-band rubric follow
`Avature/jobresqa-benchmark` (`scripts/run_eval_qa.py` and
`resources/prompts/qa/eval_question_answering.py`).

When no `LLM_API_KEY` is configured, this module NEVER fabricates a G-Eval LLM-judge
score: `evaluate_offline_proxy` explicitly sets `is_live_geval=False` and
`geval_score=None`, reporting transparent lexical/citation metrics instead.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any

import httpx

# Verbatim 9-step G-Eval criteria from Avature/jobresqa-benchmark (arXiv:2601.23183)
EVALUATION_STEPS: list[str] = [
    "Read the Short Answer and Explanation sections of both 'actual output' and 'expected output'.",
    "Verify that the Short Answer uses the minimum number of words and is direct and concise.",
    "Check that the Explanation provides detailed justification with specific quotes or references from the job description and/or resume.",
    "Determine whether both answers communicate the same main conclusion or factual answer based solely on the provided documents.",
    "Verify that the actual output maintains objectivity and factual accuracy without making assumptions beyond the provided materials.",
    "Check that the reasoning, evidence, and document references in the actual output are semantically equivalent to the expected output.",
    "Ignore stylistic differences such as phrasing, tone, or structure while focusing on factual alignment and proper use of source material.",
    "Provide a short justification that mentions any major omissions, additions, mismatches, or failures to properly reference the source documents.",
    "Verify that both the Short Answer and the Explanation are written in the same language as the question, resume, and job description.",
]

# Verbatim 4-band rubric from Avature/jobresqa-benchmark (scripts/run_eval_qa.py)
GEVAL_RUBRIC: list[dict[str, Any]] = [
    {"score_range": (0, 2), "label": "0-2", "expected_outcome": "Factually incorrect."},
    {"score_range": (3, 6), "label": "3-6", "expected_outcome": "Mostly correct."},
    {
        "score_range": (7, 9),
        "label": "7-9",
        "expected_outcome": "Correct but missing minor details.",
    },
    {"score_range": (10, 10), "label": "10-10", "expected_outcome": "100% correct."},
]

USER_MESSAGE_QA_TEMPLATE = """## Job Description
{{ job_description }}

## Resume
{{ resume }}

## Question
{{ question }}"""


def format_answer(short_answer: str, explanation: str) -> str:
    """Format short answer and explanation into Avature JobResQA output schema."""
    return f"## Short Answer\n{short_answer}\n\n## Explanation\n{explanation}\n"


def format_input_context(question: str, job_description: str, resume: str) -> str:
    """Format question, job description, and résumé into Avature JobResQA input context."""
    return (
        USER_MESSAGE_QA_TEMPLATE.replace("{{ question }}", question)
        .replace("{{ job_description }}", job_description)
        .replace("{{ resume }}", resume)
    )


def map_raw_score_to_band(raw_score: float) -> str:
    """Map a 0-10 integer/float judge score to Avature's 4-band rubric label."""
    score_int = max(0, min(10, int(round(raw_score))))
    for band in GEVAL_RUBRIC:
        low, high = band["score_range"]
        if low <= score_int <= high:
            return f"{band['label']}: {band['expected_outcome']}"
    return "0-2: Factually incorrect."


def _simple_tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-zA-ZàèéìòóùÀÈÉÌÒÓÙ]+", (text or "").lower())


def _token_f1(prediction: str, reference: str) -> float:
    pred_toks = _simple_tokens(prediction)
    ref_toks = _simple_tokens(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(ref_toks)
    return float(2 * prec * rec / (prec + rec))


def _normalized_exact_match(prediction: str, reference: str) -> float:
    return 1.0 if " ".join(_simple_tokens(prediction)) == " ".join(_simple_tokens(reference)) else 0.0


class JobResQAGEvalEvaluator:
    """Evaluator implementing Avature JobResQA G-Eval (live LLM judge) and offline lexical proxy."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        judge_model: str | None = None,
        evaluation_steps: list[str] | None = None,
        timeout: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("LLM_API_KEY", "").strip()
        self.base_url = (
            (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).strip().rstrip("/")
        )
        self.judge_model = (
            judge_model or os.getenv("GEVAL_JUDGE_MODEL", os.getenv("LLM_MODEL", "gpt-4o-mini"))
        ).strip()
        self.evaluation_steps = list(evaluation_steps or EVALUATION_STEPS)
        self.timeout = timeout
        self._transport = transport

    @property
    def is_llm_configured(self) -> bool:
        return bool(self.api_key)

    def build_judge_prompt(
        self,
        question: str,
        job_description: str,
        resume: str,
        expected_short_answer: str,
        expected_explanation: str,
        actual_short_answer: str,
        actual_explanation: str,
    ) -> str:
        """Assemble the structured G-Eval prompt containing Avature's 9 steps and 4-band rubric."""
        steps_block = "\n".join(
            f"{idx}. {step}" for idx, step in enumerate(self.evaluation_steps, start=1)
        )
        rubric_block = "\n".join(
            f"- {band['label']}: {band['expected_outcome']}" for band in GEVAL_RUBRIC
        )
        input_context = format_input_context(
            question=question, job_description=job_description, resume=resume
        )
        expected_output = format_answer(expected_short_answer, expected_explanation)
        actual_output = format_answer(actual_short_answer, actual_explanation)

        return (
            "You are an impartial G-Eval LLM judge for the Avature JobResQA benchmark (arXiv:2601.23183).\n"
            "Follow these exact evaluation steps:\n"
            f"{steps_block}\n\n"
            "Scoring Rubric (integer 0 to 10):\n"
            f"{rubric_block}\n\n"
            "### INPUT CONTEXT\n"
            f"{input_context}\n\n"
            "### EXPECTED OUTPUT (Human Reference)\n"
            f"{expected_output}\n"
            "### ACTUAL OUTPUT (Model Prediction)\n"
            f"{actual_output}\n"
            'Respond ONLY with a JSON object: {"raw_score": <int 0..10>, "reason": "<short justification>"}.'
        )

    def evaluate_with_llm(
        self,
        question: str,
        job_description: str,
        resume: str,
        expected_short_answer: str,
        expected_explanation: str,
        actual_short_answer: str,
        actual_explanation: str,
    ) -> dict[str, Any]:
        """Call OpenAI-compatible judge API using Avature JobResQA G-Eval steps & rubric.

        Returns normalized `geval_score` in `[0.0, 1.0]`, `raw_score` in `[0, 10]`, `band`,
        `reason`, and `is_live_geval=True`. Raises RuntimeError if `LLM_API_KEY` is unset.
        """
        if not self.is_llm_configured:
            raise RuntimeError(
                "LLM_API_KEY is not configured; cannot run live G-Eval LLM judge. "
                "Use evaluate_offline_proxy() for transparent offline evaluation."
            )

        prompt = self.build_judge_prompt(
            question=question,
            job_description=job_description,
            resume=resume,
            expected_short_answer=expected_short_answer,
            expected_explanation=expected_explanation,
            actual_short_answer=actual_short_answer,
            actual_explanation=actual_explanation,
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.judge_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict, factual G-Eval judge returning valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        }

        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        parsed = self._parse_judge_json(content)
        raw_score = max(0.0, min(10.0, float(parsed["raw_score"])))
        normalized_score = round(raw_score / 10.0, 4)
        band = map_raw_score_to_band(raw_score)

        return {
            "is_live_geval": True,
            "judge_source": "external_api",
            "judge_model": self.judge_model,
            "raw_score": raw_score,
            "geval_score": normalized_score,
            "band": band,
            "reason": str(parsed.get("reason", "")).strip(),
        }

    def evaluate_with_local_llm(
        self,
        *,
        local_llm: Any,
        question: str,
        job_description: str,
        resume: str,
        expected_short_answer: str,
        expected_explanation: str,
        actual_short_answer: str,
        actual_explanation: str,
        max_tokens: int = 180,
    ) -> dict[str, Any]:
        """Run Avature 9-step G-Eval rubric using a cached local MLX/PyTorch LLM judge.

        Explicitly labels `judge_source='local_llm'` so local 3B/7B judgments stay separated
        from external frontier-API G-Eval runs.
        """
        prompt = self.build_judge_prompt(
            question=question,
            job_description=job_description[:1200],
            resume=resume[:2400],
            expected_short_answer=expected_short_answer,
            expected_explanation=expected_explanation,
            actual_short_answer=actual_short_answer,
            actual_explanation=actual_explanation,
        )
        gen = local_llm.generate(
            system_prompt="You are a strict, factual G-Eval judge returning valid JSON only.",
            user_prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        parsed = self._parse_judge_json(gen.text)
        raw_score = max(0.0, min(10.0, float(parsed["raw_score"])))
        normalized_score = round(raw_score / 10.0, 4)
        band = map_raw_score_to_band(raw_score)
        return {
            "is_live_geval": True,
            "judge_source": "local_llm",
            "judge_model": gen.backend,
            "cache_hit": gen.cache_hit,
            "latency_ms": gen.latency_ms,
            "raw_score": raw_score,
            "geval_score": normalized_score,
            "band": band,
            "reason": str(parsed.get("reason", "")).strip(),
        }

    @staticmethod
    def _parse_judge_json(content: str) -> dict[str, Any]:
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        try:
            obj = json.loads(cleaned)
            if "raw_score" in obj:
                return obj
            if "score" in obj:
                return {"raw_score": obj["score"], "reason": obj.get("reason", "")}
        except json.JSONDecodeError:
            pass
        match = re.search(r"\b(10|[0-9](?:\.[0-9]+)?)\b", cleaned)
        raw_val = float(match.group(1)) if match else 0.0
        return {"raw_score": raw_val, "reason": cleaned[:400]}

    def evaluate_offline_proxy(
        self,
        expected_short_answer: str,
        expected_explanation: str,
        actual_short_answer: str,
        actual_explanation: str,
        resume: str = "",
        job_description: str = "",
    ) -> dict[str, Any]:
        """Compute transparent offline lexical/citation QA proxy metrics (NOT live G-Eval).

        Explicitly returns `is_live_geval=False` and `geval_score=None` so offline proxy
        scores can never be confused with live LLM-as-a-Judge G-Eval numbers.
        """
        short_f1 = _token_f1(actual_short_answer, expected_short_answer)
        explanation_f1 = _token_f1(actual_explanation, expected_explanation)
        combined_f1 = _token_f1(
            f"{actual_short_answer} {actual_explanation}",
            f"{expected_short_answer} {expected_explanation}",
        )
        exact_match = _normalized_exact_match(actual_short_answer, expected_short_answer)

        # Evidence overlap measures how much of the explanation's non-trivial tokens are grounded
        # in the source résumé/JD and overlap with the reference explanation's cited tokens.
        source_tokens = set(t for t in _simple_tokens(f"{resume} {job_description}") if len(t) >= 4)
        exp_ref_tokens = set(t for t in _simple_tokens(expected_explanation) if len(t) >= 4)
        exp_act_tokens = set(t for t in _simple_tokens(actual_explanation) if len(t) >= 4)

        if source_tokens and exp_ref_tokens:
            ref_cited = exp_ref_tokens & source_tokens
            act_cited = exp_act_tokens & source_tokens
            if ref_cited:
                evidence_overlap = float(len(ref_cited & act_cited) / len(ref_cited))
            else:
                evidence_overlap = float(
                    len(exp_ref_tokens & exp_act_tokens) / max(1, len(exp_ref_tokens))
                )
        elif exp_ref_tokens:
            evidence_overlap = float(
                len(exp_ref_tokens & exp_act_tokens) / max(1, len(exp_ref_tokens))
            )
        else:
            evidence_overlap = 0.0

        return {
            "is_live_geval": False,
            "geval_score": None,
            "band": None,
            "evaluation_mode": "offline_lexical_proxy",
            "token_f1": round(combined_f1, 4),
            "short_answer_f1": round(short_f1, 4),
            "explanation_f1": round(explanation_f1, 4),
            "exact_match": round(exact_match, 4),
            "evidence_overlap": round(evidence_overlap, 4),
            "reason": (
                "Offline lexical/citation proxy only (no LLM_API_KEY configured); "
                "NOT a JobResQA G-Eval LLM-judge score."
            ),
        }

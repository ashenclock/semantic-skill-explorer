"""Task C: Grounded Italian Résumé QA Engine with strict anti-leakage guardrails."""

from __future__ import annotations

import os
import re
from time import perf_counter
from typing import Literal

import httpx

from semantic_skill_explorer.data.cache import DEFAULT_CACHE_DIR, passage_encoding_text
from semantic_skill_explorer.models.base import (
    BaseRetriever,
    normalize_italian,
    tokenize_italian_safe,
)
from semantic_skill_explorer.models.hybrid import HybridRRFRetriever
from semantic_skill_explorer.models.lexical import BM25Retriever
from semantic_skill_explorer.models.local_llm import LocalLLMEngine
from semantic_skill_explorer.models.neural import DenseBiEncoderRetriever
from semantic_skill_explorer.schemas import PassageRecord, QAExample, QAResult

FORBIDDEN_QA_FIELDS: tuple[str, ...] = ("short_answer", "explanation", "notes")
FORBIDDEN_SECTIONS: frozenset[str] = frozenset(
    {"SHORT_ANSWER", "EXPLANATION", "NOTES", "REFERENCE", "GROUND_TRUTH"}
)

# Avature JobResQA exact prompt structure (## Short Answer / ## Explanation)
SYSTEM_PROMPT_QA = (
    "You are an expert Italian HR assistant answering questions strictly from the provided "
    "candidate résumé and optional job description. Base your answer ONLY on explicit textual "
    "evidence in the provided context; never fabricate qualifications or infer unstated facts. "
    "Respond in Italian using the exact two-section Markdown format:\n\n"
    "## Short Answer\n"
    "<concise, direct answer in Italian>\n\n"
    "## Explanation\n"
    "<brief explanation quoting or citing the supporting résumé passages>"
)

USER_MESSAGE_QA = (
    "### Job Description\n"
    "{jd}\n\n"
    "### Resume Context\n"
    "{resume_context}\n\n"
    "### Question\n"
    "{question}\n\n"
    "Provide your answer strictly in the required `## Short Answer` and `## Explanation` format."
)

_YES_NO_PREFIXES: tuple[str, ...] = (
    "ha ",
    "possiede ",
    "conosce ",
    "dispone ",
    "soddisfa ",
    "rispetta ",
    "è ",
    "e' ",
    "può ",
    "sa ",
    "esiste ",
    "risulta ",
    "il candidato ha",
    "la candidata ha",
    "il candidato possiede",
    "la candidata possiede",
    "il candidato conosce",
    "la candidata conosce",
    "il candidato soddisfa",
    "la candidata soddisfa",
)


class QALeakageError(ValueError):
    """Raised when forbidden JobResQA reference fields enter the QA retrieval index."""


def parse_qa_response(raw_text: str) -> tuple[str, str]:
    """Parse `## Short Answer` and `## Explanation` sections from an LLM response."""
    text = (raw_text or "").strip()
    short_match = re.search(
        r"##\s*Short\s*Answer\s*\n(.*?)(?=\n##\s*Explanation|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    expl_match = re.search(
        r"##\s*Explanation\s*\n(.*)\Z",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    short_ans = short_match.group(1).strip() if short_match else ""
    explanation = expl_match.group(1).strip() if expl_match else ""
    if not short_ans and text:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        short_ans = lines[0] if lines else ""
        explanation = " ".join(lines[1:]) if len(lines) > 1 else short_ans
    if not explanation:
        explanation = short_ans
    return short_ans, explanation


def _segment_resume_fallback(resume_id: str, text: str, max_chars: int = 450) -> list[PassageRecord]:
    """Lightweight paragraph/chunk splitter used when pre-segmented passages are not supplied."""
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", text or "") if b.strip()]
    if not raw_blocks and text.strip():
        raw_blocks = [text.strip()]

    passages: list[PassageRecord] = []
    cursor = 0
    idx = 0
    for block in raw_blocks:
        if len(block) <= max_chars:
            chunks = [block]
        else:
            sentences = re.split(r"(?<=[.!?;])\s+", block)
            chunks = []
            buf = ""
            for sent in sentences:
                if buf and len(buf) + 1 + len(sent) > max_chars:
                    chunks.append(buf.strip())
                    buf = sent
                else:
                    buf = f"{buf} {sent}".strip() if buf else sent
            if buf:
                chunks.append(buf.strip())

        for chunk in chunks:
            pos = text.find(chunk, cursor)
            start = pos if pos >= 0 else cursor
            end = start + len(chunk)
            cursor = end
            passages.append(
                PassageRecord(
                    passage_id=f"{resume_id}__p{idx:03d}",
                    resume_id=resume_id,
                    group_id=resume_id,
                    section="RESUME",
                    passage_index=idx,
                    text=chunk,
                    normalized_text=normalize_italian(chunk),
                    char_start=start,
                    char_end=end,
                    word_count=len(chunk.split()),
                    source="jobresqa",
                )
            )
            idx += 1
    return passages


def validate_no_reference_leakage(
    indexed_passages: list[PassageRecord],
    example: QAExample,
) -> None:
    """Assert that indexed QA passages contain ONLY résumé/JD text — never reference answers."""
    norm_resume = normalize_italian(example.resume)
    norm_jd = normalize_italian(example.jd)

    forbidden_payloads: list[tuple[str, str]] = []
    for field_name in FORBIDDEN_QA_FIELDS:
        raw_val = getattr(example, field_name, "")
        norm_val = normalize_italian(raw_val)
        if not norm_val:
            continue
        # Only flag as leakage if the reference string is NOT legitimately verbatim in resume/JD
        if len(norm_val) >= 15 and norm_val not in norm_resume and norm_val not in norm_jd:
            forbidden_payloads.append((field_name, norm_val))

    for p in indexed_passages:
        if p.section.upper() in FORBIDDEN_SECTIONS:
            raise QALeakageError(
                f"Passage '{p.passage_id}' has forbidden reference section '{p.section}'."
            )
        norm_p = normalize_italian(p.text)
        for field_name, ref_norm in forbidden_payloads:
            if ref_norm in norm_p:
                raise QALeakageError(
                    f"Reference leakage detected: field '{field_name}' appeared inside "
                    f"indexed passage '{p.passage_id}'."
                )


class ResumeQAEngine:
    """Task C Italian Résumé QA engine supporting Full Context, BM25-RAG, Dense-RAG, and Hybrid-RAG."""

    def __init__(
        self,
        dense_retriever: BaseRetriever | None = None,
        use_llm: bool = False,
        use_local_llm: bool = False,
        local_llm: LocalLLMEngine | None = None,
        local_llm_model: str | None = None,
        cache_dir: str | None = DEFAULT_CACHE_DIR,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        timeout_seconds: float = 30.0,
        max_new_tokens: int = 320,
    ) -> None:
        self._dense_retriever = dense_retriever
        self.use_llm = use_llm
        self.use_local_llm = use_local_llm or (local_llm is not None)
        self._local_llm = local_llm
        self.local_llm_model = local_llm_model
        self.cache_dir = cache_dir
        self.llm_api_key = (
            llm_api_key if llm_api_key is not None else os.getenv("LLM_API_KEY", "").strip()
        )
        self.llm_base_url = (
            llm_base_url
            if llm_base_url is not None
            else os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
        )
        self.llm_model = (
            llm_model if llm_model is not None else os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        )
        self.timeout_seconds = timeout_seconds
        self.max_new_tokens = max_new_tokens

    def build_qa_corpus(
        self,
        example: QAExample,
        passages: list[PassageRecord] | None = None,
        include_jd: bool = False,
    ) -> list[PassageRecord]:
        """Build the per-example retrieval corpus strictly from résumé passages (+ optional JD).

        Reference fields (`short_answer`, `explanation`, `notes`) are NEVER indexed.
        """
        if passages is not None:
            corpus = [p for p in passages if p.resume_id == example.resume_id]
        else:
            corpus = []

        if not corpus:
            corpus = _segment_resume_fallback(example.resume_id, example.resume)

        if include_jd and example.jd.strip():
            jd_passage = PassageRecord(
                passage_id=f"{example.resume_id}__jd_{example.jd_id}",
                resume_id=example.resume_id,
                group_id=example.resume_id,
                section="JOB_DESCRIPTION",
                passage_index=len(corpus),
                text=example.jd.strip(),
                normalized_text=normalize_italian(example.jd),
                char_start=0,
                char_end=len(example.jd.strip()),
                word_count=len(example.jd.split()),
                source="jobresqa",
            )
            corpus = [*corpus, jd_passage]

        validate_no_reference_leakage(corpus, example)
        return corpus

    def _get_dense_retriever(self) -> BaseRetriever:
        if self._dense_retriever is None:
            self._dense_retriever = DenseBiEncoderRetriever(
                model_name="italian_biencoder",
                cache_dir=self.cache_dir,
            )
        return self._dense_retriever

    def _get_local_llm(self) -> LocalLLMEngine:
        if self._local_llm is None:
            db_path = f"{self.cache_dir}/llm_cache.sqlite" if self.cache_dir else None
            self._local_llm = LocalLLMEngine(
                model_id=self.local_llm_model,
                cache_db_path=db_path,
                default_max_tokens=self.max_new_tokens,
            )
        return self._local_llm

    def _retrieve_context(
        self,
        question: str,
        corpus: list[PassageRecord],
        mode: Literal["full_context", "bm25_rag", "dense_rag", "hybrid_rag"],
        top_k: int,
    ) -> list[PassageRecord]:
        if mode == "full_context":
            return list(corpus)

        lookup = {p.passage_id: p for p in corpus}
        k = min(max(1, top_k), len(corpus))

        if mode == "bm25_rag":
            retriever: BaseRetriever = BM25Retriever().fit(corpus)
        elif mode == "dense_rag":
            retriever = self._get_dense_retriever().fit(corpus)
        elif mode == "hybrid_rag":
            retriever = HybridRRFRetriever(
                lexical_retriever=BM25Retriever(),
                dense_retriever=self._get_dense_retriever(),
            ).fit(corpus)
        else:
            raise ValueError(f"Unsupported QA mode: '{mode}'")

        hits = retriever.retrieve(question, top_k=k)
        return [lookup[h.passage_id] for h in hits if h.passage_id in lookup]

    def _extractive_answer(
        self,
        question: str,
        selected_passages: list[PassageRecord],
        jd: str,
    ) -> tuple[str, str]:
        """Deterministic offline Italian extractive QA baseline grounded in retrieved passages."""
        q_norm = normalize_italian(question)
        q_tokens = set(tokenize_italian_safe(question, remove_stopwords=True))

        candidate_sentences: list[tuple[float, str, PassageRecord]] = []
        for rank_idx, p in enumerate(selected_passages):
            raw_sents = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+|\n+", p.text) if s.strip()]
            if not raw_sents:
                raw_sents = [p.text.strip()]
            for sent in raw_sents:
                s_tokens = set(tokenize_italian_safe(sent, remove_stopwords=True))
                overlap = len(q_tokens & s_tokens)
                coverage = overlap / max(len(q_tokens), 1)
                # Slight boost for sentences with digits/years on quantitative questions
                num_bonus = (
                    0.15
                    if any(w in q_norm for w in ("quanti", "anni", "durata", "periodo", "quando"))
                    and re.search(r"\d", sent)
                    else 0.0
                )
                rank_bonus = 0.05 / (rank_idx + 1)
                score = coverage + num_bonus + rank_bonus
                candidate_sentences.append((score, sent, p))

        candidate_sentences.sort(key=lambda item: (-item[0], item[2].passage_id))

        is_yes_no = any(q_norm.startswith(prefix) for prefix in _YES_NO_PREFIXES)
        if not candidate_sentences:
            short_answer = "Non risultano evidenze sufficienti nel CV fornito."
            explanation = "Nessun passaggio pertinente è stato recuperato dal CV."
            return short_answer, explanation

        best_score, best_sent, _ = candidate_sentences[0]
        if is_yes_no:
            if best_score >= 0.20:
                short_answer = f"Sì. {best_sent[:220]}"
            else:
                short_answer = "Non risultano evidenze esplicite nel CV per confermare il requisito."
        else:
            if best_score >= 0.10:
                short_answer = best_sent[:240]
            else:
                short_answer = (
                    f"Informazione non dichiarata esplicitamente; passaggio più rilevante: "
                    f"{best_sent[:180]}"
                )

        citations = [
            f"[{p.passage_id} | {p.section}] {p.text[:200].strip()}"
            for p in selected_passages[:3]
        ]
        jd_note = (
            f" Contesto JD considerato ({len(jd.split())} parole)."
            if jd.strip()
            else ""
        )
        explanation = "Evidenze recuperate dal CV: " + " ; ".join(citations) + jd_note
        return short_answer, explanation

    def _format_user_prompt(
        self,
        question: str,
        selected_passages: list[PassageRecord],
        jd: str,
        max_jd_chars: int = 1200,
    ) -> str:
        resume_context = "\n\n".join(
            f"[{p.passage_id}]\n{passage_encoding_text(p, use_contextual=True)}"
            for p in selected_passages
        )
        jd_clean = (jd or "").strip()
        if len(jd_clean) > max_jd_chars:
            jd_clean = jd_clean[:max_jd_chars].rstrip() + "…"
        return USER_MESSAGE_QA.format(
            jd=jd_clean or "(Non fornita)",
            resume_context=resume_context,
            question=question.strip(),
        )

    def _local_llm_answer(
        self,
        question: str,
        selected_passages: list[PassageRecord],
        jd: str,
    ) -> tuple[str, str, str]:
        engine = self._get_local_llm()
        user_prompt = self._format_user_prompt(question, selected_passages, jd)
        gen = engine.generate(
            system_prompt=SYSTEM_PROMPT_QA,
            user_prompt=user_prompt,
            max_tokens=self.max_new_tokens,
            temperature=0.0,
        )
        short_ans, expl = parse_qa_response(gen.text)
        cache_tag = " [cached]" if gen.cache_hit else ""
        return short_ans, expl, f"{gen.backend}{cache_tag}"

    def _llm_answer(
        self,
        question: str,
        selected_passages: list[PassageRecord],
        jd: str,
    ) -> tuple[str, str]:
        user_prompt = self._format_user_prompt(question, selected_passages, jd, max_jd_chars=4000)
        url = f"{self.llm_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.llm_model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_QA},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        return parse_qa_response(content)

    def answer(
        self,
        example: QAExample,
        passages: list[PassageRecord] | None = None,
        mode: Literal["full_context", "bm25_rag", "dense_rag", "hybrid_rag"] = "bm25_rag",
        top_k: int = 4,
        include_jd: bool = False,
    ) -> QAResult:
        """Answer a JobResQA question grounded strictly in résumé passages (+ optional JD)."""
        start = perf_counter()
        corpus = self.build_qa_corpus(example=example, passages=passages, include_jd=include_jd)
        validate_no_reference_leakage(corpus, example)

        selected = self._retrieve_context(
            question=example.question,
            corpus=corpus,
            mode=mode,
            top_k=top_k,
        )
        validate_no_reference_leakage(selected, example)

        if self.use_local_llm:
            short_answer, explanation, backend = self._local_llm_answer(
                question=example.question,
                selected_passages=selected,
                jd=example.jd,
            )
        elif self.use_llm and self.llm_api_key:
            short_answer, explanation = self._llm_answer(
                question=example.question,
                selected_passages=selected,
                jd=example.jd,
            )
            backend = f"llm:{self.llm_model}"
        else:
            short_answer, explanation = self._extractive_answer(
                question=example.question,
                selected_passages=selected,
                jd=example.jd,
            )
            backend = "extractive_baseline"

        elapsed_ms = round((perf_counter() - start) * 1000.0, 3)
        return QAResult(
            example_id=example.example_id,
            resume_id=example.resume_id,
            question=example.question,
            mode=mode,
            short_answer=short_answer,
            explanation=explanation,
            retrieved_passage_ids=[p.passage_id for p in selected],
            latency_ms=elapsed_ms,
            backend=backend,
        )

    def answer_batch(
        self,
        examples: list[QAExample],
        passages: list[PassageRecord] | None = None,
        mode: Literal["full_context", "bm25_rag", "dense_rag", "hybrid_rag"] = "bm25_rag",
        top_k: int = 4,
        include_jd: bool = False,
    ) -> list[QAResult]:
        """Answer a batch of JobResQA examples sequentially."""
        return [
            self.answer(
                example=ex,
                passages=passages,
                mode=mode,
                top_k=top_k,
                include_jd=include_jd,
            )
            for ex in examples
        ]

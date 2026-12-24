"""Unit tests for contextual chunking, persistent embedding/LLM caches, and local LLM QA integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from semantic_skill_explorer.data.cache import (
    PersistentEmbeddingCache,
    PersistentLLMCache,
    compute_corpus_fingerprint,
)
from semantic_skill_explorer.data.preprocessing import enrich_passages_with_context, segment_resume
from semantic_skill_explorer.evaluation.geval import JobResQAGEvalEvaluator
from semantic_skill_explorer.models.base import BaseTextEncoder
from semantic_skill_explorer.models.local_llm import LocalLLMEngine, LocalLLMGeneration
from semantic_skill_explorer.models.neural import DenseBiEncoderRetriever
from semantic_skill_explorer.models.qa import QALeakageError, ResumeQAEngine
from semantic_skill_explorer.schemas import PassageRecord, QAExample


class _CountingDummyEncoder(BaseTextEncoder):
    """Deterministic lightweight encoder that counts calls to verify disk cache hits."""

    model_name = "dummy_encoder"
    model_name_or_path = "dummy/test-encoder-v1"

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.encode_calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.encode_calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            for ch_idx, ch in enumerate(txt.encode("utf-8")):
                out[i, (ch + ch_idx) % self.dim] += 1.0
            norm = float(np.linalg.norm(out[i]))
            if norm > 0:
                out[i] /= norm
        return out


class _StubLocalLLM:
    """In-memory stub simulating LocalLLMEngine with real SQLite cache backing."""

    def __init__(self, db_path: Path) -> None:
        self.cache = PersistentLLMCache(db_path)
        self.backend = "local_mlx:stub-qwen2.5-3b"
        self.model_id = "stub-qwen2.5-3b"
        self.uncached_calls = 0

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        bypass_cache: bool = False,
    ) -> LocalLLMGeneration:
        key = self.cache.make_key(
            backend="mlx",
            model_id=self.model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if not bypass_cache:
            hit = self.cache.get(key)
            if hit is not None:
                return LocalLLMGeneration(
                    text=hit["response_text"],
                    backend=self.backend,
                    model_id=self.model_id,
                    latency_ms=0.2,
                    cache_hit=True,
                    tokens_generated=hit["tokens_generated"],
                )

        self.uncached_calls += 1
        if "G-Eval" in system_prompt or "raw_score" in user_prompt:
            text = '{"raw_score": 8, "reason": "Risposta coerente e supportata dal CV."}'
        else:
            text = (
                "## Short Answer\nSì, il candidato ha coordinato un team di 6 sviluppatori.\n\n"
                "## Explanation\nIl passaggio ESPERIENZA cita esplicitamente il coordinamento del team."
            )
        self.cache.set(
            cache_key=key,
            backend="mlx",
            model_id=self.model_id,
            prompt_chars=len(system_prompt) + len(user_prompt),
            response_text=text,
            latency_ms=120.0,
            tokens_generated=28,
        )
        return LocalLLMGeneration(
            text=text,
            backend=self.backend,
            model_id=self.model_id,
            latency_ms=120.0,
            cache_hit=False,
            tokens_generated=28,
        )


def test_contextual_chunking_preserves_exact_character_spans() -> None:
    cv_text = (
        "ESPERIENZA PROFESSIONALE\n"
        "Responsabile Operations — [AZIENDA] (2020-2024)\n"
        "- Coordinamento di un team multidisciplinare di 8 risorse su progetti internazionali.\n"
        "- Risoluzione di criticità logistiche riducendo i tempi di consegna del 25%.\n\n"
        "ISTRUZIONE\n"
        "Laurea Magistrale in Ingegneria Gestionale — [UNIVERSITÀ] (2018)\n"
    )
    passages = segment_resume(resume_id="cv_ctx_01", text=cv_text, group_id="g1")
    assert len(passages) >= 2
    for p in passages:
        assert cv_text[p.char_start : p.char_end] == p.text
        assert p.contextual_text.startswith(f"[SEZIONE: {p.section}")
        assert p.text in p.contextual_text

    exp_passages = [p for p in passages if p.section == "ESPERIENZA"]
    assert any("CONTESTO:" in p.contextual_text for p in exp_passages)

    # Idempotent enrichment
    re_enriched = enrich_passages_with_context(passages)
    assert [p.contextual_text for p in re_enriched] == [p.contextual_text for p in passages]


def test_persistent_embedding_cache_exact_and_subset_hits(tmp_path: Path) -> None:
    passages = [
        PassageRecord(
            passage_id=f"r{i // 2}_p{i:03d}",
            resume_id=f"r{i // 2}",
            group_id=f"g{i // 2}",
            section="ESPERIENZA",
            passage_index=i,
            text=f"Esperienza operativa numero {i} con gestione progetto e coordinamento team.",
            normalized_text=f"esperienza operativa numero {i} con gestione progetto e coordinamento team",
            contextual_text=f"[SEZIONE: ESPERIENZA] Esperienza operativa numero {i} con gestione progetto e coordinamento team.",
            char_start=0,
            char_end=10,
            word_count=10,
        )
        for i in range(6)
    ]

    enc1 = _CountingDummyEncoder()
    r1 = DenseBiEncoderRetriever(
        encoder=enc1,
        model_name="dummy_dense",
        cache_dir=tmp_path,
        min_cache_passages=1,
    )
    r1.fit(passages)
    assert enc1.encode_calls == 1
    assert r1.last_fit_cache_hit is False

    # Second retriever on same corpus loads strictly from disk with 0 encode calls
    enc2 = _CountingDummyEncoder()
    r2 = DenseBiEncoderRetriever(
        encoder=enc2,
        model_name="dummy_dense",
        cache_dir=tmp_path,
        min_cache_passages=1,
    )
    r2.fit(passages)
    assert enc2.encode_calls == 0
    assert r2.last_fit_cache_hit is True

    # Subset lookup (single résumé of 2 passages) ALSO hits the precomputed full-corpus cache!
    enc3 = _CountingDummyEncoder()
    r3 = DenseBiEncoderRetriever(
        encoder=enc3,
        model_name="dummy_dense",
        cache_dir=tmp_path,
        min_cache_passages=1,
    )
    r3.fit(passages[:2])
    assert enc3.encode_calls == 0
    assert r3.last_fit_cache_hit is True

    # Fingerprint changes if text changes -> no stale hit
    modified = [passages[0].model_copy(update={"contextual_text": "[SEZIONE: ISTRUZIONE] Nuovo testo"})]
    assert compute_corpus_fingerprint(modified) != compute_corpus_fingerprint(passages[:1])
    cache_mgr = PersistentEmbeddingCache(tmp_path)
    assert cache_mgr.load_subset_embeddings(modified, "dummy_dense", enc1.model_name_or_path) is None


def test_sqlite_llm_cache_and_qa_local_llm_integration(tmp_path: Path) -> None:
    db_path = tmp_path / "llm_cache.sqlite"
    stub_llm = _StubLocalLLM(db_path)

    example = QAExample(
        example_id="ex_001",
        resume_id="r_001",
        jd_id="jd_001",
        resume=(
            "ESPERIENZA\n"
            "Tech Lead — [AZIENDA] (2021-2025)\n"
            "Ho coordinato un team di 6 sviluppatori Python su architetture cloud."
        ),
        jd="Cerchiamo un Tech Lead con esperienza di coordinamento team.",
        question="Il candidato ha coordinato un team di sviluppatori?",
        short_answer="Sì, ha coordinato 6 sviluppatori.",
        explanation="Nel CV è indicato il coordinamento di un team di 6 sviluppatori Python.",
        complexity_level="Basic",
    )
    passages = segment_resume(resume_id=example.resume_id, text=example.resume, group_id="g1")

    engine = ResumeQAEngine(
        use_local_llm=True,
        local_llm=stub_llm,  # type: ignore[arg-type]
        cache_dir=str(tmp_path),
    )

    first = engine.answer(example, passages=passages, mode="bm25_rag", top_k=2)
    assert stub_llm.uncached_calls == 1
    assert "local_mlx:stub-qwen2.5-3b" in first.backend
    assert "[cached]" not in first.backend
    assert "6 sviluppatori" in first.short_answer

    # Second identical call MUST hit SQLite cache (zero extra LLM generation!)
    second = engine.answer(example, passages=passages, mode="bm25_rag", top_k=2)
    assert stub_llm.uncached_calls == 1
    assert "[cached]" in second.backend
    assert second.short_answer == first.short_answer

    # Local G-Eval judge also caches cleanly
    geval = JobResQAGEvalEvaluator()
    g1 = geval.evaluate_with_local_llm(
        local_llm=stub_llm,
        question=example.question,
        job_description=example.jd,
        resume=example.resume,
        expected_short_answer=example.short_answer,
        expected_explanation=example.explanation,
        actual_short_answer=first.short_answer,
        actual_explanation=first.explanation,
    )
    assert g1["is_live_geval"] is True
    assert g1["judge_source"] == "local_llm"
    assert g1["geval_score"] == pytest.approx(0.8)
    assert g1["cache_hit"] is False

    g2 = geval.evaluate_with_local_llm(
        local_llm=stub_llm,
        question=example.question,
        job_description=example.jd,
        resume=example.resume,
        expected_short_answer=example.short_answer,
        expected_explanation=example.explanation,
        actual_short_answer=first.short_answer,
        actual_explanation=first.explanation,
    )
    assert g2["cache_hit"] is True
    assert stub_llm.uncached_calls == 2

    # Anti-leakage guard still blocks reference explanations
    leaked = [
        passages[0].model_copy(
            update={
                "text": "Nel CV è indicato il coordinamento di un team di 6 sviluppatori Python.",
                "section": "EXPLANATION",
            }
        )
    ]
    with pytest.raises(QALeakageError):
        engine.answer(example, passages=leaked, mode="bm25_rag")


def test_local_llm_engine_key_determinism(tmp_path: Path) -> None:
    db_path = tmp_path / "keys.sqlite"
    cache = PersistentLLMCache(db_path)
    k1 = cache.make_key(
        backend="mlx",
        model_id="mlx-community/Qwen2.5-3B-Instruct-4bit",
        system_prompt="sys",
        user_prompt="user",
        max_tokens=128,
        temperature=0.0,
    )
    k2 = cache.make_key(
        backend="mlx",
        model_id="mlx-community/Qwen2.5-3B-Instruct-4bit",
        system_prompt="sys",
        user_prompt="user",
        max_tokens=128,
        temperature=0.0,
    )
    k3 = cache.make_key(
        backend="mlx",
        model_id="mlx-community/Qwen2.5-3B-Instruct-4bit",
        system_prompt="sys",
        user_prompt="user_different",
        max_tokens=128,
        temperature=0.0,
    )
    assert k1 == k2
    assert k1 != k3
    assert LocalLLMEngine is not None
    assert (
        LocalLLMEngine._clean_generated_text("<think>internal reasoning</think>\n## Short Answer\nSì.")
        == "## Short Answer\nSì."
    )


def test_query_vector_and_pair_score_caches_prevent_repeat_inference(tmp_path: Path) -> None:
    from semantic_skill_explorer.data.cache import PersistentPairScoreCache
    from semantic_skill_explorer.models.neural import CrossEncoderReranker

    passages = [
        PassageRecord(
            passage_id="r1_p000",
            resume_id="r1",
            group_id="g1",
            section="ESPERIENZA",
            passage_index=0,
            text="Coordinamento team di sviluppo software.",
            normalized_text="coordinamento team di sviluppo software",
            contextual_text="[SEZIONE: ESPERIENZA] Coordinamento team di sviluppo software.",
            char_start=0,
            char_end=39,
            word_count=5,
        )
    ]

    # Query vector cache: second retriever with fresh encoder performs ZERO query encodes
    enc1 = _CountingDummyEncoder()
    r1 = DenseBiEncoderRetriever(encoder=enc1, model_name="qtest", cache_dir=tmp_path, min_cache_passages=1)
    r1.fit(passages)
    s1 = r1.score_passages("leadership e coordinamento team")
    assert enc1.encode_calls == 2  # 1 passage fit + 1 query encode

    enc2 = _CountingDummyEncoder()
    r2 = DenseBiEncoderRetriever(encoder=enc2, model_name="qtest", cache_dir=tmp_path, min_cache_passages=1)
    r2.fit(passages)
    s2 = r2.score_passages("leadership e coordinamento team")
    assert enc2.encode_calls == 0  # 100% cache hit for BOTH passages AND query!
    assert np.allclose(s1, s2)

    # Cross-Encoder pair score SQLite cache: pre-populated pairs never even load the model!
    pair_cache = PersistentPairScoreCache(tmp_path)
    reranker = CrossEncoderReranker(
        model_name_or_path="mock/cross-encoder-v1",
        cache_dir=tmp_path,
        apply_sigmoid=True,
    )
    pair_cache.set_many(
        "mock/cross-encoder-v1|sig=1",
        {("leadership", "Coordinamento team di sviluppo software."): 0.91},
    )
    scores = reranker.score_pairs([("leadership", "Coordinamento team di sviluppo software.")])
    assert reranker.last_cache_hits == 1
    assert reranker.last_uncached_count == 0
    assert scores[0] == pytest.approx(0.91, abs=1e-5)


def test_portable_cache_model_id_and_best_small_sota_manifest(tmp_path: Path) -> None:
    import json

    from semantic_skill_explorer.models.registry import build_retriever

    passages = [
        PassageRecord(
            passage_id="cv1_p000",
            resume_id="cv1",
            group_id="g1",
            section="ESPERIENZA",
            passage_index=0,
            text="Ho guidato un team di cinque sviluppatori su progetti cloud.",
            normalized_text="ho guidato un team di cinque sviluppatori su progetti cloud",
            contextual_text="[SEZIONE: ESPERIENZA] Ho guidato un team di cinque sviluppatori su progetti cloud.",
            char_start=0,
            char_end=60,
            word_count=10,
        )
    ]

    # Simulate saving cache on Linux (/content/...) and loading on macOS (/Users/...)
    enc_colab = _CountingDummyEncoder()
    enc_colab.model_name_or_path = "/content/semantic-skill-explorer/models/checkpoints/best_small_sota"  # type: ignore[assignment]
    r_colab = DenseBiEncoderRetriever(
        encoder=enc_colab,
        model_name="best_small_sota",
        cache_model_id="best_small_sota",
        cache_dir=tmp_path,
        min_cache_passages=1,
    )
    r_colab.fit(passages)
    assert enc_colab.encode_calls == 1

    enc_mac = _CountingDummyEncoder()
    enc_mac.model_name_or_path = "/Users/antonio/Desktop/semantic-skill-explorer/models/checkpoints/best_small_sota"  # type: ignore[assignment]
    r_mac = DenseBiEncoderRetriever(
        encoder=enc_mac,
        model_name="best_small_sota",
        cache_model_id="best_small_sota",
        cache_dir=tmp_path,
        min_cache_passages=1,
    )
    r_mac.fit(passages)
    assert enc_mac.encode_calls == 0
    assert r_mac.last_fit_cache_hit is True

    # Verify registry resolves best_small_sota from sota_selection_manifest.json
    sota_dir = tmp_path / "best_small_sota"
    sota_dir.mkdir(parents=True, exist_ok=True)
    (sota_dir / "sota_selection_manifest.json").write_text(
        json.dumps(
            {
                "model_name": "finetuned_e5_base_hardneg_278m",
                "base_model": "intfloat/multilingual-e5-base",
                "query_prefix": "query: ",
                "passage_prefix": "passage: ",
                "max_seq_length": 256,
            }
        ),
        encoding="utf-8",
    )
    ret = build_retriever(
        "best_small_sota",
        checkpoint_dir=tmp_path,
        cache_dir=tmp_path,
        preferred_device="cpu",
    )
    assert isinstance(ret, DenseBiEncoderRetriever)
    assert ret._encoder_cache_id() == "best_small_sota"
    assert ret.encoder.query_prefix == "query: "  # type: ignore[attr-defined]
    assert ret.encoder.passage_prefix == "passage: "  # type: ignore[attr-defined]
    assert str(sota_dir) in ret.encoder.model_name_or_path  # type: ignore[attr-defined]

"""Unit and integration smoke tests for NLP models, retrieval, MLX/CUDA backends, contrastive training, and QA."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from gensim.models import KeyedVectors
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import BertConfig, BertModel, BertTokenizerFast

from semantic_skill_explorer.models.base import (
    BaseTextEncoder,
    LocalVectorIndex,
    cosine_similarity_matrix,
    normalize_italian,
)
from semantic_skill_explorer.models.contrastive import (
    ContrastiveTrainConfig,
    build_verified_contrastive_pairs,
    train_contrastive_biencoder,
)
from semantic_skill_explorer.models.hardware import (
    detect_hardware,
    measure_compute,
    resolve_mixed_precision,
)
from semantic_skill_explorer.models.hybrid import (
    HybridRRFRetriever,
    reciprocal_rank_fusion,
)
from semantic_skill_explorer.models.lexical import (
    BM25Retriever,
    ExactKeywordMatcher,
    TfidfCosineMatcher,
)
from semantic_skill_explorer.models.mlx_backend import (
    MLXDenseRetriever,
    MLXEmbeddingEncoder,
    is_mlx_available,
    mlx_cosine_similarity,
)
from semantic_skill_explorer.models.neural import (
    CrossEncoderReranker,
    DenseBiEncoderRetriever,
    SentenceTransformerEncoder,
)
from semantic_skill_explorer.models.qa import (
    QALeakageError,
    ResumeQAEngine,
    parse_qa_response,
    validate_no_reference_leakage,
)
from semantic_skill_explorer.models.registry import (
    RESEARCH_MODELS,
    UNIVERSITY_MODELS,
    build_retriever,
    get_model_track,
)
from semantic_skill_explorer.models.word2vec import (
    IN_DOMAIN_SMOKE_PROVENANCE,
    IN_DOMAIN_SMOKE_WARNING,
    Word2VecRetriever,
)
from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    BehavioralIndicator,
    EvidenceScore,
    PassageRecord,
    QAExample,
    SkillDefinition,
)


class _DeterministicHashEncoder(BaseTextEncoder):
    """Fast offline deterministic bag-of-words projection encoder for testing dense pipelines."""

    model_name = "synthetic_hash_encoder"
    track = "research"

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for tok in normalize_italian(text).split():
                bucket = sum(ord(ch) * (i + 1) for i, ch in enumerate(tok)) % self.dim
                out[row_idx, bucket] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        safe = np.where(norms > 1e-12, norms, 1.0)
        return np.where(norms > 1e-12, out / safe, 0.0).astype(np.float32)


def _make_passage(pid: str, rid: str, text: str, section: str = "ESPERIENZA") -> PassageRecord:
    return PassageRecord(
        passage_id=pid,
        resume_id=rid,
        group_id=f"grp_{rid}",
        section=section,
        passage_index=0,
        text=text,
        normalized_text=normalize_italian(text),
        char_start=0,
        char_end=len(text),
        word_count=len(text.split()),
        source="jobresqa",
    )


@pytest.fixture
def sample_passages() -> list[PassageRecord]:
    return [
        _make_passage(
            "p1",
            "r1",
            "Ho coordinato un team multidisciplinare di sei sviluppatori per consegnare il progetto CRM in anticipo.",
        ),
        _make_passage(
            "p2",
            "r1",
            "Lavoro di squadra quotidiano con colleghi di marketing e prodotto, condividendo obiettivi comuni e feedback.",
        ),
        _make_passage(
            "p3",
            "r2",
            "Analisi dati con Python, SQL e modelli statistici predittivi per ridurre gli errori di fatturazione.",
        ),
        _make_passage(
            "p4",
            "r2",
            "Risoluzione di problemi complessi in produzione mediante debugging sistematico e root cause analysis.",
        ),
        _make_passage(
            "p5",
            "r3",
            "Gestione autonoma dell'archivio amministrativo e inserimento fatture elettroniche.",
        ),
    ]


@pytest.fixture
def teamwork_skill() -> SkillDefinition:
    return SkillDefinition(
        skill_id="skill_teamwork",
        esco_uri="http://data.europa.eu/esco/skill/teamwork-example",
        preferred_label_it="lavorare in gruppo",
        preferred_label_en="work in teams",
        esco_description_it="Collaborare efficacemente con altre persone verso un obiettivo condiviso.",
        alternative_labels_it=["lavoro di squadra", "collaborazione interfunzionale"],
        synonyms_it=["team multidisciplinare", "cooperazione"],
        psychological_construct="Interpersonal Collaboration & Collective Efficacy",
        custom_psychological_definition_it="Evidenza testuale di coordinamento, supporto reciproco e responsabilità condivisa.",
        behavioral_indicators=[
            BehavioralIndicator(
                indicator_id="ind_tw_1",
                label="coordinamento team",
                description="Coordinare colleghi o progetti condivisi",
                cue_phrases_it=["coordinato un team", "obiettivi comuni", "condividendo obiettivi"],
                evidence_type="both",
            )
        ],
        positive_examples_it=["Collaborato in un team multidisciplinare per raggiungere obiettivi condivisi."],
        negative_examples_it=["Gestione autonoma dell'archivio senza interazioni."],
    )


def _create_tiny_bert_dir(target_dir: Path) -> Path:
    cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    model = BertModel(cfg)
    model.save_pretrained(str(target_dir))

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.WordPieceTrainer(
        vocab_size=128,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
    )
    corpus = [
        "lavorare in gruppo lavoro di squadra team multidisciplinare coordinato progetto",
        "analisi dati python sql modelli statistici risoluzione problemi complessi",
        "gestione archivio amministrativo fatture elettroniche esperienza milano",
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    hf_tok = BertTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    hf_tok.save_pretrained(str(target_dir))
    return target_dir


# ---------------------------------------------------------------------------
# 1. Cosine Similarity & LocalVectorIndex
# ---------------------------------------------------------------------------


def test_cosine_similarity_handles_zero_vectors_without_nan() -> None:
    a = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float32)
    b = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    sim = cosine_similarity_matrix(a, b)

    assert sim.shape == (3, 3)
    assert not np.isnan(sim).any()
    assert not np.isinf(sim).any()
    assert np.isclose(sim[0, 0], 1.0)
    assert np.isclose(sim[0, 1], 0.0)
    assert np.isclose(sim[0, 2], 0.0)
    assert np.allclose(sim[1, :], 0.0)
    assert np.isclose(sim[2, 0], -1.0)


def test_cosine_similarity_raises_on_dim_mismatch_and_handles_empty() -> None:
    empty = np.zeros((0, 4), dtype=np.float32)
    non_empty = np.ones((2, 4), dtype=np.float32)
    assert cosine_similarity_matrix(empty, non_empty).shape == (0, 2)

    with pytest.raises(ValueError, match="Incompatible embedding dimensions"):
        cosine_similarity_matrix(np.ones((2, 3)), np.ones((2, 5)))


def test_local_vector_index_search_and_npz_persistence(tmp_path: Path) -> None:
    index = LocalVectorIndex()
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],  # tie with p_a -> tie-break by ID
            [0.0, 0.0, 0.0],  # zero vector safe
        ],
        dtype=np.float32,
    )
    index.add(
        ids=["p_b", "p_c", "p_a", "p_zero"],
        embeddings=vecs,
        metadata=[{"r": "1"}, {"r": "2"}, {"r": "3"}, {"r": "4"}],
    )
    hits = index.search(np.array([2.0, 0.0, 0.0], dtype=np.float32), top_k=3)
    assert [h[0] for h in hits] == ["p_a", "p_b", "p_c"]
    assert np.isclose(hits[0][1], 1.0)
    assert np.isclose(hits[1][1], 1.0)

    saved = index.save(tmp_path / "vec_cache.npz")
    loaded = LocalVectorIndex.load(saved)
    ids, mat = loaded.get_matrix()
    assert ids == ["p_b", "p_c", "p_a", "p_zero"]
    assert mat.shape == (4, 3)
    assert loaded.get_metadata("p_a") == {"r": "3"}
    assert loaded.search(np.array([0.0, 5.0, 0.0], dtype=np.float32), top_k=1)[0][0] == "p_c"


# ---------------------------------------------------------------------------
# 2. Lexical Models (ExactKeyword, TF-IDF, BM25)
# ---------------------------------------------------------------------------


def test_exact_keyword_matcher_ablation_and_normalized_scores(
    sample_passages: list[PassageRecord],
    teamwork_skill: SkillDefinition,
) -> None:
    matcher = ExactKeywordMatcher().fit(sample_passages)

    # In 'labels' mode, 'lavorare in gruppo' does NOT appear verbatim in p1/p2 (vocabulary mismatch!)
    preds_labels = matcher.predict_skill(sample_passages, teamwork_skill, query_mode="labels")
    assert all(0.0 <= p.score <= 1.0 for p in preds_labels)
    assert all(p.score == 0.0 for p in preds_labels)

    # In 'labels_synonyms' mode, 'lavoro di squadra' and 'team multidisciplinare' match p2 and p1!
    preds_syns = matcher.predict_skill(
        sample_passages, teamwork_skill, threshold=0.1, query_mode="labels_synonyms"
    )
    by_id = {p.passage_id: p for p in preds_syns}
    assert by_id["p2"].score > 0.0
    assert "lavoro di squadra" in by_id["p2"].matched_terms
    assert by_id["p1"].score > 0.0
    assert "team multidisciplinare" in by_id["p1"].matched_terms
    assert by_id["p5"].score == 0.0

    # In 'full_indicators' mode, cue phrases add extra matched terms
    preds_full = matcher.predict_skill(
        sample_passages, teamwork_skill, threshold=0.1, query_mode="full_indicators"
    )
    by_id_full = {p.passage_id: p for p in preds_full}
    assert "coordinato un team" in by_id_full["p1"].matched_terms
    assert "obiettivi comuni" in by_id_full["p2"].matched_terms
    assert all(0.0 <= p.score <= 1.0 for p in preds_full)


def test_tfidf_cosine_matcher_ranking_and_encode(sample_passages: list[PassageRecord]) -> None:
    matcher = TfidfCosineMatcher().fit(sample_passages)
    assert matcher.model_name == "tfidf_cosine"
    assert matcher.track == "university"

    hits = matcher.retrieve("Python SQL analisi dati modelli statistici", top_k=2)
    assert hits[0].passage_id == "p3"
    assert hits[0].score > hits[1].score

    vecs = matcher.encode(["Python SQL analisi dati", "lavoro di squadra"])
    assert vecs.shape[0] == 2
    assert vecs.shape[1] > 0
    assert vecs.dtype == np.float32


def test_bm25_retriever_ranking_and_unseen_passages(sample_passages: list[PassageRecord]) -> None:
    bm25 = BM25Retriever().fit(sample_passages)
    assert bm25.model_name == "bm25"
    assert bm25.track == "research"

    hits = bm25.retrieve("debugging sistematico problemi complessi produzione", top_k=2)
    assert hits[0].passage_id == "p4"
    assert hits[0].score > 0.0

    # Scoring unseen subset uses fitted IDF without crashing or leaking test IDF
    unseen = [_make_passage("u1", "r99", "Debugging sistematico in produzione su microservizi.")]
    ext_scores = bm25.score_passages("debugging produzione", passages=unseen)
    assert ext_scores.shape == (1,)
    assert ext_scores[0] > 0.0


# ---------------------------------------------------------------------------
# 3. Word2Vec CBOW vs Skip-gram & Corpus Provenance Warning
# ---------------------------------------------------------------------------


def test_word2vec_cbow_and_skipgram_small_corpus_warning(
    sample_passages: list[PassageRecord],
    tmp_path: Path,
) -> None:
    cbow = Word2VecRetriever(architecture="cbow", vector_size=32, min_count=1, epochs=10).fit(
        sample_passages
    )
    sg = Word2VecRetriever(architecture="skipgram", vector_size=32, min_count=1, epochs=10).fit(
        sample_passages
    )

    assert cbow.sg == 0
    assert cbow.model_name == "word2vec_cbow"
    assert cbow.track == "university"
    assert cbow.corpus_provenance == IN_DOMAIN_SMOKE_PROVENANCE
    assert cbow.robustness_warning == IN_DOMAIN_SMOKE_WARNING

    assert sg.sg == 1
    assert sg.model_name == "word2vec_skipgram"
    assert sg.corpus_provenance == IN_DOMAIN_SMOKE_PROVENANCE
    assert sg.robustness_warning == IN_DOMAIN_SMOKE_WARNING

    emb = cbow.encode(["lavoro di squadra", "parola_inesistente_xyz"])
    assert emb.shape == (2, 32)
    assert not np.isnan(emb).any()
    assert np.allclose(emb[1], 0.0)

    # External Italian corpus clears the small-corpus warning
    ext_corpus = tmp_path / "italian_wiki_sample.txt"
    ext_corpus.write_text(
        "Il lavoro di squadra migliora la collaborazione nel team.\n"
        "L'analisi dei dati con Python e SQL supporta le decisioni.\n" * 5,
        encoding="utf-8",
    )
    ext_w2v = Word2VecRetriever(
        architecture="skipgram",
        vector_size=16,
        min_count=1,
        epochs=5,
        external_italian_corpus_path=ext_corpus,
        pooling="mean",
    ).fit(sample_passages)
    assert ext_w2v.robustness_warning is None
    assert "external_italian_corpus:" in ext_w2v.corpus_provenance

    # Pretrained word2vec format vectors also clear the small-corpus warning
    kv = KeyedVectors(vector_size=8)
    kv.add_vectors(
        ["team", "squadra", "python", "sql"],
        np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0.9, 0.1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0.9, 0.1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        ),
    )
    kv_path = tmp_path / "pretrained_it.vec"
    kv.save_word2vec_format(str(kv_path), binary=False)
    pre_w2v = Word2VecRetriever(architecture="cbow", pretrained_vectors_path=kv_path).fit(
        sample_passages
    )
    assert pre_w2v.robustness_warning is None
    assert "pretrained_vectors:" in pre_w2v.corpus_provenance
    assert pre_w2v.vector_size == 8


# ---------------------------------------------------------------------------
# 4. Hybrid RRF & Cross-Encoder Reranking
# ---------------------------------------------------------------------------


def test_reciprocal_rank_fusion_math_and_tie_breaking() -> None:
    list_a = [
        EvidenceScore(passage_id="p1", resume_id="r1", score=9.0, rank=1, model_name="bm25"),
        EvidenceScore(passage_id="p2", resume_id="r1", score=5.0, rank=2, model_name="bm25"),
        EvidenceScore(passage_id="p3", resume_id="r2", score=1.0, rank=3, model_name="bm25"),
    ]
    list_b = [
        EvidenceScore(passage_id="p2", resume_id="r1", score=0.95, rank=1, model_name="dense"),
        EvidenceScore(passage_id="p1", resume_id="r1", score=0.80, rank=2, model_name="dense"),
    ]
    fused = reciprocal_rank_fusion([list_a, list_b], k=60)
    # p1 and p2 both have 1/61 + 1/62 and best_rank=1 -> tie breaks deterministically by passage_id ('p1' < 'p2')
    expected_top = (1.0 / 61.0) + (1.0 / 62.0)
    assert [f.passage_id for f in fused] == ["p1", "p2", "p3"]
    assert np.isclose(fused[0].score, expected_top)
    assert np.isclose(fused[1].score, expected_top)
    assert np.isclose(fused[2].score, 1.0 / 63.0)


def test_hybrid_rrf_retriever_with_reranker(sample_passages: list[PassageRecord]) -> None:
    lex = BM25Retriever()
    dense = DenseBiEncoderRetriever(
        encoder=_DeterministicHashEncoder(dim=32),
        model_name="synthetic_dense",
    )

    # Custom deterministic reranker promoting passages containing 'coordinato'
    reranker = CrossEncoderReranker(
        scorer_fn=lambda pairs: np.array(
            [0.99 if "coordinato" in doc.lower() else 0.25 for _, doc in pairs],
            dtype=np.float32,
        )
    )

    hybrid = HybridRRFRetriever(
        lexical_retriever=lex,
        dense_retriever=dense,
        reranker=reranker,
        rrf_k=60,
        rerank_top_n=3,
    ).fit(sample_passages)

    assert hybrid.model_name == "hybrid_rrf_rerank"
    hits = hybrid.retrieve("team multidisciplinare coordinato", top_k=3)
    assert hits[0].passage_id == "p1"
    assert np.isclose(hits[0].score, 0.99)


# ---------------------------------------------------------------------------
# 5. Apple MLX Backend & Fallback Behavior
# ---------------------------------------------------------------------------


def test_mlx_cosine_similarity_and_unavailable_fallback(
    sample_passages: list[PassageRecord],
    tmp_path: Path,
) -> None:
    a = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    b = np.array([[1.0, 2.0, 0.0], [-1.0, 0.5, 0.0]], dtype=np.float32)

    expected = cosine_similarity_matrix(a, b)
    actual = mlx_cosine_similarity(a, b)
    assert np.allclose(actual, expected, atol=1e-5)
    assert not np.isnan(actual).any()

    # Verify MLXDenseRetriever works with injected encoder + cache persistence
    cache_file = tmp_path / "mlx_cache.npz"
    retriever = MLXDenseRetriever(
        encoder=_DeterministicHashEncoder(dim=24),
        cache_path=cache_file,
    ).fit(sample_passages)
    assert cache_file.exists()
    hits = retriever.retrieve("Python SQL analisi dati", top_k=2)
    assert hits[0].passage_id == "p3"

    # Simulate non-Apple-Silicon machine (NVIDIA Linux/Windows) -> clean error message
    with patch(
        "semantic_skill_explorer.models.mlx_backend.is_mlx_embeddings_available",
        return_value=False,
    ):
        enc = MLXEmbeddingEncoder()
        with pytest.raises(RuntimeError, match="Apple MLX embedding backend is unavailable"):
            enc.encode(["test italiano"])

    assert isinstance(is_mlx_available(), bool)


# ---------------------------------------------------------------------------
# 6. Contrastive Verified-Pair Builder & Offline Training Smoke Test
# ---------------------------------------------------------------------------


def test_build_verified_contrastive_pairs_zero_leakage_and_no_unannotated_negatives(
    sample_passages: list[PassageRecord],
    teamwork_skill: SkillDefinition,
) -> None:
    annotations = [
        # Dev resume r1: explicit positive (p1) and explicit positive (p2)
        AnnotationRecord(
            annotation_id="a1",
            passage_id="p1",
            resume_id="r1",
            skill_id="skill_teamwork",
            label=1,
            evidence_explicitness="explicit",
            relevance_grade=2,
            label_source="human_gold",
            annotator_id="researcher_1",
        ),
        # Dev resume r2: ONLY p3 is explicitly annotated as negative (p4 is unannotated!)
        AnnotationRecord(
            annotation_id="a2",
            passage_id="p3",
            resume_id="r2",
            skill_id="skill_teamwork",
            label=0,
            evidence_explicitness="none",
            relevance_grade=0,
            label_source="human_gold",
            annotator_id="researcher_1",
        ),
        # Held-out test resume r3: MUST NEVER leak into pairs!
        AnnotationRecord(
            annotation_id="a3",
            passage_id="p5",
            resume_id="r3",
            skill_id="skill_teamwork",
            label=0,
            evidence_explicitness="none",
            relevance_grade=0,
            label_source="human_gold",
            annotator_id="researcher_1",
        ),
    ]

    dev_resume_ids = {"r1", "r2"}
    pairs = build_verified_contrastive_pairs(
        passages=sample_passages,
        skills=[teamwork_skill],
        annotations=annotations,
        allowed_resume_ids=dev_resume_ids,
        max_neg_per_pos=2,
        seed=42,
    )

    assert len(pairs) == 2
    assert all(p.resume_id in dev_resume_ids for p in pairs)
    assert all(p.resume_id != "r3" for p in pairs)
    # Unannotated passages p2 and p4 MUST NEVER appear as negatives
    pair_pids = {p.passage_id for p in pairs}
    assert pair_pids == {"p1", "p3"}
    pos_pairs = [p for p in pairs if p.pair_type == "verified_positive"]
    neg_pairs = [p for p in pairs if p.pair_type == "verified_negative"]
    assert len(pos_pairs) == 1 and pos_pairs[0].label == 1.0
    assert len(neg_pairs) == 1 and neg_pairs[0].label == 0.0


def test_verified_pairs_prefer_only_matching_reviewed_hard_negatives(
    sample_passages: list[PassageRecord],
    teamwork_skill: SkillDefinition,
) -> None:
    annotations = [
        AnnotationRecord(
            annotation_id=f"a{i}",
            passage_id=f"p{i}",
            resume_id="r1" if i <= 2 else "r2",
            skill_id=teamwork_skill.skill_id,
            label=1 if i == 1 else 0,
            evidence_explicitness="explicit" if i == 1 else "none",
            relevance_grade=2 if i == 1 else 0,
            label_source="silver_weak",
            annotator_id="panel",
        )
        for i in range(1, 5)
    ]
    contextual = sample_passages[0].model_copy(update={"contextual_text": "Résumé context"})
    pairs = build_verified_contrastive_pairs(
        passages=[contextual, *sample_passages[1:]],
        skills=[teamwork_skill],
        annotations=annotations,
        allowed_resume_ids={"r1", "r2"},
        max_neg_per_pos=2,
        use_contextual_text=True,
        hard_negative_pairs={
            ("p2", "another_skill"),
            ("p3", teamwork_skill.skill_id),
        },
        hard_negative_ratio=1.0,
    )

    assert len(pairs) == 3
    assert pairs[0].candidate_text == "Résumé context"
    assert pairs[1].passage_id == "p3"
    assert pairs[1].candidate_text == sample_passages[2].text


def test_neural_encoder_and_contrastive_training_smoke(
    sample_passages: list[PassageRecord],
    teamwork_skill: SkillDefinition,
    tmp_path: Path,
) -> None:
    tiny_model_dir = _create_tiny_bert_dir(tmp_path / "tiny_bert")

    # Test DenseBiEncoderRetriever + SentenceTransformerEncoder + cache
    cache_path = tmp_path / "dense_cache.npz"
    retriever = DenseBiEncoderRetriever(
        model_name_or_path=str(tiny_model_dir),
        model_name="italian_biencoder",
        preferred_device="cpu",
        batch_size=2,
        max_seq_length=64,
        local_files_only=True,
        cache_path=cache_path,
    ).fit(sample_passages)
    assert cache_path.exists()
    hits = retriever.retrieve("lavoro di squadra", top_k=2)
    assert len(hits) == 2

    # Build verified pairs and run 2-step contrastive smoke test
    annotations = [
        AnnotationRecord(
            annotation_id="a1",
            passage_id="p1",
            resume_id="r1",
            skill_id="skill_teamwork",
            label=1,
            label_source="human_gold",
            annotator_id="tester",
        ),
        AnnotationRecord(
            annotation_id="a2",
            passage_id="p2",
            resume_id="r1",
            skill_id="skill_teamwork",
            label=1,
            label_source="human_gold",
            annotator_id="tester",
        ),
        AnnotationRecord(
            annotation_id="a3",
            passage_id="p3",
            resume_id="r2",
            skill_id="skill_teamwork",
            label=0,
            label_source="human_gold",
            annotator_id="tester",
        ),
        AnnotationRecord(
            annotation_id="a4",
            passage_id="p4",
            resume_id="r2",
            skill_id="skill_teamwork",
            label=0,
            label_source="human_gold",
            annotator_id="tester",
        ),
    ]
    train_pairs = build_verified_contrastive_pairs(
        passages=sample_passages,
        skills=[teamwork_skill],
        annotations=annotations,
        allowed_resume_ids={"r1", "r2"},
        seed=42,
    )
    out_dir = tmp_path / "finetuned_ckpt"
    cfg = ContrastiveTrainConfig(
        base_model=str(tiny_model_dir),
        output_dir=str(out_dir),
        preferred_device="cpu",
        mixed_precision="fp32",
        batch_size=2,
        gradient_accumulation_steps=1,
        max_seq_length=64,
        gradient_checkpointing=True,
        epochs=2,
        max_steps=2,
        seed=42,
        local_files_only=True,
    )
    summary = train_contrastive_biencoder(
        train_pairs=train_pairs,
        val_pairs=train_pairs[:2],
        cfg=cfg,
        is_smoke_test=True,
    )

    assert summary.status == "smoke_test"
    assert summary.steps_completed == 2
    assert summary.train_pairs_count == 4
    assert summary.checkpoint_path is not None
    assert Path(summary.checkpoint_path).exists()
    assert summary.elapsed_seconds >= 0.0
    assert summary.peak_rss_mb is not None and summary.peak_rss_mb > 0.0

    # Verify saved checkpoint reloads cleanly via SentenceTransformerEncoder
    reloaded = SentenceTransformerEncoder(
        model_name_or_path=summary.checkpoint_path,
        preferred_device="cpu",
        local_files_only=True,
    )
    emb = reloaded.encode(["lavoro di squadra", "analisi dati python"])
    assert emb.shape == (2, 32)
    assert not np.isnan(emb).any()

    # Empty training pairs cleanly return 'skipped'
    skipped = train_contrastive_biencoder(train_pairs=[], val_pairs=[], cfg=cfg)
    assert skipped.status == "skipped"


# ---------------------------------------------------------------------------
# 7. Task C QA Engine & Anti-Leakage Guardrails
# ---------------------------------------------------------------------------


def test_resume_qa_engine_modes_and_anti_leakage() -> None:
    example = QAExample(
        example_id="qa_001",
        resume_id="res_001",
        jd_id="jd_001",
        resume=(
            "ESPERIENZA LAVORATIVA\n"
            "Data Analyst presso Alfa Srl (2021-2025). Sviluppo dashboard SQL e pipeline Python.\n\n"
            "ISTRUZIONE\n"
            "Laurea Magistrale in Statistica presso Università di Bologna."
        ),
        jd="Cerchiamo Data Analyst con esperienza in Python, SQL e visualizzazione dati.",
        question="Il candidato possiede esperienza con Python e SQL?",
        short_answer="Sì, ha usato Python e SQL come Data Analyst dal 2021 al 2025.",
        explanation="RISPOSTA_DI_RIFERIMENTO_SEGRETA_CHE_NON_DEVE_MAI_ENTRARE_NELL_INDICE.",
        notes="NOTA_INTERNA_ANNOTATORE_RISERVATA_NON_INDICIZZARE.",
        complexity_level="Basic",
    )

    engine = ResumeQAEngine(
        dense_retriever=DenseBiEncoderRetriever(
            encoder=_DeterministicHashEncoder(dim=32),
            model_name="synthetic_dense",
        )
    )

    corpus = engine.build_qa_corpus(example, include_jd=True)
    for p in corpus:
        assert "risposta_di_riferimento_segreta" not in normalize_italian(p.text)
        assert "nota_interna_annotatore" not in normalize_italian(p.text)

    for mode in ("full_context", "bm25_rag", "dense_rag", "hybrid_rag"):
        res = engine.answer(example, mode=mode, top_k=2)
        assert res.mode == mode
        assert res.backend == "extractive_baseline"
        assert res.short_answer.startswith("Sì")
        assert len(res.retrieved_passage_ids) >= 1
        assert res.latency_ms >= 0.0

    # Contaminating passages with reference explanation MUST raise QALeakageError
    leaked_passage = _make_passage(
        "p_leak",
        "res_001",
        "RISPOSTA_DI_RIFERIMENTO_SEGRETA_CHE_NON_DEVE_MAI_ENTRARE_NELL_INDICE.",
    )
    with pytest.raises(QALeakageError, match="Reference leakage detected"):
        engine.answer(example, passages=[leaked_passage], mode="bm25_rag")

    forbidden_section = _make_passage("p_sec", "res_001", "Python SQL", section="SHORT_ANSWER")
    with pytest.raises(QALeakageError, match="forbidden reference section"):
        validate_no_reference_leakage([forbidden_section], example)

    # Verify Avature Markdown response parser
    raw_llm = "## Short Answer\nSì, esperienza documentata in Python.\n\n## Explanation\nCitato in Esperienza Lavorativa."
    short_ans, expl = parse_qa_response(raw_llm)
    assert short_ans == "Sì, esperienza documentata in Python."
    assert expl == "Citato in Esperienza Lavorativa."


# ---------------------------------------------------------------------------
# 8. Hardware Detection & Model Registry
# ---------------------------------------------------------------------------


def test_hardware_detection_and_registry() -> None:
    snap_auto = detect_hardware("auto")
    assert snap_auto.selected_torch_device in ("cuda", "mps", "cpu")
    snap_cpu = detect_hardware("cpu")
    assert snap_cpu.selected_torch_device == "cpu"
    assert resolve_mixed_precision("cpu", "auto") == "fp32"
    assert resolve_mixed_precision("mps", "auto") == "fp32"

    with measure_compute("cpu") as stats:
        _ = sum(range(1000))
    assert stats.elapsed_seconds >= 0.0
    assert stats.peak_rss_mb > 0.0

    assert UNIVERSITY_MODELS == (
        "exact_keyword",
        "tfidf_cosine",
        "word2vec_cbow",
        "word2vec_skipgram",
    )
    assert RESEARCH_MODELS == (
        "best_small_sota",
        "bm25",
        "italian_biencoder",
        "multilingual_biencoder",
        "finetuned_italian_biencoder",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
        "mlx_embedding",
    )

    for name in UNIVERSITY_MODELS:
        assert get_model_track(name) == "university"
        model = build_retriever(name)
        assert model.model_name == name
        assert model.track == "university"

    for name in RESEARCH_MODELS:
        assert get_model_track(name) == "research"
        model = build_retriever(name)
        assert model.model_name == name
        assert model.track == "research"

    with pytest.raises(ValueError, match="Unknown model_name"):
        build_retriever("nonexistent_model_xyz")

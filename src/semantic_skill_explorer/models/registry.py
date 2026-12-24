"""Central model registry and factory for University and Research tracks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.models.base import BaseRetriever
from semantic_skill_explorer.models.hybrid import HybridRRFRetriever
from semantic_skill_explorer.models.lexical import (
    BM25Retriever,
    ExactKeywordMatcher,
    TfidfCosineMatcher,
)
from semantic_skill_explorer.models.mlx_backend import MLXDenseRetriever
from semantic_skill_explorer.models.neural import (
    CrossEncoderReranker,
    DenseBiEncoderRetriever,
)
from semantic_skill_explorer.models.word2vec import Word2VecRetriever
from semantic_skill_explorer.models.zero_shot_nli import ZeroShotNLIRetriever

UNIVERSITY_MODELS: tuple[str, ...] = (
    "exact_keyword",
    "tfidf_cosine",
    "word2vec_cbow",
    "word2vec_skipgram",
)

RESEARCH_MODELS: tuple[str, ...] = (
    "best_small_sota",
    "bm25",
    "italian_biencoder",
    "multilingual_biencoder",
    "finetuned_italian_biencoder",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
    "mlx_embedding",
)

OPTIONAL_RESEARCH_MODELS: tuple[str, ...] = ("zero_shot_nli",)

ALL_MODELS: tuple[str, ...] = UNIVERSITY_MODELS + RESEARCH_MODELS


def _load_best_small_sota_manifest(ckpt_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    sota_dir = ckpt_dir / "best_small_sota"
    manifest_path = sota_dir / "sota_selection_manifest.json"
    if not sota_dir.exists() or not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return sota_dir, payload
    except Exception:
        return None
    return None


def get_model_track(model_name: str) -> Literal["university", "research"]:
    """Return the experimental track (`university` or `research`) for a registered model."""
    if model_name in UNIVERSITY_MODELS:
        return "university"
    if model_name in RESEARCH_MODELS or model_name in OPTIONAL_RESEARCH_MODELS:
        return "research"
    raise ValueError(f"Unknown model_name '{model_name}'. Registered models: {ALL_MODELS}")


def build_retriever(
    model_name: str,
    config: dict[str, Any] | None = None,
    **kwargs: Any,
) -> BaseRetriever:
    """Instantiate any University or Research track retriever by canonical registry name."""
    cfg = config if config is not None else load_config()
    models_cfg = cfg.get("models", {})
    training_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("evaluation", {})
    cache_cfg = cfg.get("cache", {})
    w2v_cfg = models_cfg.get("word2vec", {})
    preferred_device = kwargs.pop("preferred_device", training_cfg.get("preferred_device", "auto"))
    default_cache_dir = (
        cache_cfg.get("dir", "data/cache") if cache_cfg.get("enabled", True) else None
    )
    default_use_contextual = bool(cache_cfg.get("use_contextual_chunks", True))

    if model_name == "exact_keyword":
        return ExactKeywordMatcher()

    if model_name == "tfidf_cosine":
        return TfidfCosineMatcher(**kwargs)

    if model_name in ("word2vec_cbow", "word2vec_skipgram"):
        arch: Literal["cbow", "skipgram"] = "cbow" if model_name == "word2vec_cbow" else "skipgram"
        params: dict[str, Any] = {
            "architecture": arch,
            "vector_size": w2v_cfg.get("vector_size", 100),
            "window": w2v_cfg.get("window", 5),
            "min_count": w2v_cfg.get("min_count", 2),
            "epochs": w2v_cfg.get("epochs", 15),
            "pretrained_vectors_path": w2v_cfg.get("pretrained_vectors_path"),
            "external_italian_corpus_path": w2v_cfg.get("external_italian_corpus_path"),
        }
        params.update(kwargs)
        return Word2VecRetriever(**params)

    if model_name == "bm25":
        return BM25Retriever(**kwargs)

    if model_name == "italian_biencoder":
        model_id = kwargs.pop(
            "model_name_or_path",
            models_cfg.get(
                "pretrained_italian_model",
                "nickprock/sentence-bert-base-italian-xxl-uncased",
            ),
        )
        kwargs.setdefault("cache_dir", default_cache_dir)
        kwargs.setdefault("use_contextual_text", default_use_contextual)
        return DenseBiEncoderRetriever(
            model_name_or_path=model_id,
            model_name="italian_biencoder",
            track="research",
            preferred_device=preferred_device,
            **kwargs,
        )

    if model_name == "multilingual_biencoder":
        model_id = kwargs.pop(
            "model_name_or_path",
            models_cfg.get(
                "pretrained_multilingual_model",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            ),
        )
        kwargs.setdefault("cache_dir", default_cache_dir)
        kwargs.setdefault("use_contextual_text", default_use_contextual)
        return DenseBiEncoderRetriever(
            model_name_or_path=model_id,
            model_name="multilingual_biencoder",
            track="research",
            preferred_device=preferred_device,
            **kwargs,
        )

    if model_name == "best_small_sota":
        ckpt_dir = Path(
            kwargs.pop("checkpoint_dir", None)
            or resolve_path(training_cfg.get("checkpoint_dir", "models/checkpoints"))
        )
        manifest_entry = _load_best_small_sota_manifest(ckpt_dir)
        kwargs.setdefault("cache_dir", default_cache_dir)
        kwargs.setdefault("use_contextual_text", default_use_contextual)
        if manifest_entry is not None:
            sota_dir, manifest = manifest_entry
            kwargs.setdefault("query_prefix", str(manifest.get("query_prefix", "")))
            kwargs.setdefault("passage_prefix", str(manifest.get("passage_prefix", "")))
            kwargs.setdefault("max_seq_length", int(manifest.get("max_seq_length", 256)))
            kwargs.setdefault("cache_model_id", "best_small_sota")
            return DenseBiEncoderRetriever(
                model_name_or_path=str(sota_dir),
                model_name="best_small_sota",
                track="research",
                preferred_device=preferred_device,
                **kwargs,
            )
        legacy_dir = ckpt_dir / "finetuned_italian_biencoder"
        fallback_model = (
            str(legacy_dir)
            if legacy_dir.exists()
            else models_cfg.get(
                "pretrained_italian_model",
                "nickprock/sentence-bert-base-italian-xxl-uncased",
            )
        )
        return DenseBiEncoderRetriever(
            model_name_or_path=fallback_model,
            model_name="best_small_sota",
            track="research",
            preferred_device=preferred_device,
            **kwargs,
        )

    if model_name == "finetuned_italian_biencoder":
        checkpoint_override = kwargs.pop("checkpoint_path", None) or kwargs.pop(
            "model_name_or_path", None
        )
        pretrained_it = models_cfg.get(
            "pretrained_italian_model",
            "nickprock/sentence-bert-base-italian-xxl-uncased",
        )
        if checkpoint_override is not None:
            model_id = str(checkpoint_override)
        else:
            ckpt_dir = resolve_path(training_cfg.get("checkpoint_dir", "models/checkpoints"))
            candidate = Path(ckpt_dir) / "finetuned_italian_biencoder"
            manifest_entry = _load_best_small_sota_manifest(Path(ckpt_dir))
            if candidate.exists():
                model_id = str(candidate)
            elif (
                manifest_entry is not None
                and manifest_entry[1].get("base_model") == pretrained_it
            ):
                model_id = str(manifest_entry[0])
                kwargs.setdefault("cache_model_id", "best_small_sota")
            else:
                model_id = pretrained_it
        kwargs.setdefault("cache_dir", default_cache_dir)
        kwargs.setdefault("use_contextual_text", default_use_contextual)
        return DenseBiEncoderRetriever(
            model_name_or_path=model_id,
            model_name="finetuned_italian_biencoder",
            track="research",
            preferred_device=preferred_device,
            **kwargs,
        )

    if model_name == "mlx_embedding":
        model_id = kwargs.pop(
            "model_name_or_path",
            models_cfg.get("mlx_embedding_model", "mlx-community/multilingual-e5-small-mlx"),
        )
        kwargs.setdefault("cache_dir", default_cache_dir)
        kwargs.setdefault("use_contextual_text", default_use_contextual)
        return MLXDenseRetriever(
            model_name_or_path=model_id,
            model_name="mlx_embedding",
            track="research",
            **kwargs,
        )

    if model_name == "zero_shot_nli":
        model_id = kwargs.pop(
            "model_name_or_path",
            models_cfg.get("zero_shot_nli_model", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"),
        )
        kwargs.setdefault("cache_dir", default_cache_dir)
        return ZeroShotNLIRetriever(
            model_name_or_path=model_id,
            preferred_device=preferred_device,
            **kwargs,
        )

    if model_name in ("hybrid_rrf", "hybrid_rrf_rerank"):
        lexical_retriever = kwargs.pop("lexical_retriever", None) or BM25Retriever()
        dense_retriever = kwargs.pop("dense_retriever", None) or DenseBiEncoderRetriever(
            model_name_or_path=models_cfg.get(
                "pretrained_italian_model",
                "nickprock/sentence-bert-base-italian-xxl-uncased",
            ),
            model_name="italian_biencoder",
            track="research",
            preferred_device=preferred_device,
            cache_dir=default_cache_dir,
            use_contextual_text=default_use_contextual,
        )
        rrf_k = kwargs.pop("rrf_k", eval_cfg.get("rrf_k", 60))
        reranker = kwargs.pop("reranker", None)
        if model_name == "hybrid_rrf_rerank" and reranker is None:
            reranker = CrossEncoderReranker(
                model_name_or_path=models_cfg.get(
                    "pretrained_reranker_model",
                    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                ),
                preferred_device=preferred_device,
                cache_dir=default_cache_dir,
            )
        return HybridRRFRetriever(
            lexical_retriever=lexical_retriever,
            dense_retriever=dense_retriever,
            reranker=reranker,
            rrf_k=rrf_k,
            model_name=model_name,
            track="research",
            **kwargs,
        )

    raise ValueError(f"Unknown model_name '{model_name}'. Registered models: {ALL_MODELS}")

#!/usr/bin/env python3
"""One-shot precomputation & caching script: contextual chunks, dense embeddings, and local LLM QA.

Run once via `make precompute` (or `.venv/bin/python scripts/precompute_cache.py`):
1. Enriches all processed Italian CV passages with structural contextual chunk headers
   (`[SEZIONE: ... | CONTESTO: ...]`) while preserving verbatim `text` and `char_start:char_end`.
2. Precomputes & caches dense embeddings to `data/cache/embeddings/` for all active dense/MLX models
   so Streamlit, QA, and experiments load vectors in milliseconds without re-encoding.
3. Warms up the hardware-matched local LLM (`mlx-community/Qwen2.5-3B-Instruct-4bit` on Apple M1/M2/M3
   8 GB or `Qwen/Qwen2.5-3B-Instruct` on NVIDIA CUDA), evaluates a stratified held-out JobResQA slice,
   and caches every generation + local G-Eval score in `data/cache/llm_cache.sqlite`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.cache import PersistentEmbeddingCache, PersistentLLMCache
from semantic_skill_explorer.data.preprocessing import enrich_passages_with_context
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.evaluation.geval import JobResQAGEvalEvaluator
from semantic_skill_explorer.models.hardware import detect_hardware, release_accelerator_cache
from semantic_skill_explorer.models.local_llm import LocalLLMEngine
from semantic_skill_explorer.models.mlx_backend import is_mlx_embeddings_available
from semantic_skill_explorer.models.qa import ResumeQAEngine
from semantic_skill_explorer.models.registry import build_retriever
from semantic_skill_explorer.schemas import PassageRecord, QAExample, ResumeRecord


def _select_stratified_test_qa(
    qa_examples: list[QAExample],
    test_resume_ids: set[str],
    limit: int,
) -> list[QAExample]:
    test_items = [ex for ex in qa_examples if ex.resume_id in test_resume_ids]
    if limit <= 0 or limit >= len(test_items):
        return test_items

    buckets: dict[str, list[QAExample]] = {"Basic": [], "Intermediate": [], "Complex": []}
    for ex in test_items:
        buckets.setdefault(ex.complexity_level, []).append(ex)

    selected: list[QAExample] = []
    idx = 0
    order = ["Basic", "Intermediate", "Complex"]
    while len(selected) < limit:
        added_any = False
        for level in order:
            items = buckets.get(level, [])
            if idx < len(items):
                selected.append(items[idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Precompute contextual chunks, dense embedding caches, and local LLM QA cache."
    )
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    parser.add_argument(
        "--qa-limit",
        type=int,
        default=12,
        help="Number of stratified held-out test QA examples to run & cache locally (0 = all).",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip dense embedding precomputation.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip local LLM QA warm-up and benchmark.",
    )
    parser.add_argument(
        "--skip-geval",
        action="store_true",
        help="Skip local LLM G-Eval scoring on the benchmark slice.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    hw = detect_hardware(cfg.get("training", {}).get("preferred_device", "auto"))
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    cache_cfg = cfg.get("cache", {})
    cache_dir = resolve_path(cache_cfg.get("dir", "data/cache"))
    results_dir = resolve_path(cfg["evaluation"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Hardware: {hw.platform} ({hw.architecture}) | Torch={hw.selected_torch_device} | MLX={hw.mlx_available} ===")

    # ------------------------------------------------------------------
    # 1. Contextual Chunking Enrichment (zero span mutation)
    # ------------------------------------------------------------------
    passages_path = processed_dir / "passages.json"
    resumes_path = processed_dir / "resumes.json"
    passages = [
        PassageRecord.model_validate(item)
        for item in json.loads(passages_path.read_text(encoding="utf-8"))
    ]
    resumes = {
        r.resume_id: r
        for r in (
            ResumeRecord.model_validate(item)
            for item in json.loads(resumes_path.read_text(encoding="utf-8"))
        )
    }

    t0 = perf_counter()
    enriched = enrich_passages_with_context(passages)
    # Verify exact char_start:char_end span invariant across every single passage
    for p in enriched:
        res = resumes.get(p.resume_id)
        if res is not None:
            assert res.text[p.char_start : p.char_end] == p.text, (
                f"Span mismatch on {p.passage_id}"
            )
    passages_path.write_text(
        json.dumps([p.model_dump() for p in enriched], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    ctx_count = sum(1 for p in enriched if "| CONTESTO:" in p.contextual_text)
    print(
        f"[1/3] Contextual chunking complete: {len(enriched)} passages enriched "
        f"({ctx_count} with role/org context headers, 100% span verified) in {(perf_counter() - t0):.2f}s"
    )

    # ------------------------------------------------------------------
    # 2. Precompute & Persist Dense Embeddings
    # ------------------------------------------------------------------
    embedding_timings: list[dict[str, Any]] = []
    if not args.skip_embeddings:
        models_to_cache = ["italian_biencoder", "multilingual_biencoder"]
        if is_mlx_embeddings_available():
            models_to_cache.insert(0, "mlx_embedding")
        ckpt_dir = resolve_path(cfg.get("training", {}).get("checkpoint_dir", "models/checkpoints"))
        if (ckpt_dir / "finetuned_italian_biencoder").exists():
            models_to_cache.append("finetuned_italian_biencoder")

        for model_name in models_to_cache:
            print(f"[2/3] Precomputing embeddings for '{model_name}' ({len(enriched)} passages)...", flush=True)
            t_cold = perf_counter()
            retriever = build_retriever(model_name, config=cfg, cache_dir=str(cache_dir))
            retriever.fit(enriched)
            cold_ms = round((perf_counter() - t_cold) * 1000.0, 2)
            was_hit = bool(getattr(retriever, "last_fit_cache_hit", False))

            # Verify instant reload from disk cache
            t_reload = perf_counter()
            verifier = build_retriever(model_name, config=cfg, cache_dir=str(cache_dir))
            verifier.fit(enriched)
            reload_ms = round((perf_counter() - t_reload) * 1000.0, 2)
            reload_hit = bool(getattr(verifier, "last_fit_cache_hit", False))

            row = {
                "model_name": model_name,
                "first_fit_ms": cold_ms,
                "first_fit_was_cache_hit": was_hit,
                "disk_reload_ms": reload_ms,
                "disk_reload_cache_hit": reload_hit,
            }
            embedding_timings.append(row)
            print(
                f"      -> {model_name}: first={cold_ms:.1f}ms (hit={was_hit}) | "
                f"cached reload={reload_ms:.1f}ms (hit={reload_hit})",
                flush=True,
            )
            del retriever, verifier
            release_accelerator_cache()

    emb_cache_summary = PersistentEmbeddingCache(cache_dir).summary()
    print(
        f"[2/3] Embedding cache ready: {len(emb_cache_summary['entries'])} cached matrices "
        f"({emb_cache_summary['total_mb']:.2f} MB) in {emb_cache_summary['cache_dir']}"
    )

    # ------------------------------------------------------------------
    # 3. Local LLM QA Warm-Up, Stratified Held-Out Benchmark & SQLite Cache
    # ------------------------------------------------------------------
    llm_report: dict[str, Any] = {"status": "skipped"}
    if not args.skip_llm:
        local_cfg = cfg.get("local_llm", {})
        llm_db = resolve_path(local_cfg.get("cache_db", str(cache_dir / "llm_cache.sqlite")))
        local_llm = LocalLLMEngine(
            preferred_backend=local_cfg.get("preferred_backend", "auto"),
            mlx_model_id=local_cfg.get("mlx_model", "mlx-community/Qwen3.5-4B-MLX-4bit"),
            torch_model_id=local_cfg.get("torch_model", "Qwen/Qwen3.5-4B"),
            cache_db_path=llm_db,
            default_max_tokens=int(local_cfg.get("max_new_tokens", 320)),
            default_temperature=float(local_cfg.get("temperature", 0.0)),
            enable_thinking=bool(local_cfg.get("enable_thinking", False)),
        )
        print(
            f"[3/3] Warming up local LLM: {local_llm.backend_label} (cache={llm_db})...",
            flush=True,
        )

        qa_examples = [
            QAExample.model_validate(item)
            for item in json.loads((processed_dir / "qa_examples.json").read_text(encoding="utf-8"))
        ]
        manifest = load_split_manifest(processed_dir / "splits.json")
        eval_slice = _select_stratified_test_qa(
            qa_examples,
            test_resume_ids=set(manifest.test_resume_ids),
            limit=args.qa_limit,
        )

        dense_for_qa = build_retriever("italian_biencoder", config=cfg, cache_dir=str(cache_dir))
        llm_qa = ResumeQAEngine(
            dense_retriever=dense_for_qa,
            use_local_llm=True,
            local_llm=local_llm,
            cache_dir=str(cache_dir),
            max_new_tokens=int(local_cfg.get("max_new_tokens", 320)),
        )
        extractive_qa = ResumeQAEngine(
            dense_retriever=dense_for_qa,
            use_local_llm=False,
            use_llm=False,
            cache_dir=str(cache_dir),
        )
        geval = JobResQAGEvalEvaluator()

        rows: list[dict[str, Any]] = []
        for idx, ex in enumerate(eval_slice, start=1):
            res_llm = llm_qa.answer(ex, passages=enriched, mode="hybrid_rag", top_k=4)
            # Measure cached repeat latency on the very first example
            cached_repeat_ms: float | None = None
            if idx == 1:
                res_repeat = llm_qa.answer(ex, passages=enriched, mode="hybrid_rag", top_k=4)
                cached_repeat_ms = res_repeat.latency_ms

            res_ext = extractive_qa.answer(ex, passages=enriched, mode="hybrid_rag", top_k=4)

            proxy_llm = geval.evaluate_offline_proxy(
                expected_short_answer=ex.short_answer,
                expected_explanation=ex.explanation,
                actual_short_answer=res_llm.short_answer,
                actual_explanation=res_llm.explanation,
                resume=ex.resume,
                job_description=ex.jd,
            )
            proxy_ext = geval.evaluate_offline_proxy(
                expected_short_answer=ex.short_answer,
                expected_explanation=ex.explanation,
                actual_short_answer=res_ext.short_answer,
                actual_explanation=res_ext.explanation,
                resume=ex.resume,
                job_description=ex.jd,
            )

            local_geval_llm: dict[str, Any] | None = None
            if not args.skip_geval:
                local_geval_llm = geval.evaluate_with_local_llm(
                    local_llm=local_llm,
                    question=ex.question,
                    job_description=ex.jd,
                    resume=ex.resume,
                    expected_short_answer=ex.short_answer,
                    expected_explanation=ex.explanation,
                    actual_short_answer=res_llm.short_answer,
                    actual_explanation=res_llm.explanation,
                )

            rows.append(
                {
                    "example_id": ex.example_id,
                    "resume_id": ex.resume_id,
                    "complexity_level": ex.complexity_level,
                    "question": ex.question,
                    "gold_short_answer": ex.short_answer,
                    "local_llm_short_answer": res_llm.short_answer,
                    "local_llm_explanation": res_llm.explanation,
                    "local_llm_backend": res_llm.backend,
                    "local_llm_latency_ms": res_llm.latency_ms,
                    "cached_repeat_latency_ms": cached_repeat_ms,
                    "local_llm_token_f1": proxy_llm["token_f1"],
                    "local_llm_short_f1": proxy_llm["short_answer_f1"],
                    "local_llm_evidence_overlap": proxy_llm["evidence_overlap"],
                    "extractive_token_f1": proxy_ext["token_f1"],
                    "extractive_short_f1": proxy_ext["short_answer_f1"],
                    "extractive_evidence_overlap": proxy_ext["evidence_overlap"],
                    "local_geval_score": local_geval_llm["geval_score"] if local_geval_llm else None,
                    "local_geval_band": local_geval_llm["band"] if local_geval_llm else None,
                    "local_geval_reason": local_geval_llm["reason"] if local_geval_llm else None,
                }
            )
            geval_str = (
                f" | Local G-Eval={local_geval_llm['geval_score']:.2f} ({local_geval_llm['band']})"
                if local_geval_llm
                else ""
            )
            print(
                f"   [{idx}/{len(eval_slice)}] ({ex.complexity_level}) "
                f"LLM F1={proxy_llm['token_f1']:.3f} vs Ext F1={proxy_ext['token_f1']:.3f} | "
                f"lat={res_llm.latency_ms:.0f}ms{geval_str}",
                flush=True,
            )

        n = max(1, len(rows))
        geval_vals = [r["local_geval_score"] for r in rows if r["local_geval_score"] is not None]
        llm_report = {
            "status": "real_executed",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "split": "test_heldout_stratified_slice",
            "num_examples": len(rows),
            "backend": local_llm.backend_label,
            "qa_mode": "hybrid_rag",
            "summary": {
                "local_llm_mean_token_f1": round(sum(r["local_llm_token_f1"] for r in rows) / n, 4),
                "local_llm_mean_short_f1": round(sum(r["local_llm_short_f1"] for r in rows) / n, 4),
                "local_llm_mean_evidence_overlap": round(
                    sum(r["local_llm_evidence_overlap"] for r in rows) / n, 4
                ),
                "extractive_mean_token_f1": round(sum(r["extractive_token_f1"] for r in rows) / n, 4),
                "extractive_mean_short_f1": round(sum(r["extractive_short_f1"] for r in rows) / n, 4),
                "extractive_mean_evidence_overlap": round(
                    sum(r["extractive_evidence_overlap"] for r in rows) / n, 4
                ),
                "mean_latency_ms": round(sum(r["local_llm_latency_ms"] for r in rows) / n, 1),
                "cached_repeat_latency_ms": rows[0]["cached_repeat_latency_ms"] if rows else None,
                "local_geval_mean_score": (
                    round(sum(geval_vals) / len(geval_vals), 4) if geval_vals else None
                ),
                "local_geval_note": (
                    f"Scored by local LLM judge ({local_llm.model_id}, judge_source='local_llm'); "
                    "not directly equivalent to frontier GPT-4o G-Eval."
                ),
            },
            "cache_stats": PersistentLLMCache(llm_db).stats(),
            "examples": rows,
        }

        out_path = results_dir / "local_llm_qa_benchmark.json"
        out_path.write_text(json.dumps(llm_report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[3/3] Saved local LLM QA benchmark -> {out_path}")
        print(json.dumps(llm_report["summary"], indent=2))

    # Persist unified cache manifest
    manifest_out = cache_dir / "cache_manifest.json"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(
        json.dumps(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "hardware": hw.model_dump(),
                "contextual_passages_count": len(enriched),
                "contextual_role_headers_count": ctx_count,
                "embedding_timings": embedding_timings,
                "embedding_cache": emb_cache_summary,
                "local_llm_benchmark_status": llm_report.get("status"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"=== Precomputation & Caching Complete ({manifest_out}) ===")


if __name__ == "__main__":
    main()

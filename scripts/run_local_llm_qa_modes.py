#!/usr/bin/env python3
"""Compare Local MLX LLM (`Qwen3.5-4B-MLX-4bit`) Task C QA modes on the exact same 12 stratified
held-out JobResQA test questions:
1. `extractive_hybrid_rag_k4` (deterministic baseline)
2. `qwen35_4b_hybrid_rag_k4` (100% SQLite cache hit!)
3. `qwen35_4b_hybrid_rag_k8` (contextual chunks top_k=8 -> fixes missing section misses)
4. `qwen35_4b_full_context` (capped safely at ~3,000 chars for M1 8 GB unified memory)

Every generation & local 4B G-Eval score is cached persistently in `data/cache/llm_cache.sqlite`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.cache import PersistentLLMCache
from semantic_skill_explorer.evaluation.geval import JobResQAGEvalEvaluator
from semantic_skill_explorer.models.hardware import release_accelerator_cache
from semantic_skill_explorer.models.local_llm import LocalLLMEngine
from semantic_skill_explorer.models.qa import (
    SYSTEM_PROMPT_QA,
    USER_MESSAGE_QA,
    ResumeQAEngine,
    parse_qa_response,
)
from semantic_skill_explorer.models.registry import build_retriever
from semantic_skill_explorer.schemas import PassageRecord, QAExample


def main() -> None:
    cfg = load_config("configs/default.yaml")
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    cache_dir = resolve_path(cfg.get("cache", {}).get("dir", "data/cache"))
    results_dir = resolve_path(cfg["evaluation"]["results_dir"])
    local_cfg = cfg.get("local_llm", {})
    llm_db = resolve_path(local_cfg.get("cache_db", str(cache_dir / "llm_cache.sqlite")))

    # Reuse the EXACT 12 stratified held-out example IDs from local_llm_qa_benchmark.json
    prev_report = json.loads((results_dir / "local_llm_qa_benchmark.json").read_text(encoding="utf-8"))
    target_ids = [ex["example_id"] for ex in prev_report["examples"]]

    qa_by_id = {
        ex.example_id: ex
        for ex in (
            QAExample.model_validate(item)
            for item in json.loads((processed_dir / "qa_examples.json").read_text(encoding="utf-8"))
        )
    }
    examples = [qa_by_id[eid] for eid in target_ids if eid in qa_by_id]
    passages = [
        PassageRecord.model_validate(item)
        for item in json.loads((processed_dir / "passages.json").read_text(encoding="utf-8"))
    ]

    dense = build_retriever("italian_biencoder", config=cfg, cache_dir=str(cache_dir))
    local_llm = LocalLLMEngine(
        preferred_backend=local_cfg.get("preferred_backend", "auto"),
        mlx_model_id=local_cfg.get("mlx_model", "mlx-community/Qwen3.5-4B-MLX-4bit"),
        torch_model_id=local_cfg.get("torch_model", "Qwen/Qwen3.5-4B"),
        cache_db_path=llm_db,
        default_max_tokens=int(local_cfg.get("max_new_tokens", 320)),
        default_temperature=0.0,
        enable_thinking=False,
    )
    qa_llm = ResumeQAEngine(
        dense_retriever=dense,
        use_local_llm=True,
        local_llm=local_llm,
        cache_dir=str(cache_dir),
        max_new_tokens=int(local_cfg.get("max_new_tokens", 320)),
    )
    qa_ext = ResumeQAEngine(
        dense_retriever=dense,
        use_local_llm=False,
        use_llm=False,
        cache_dir=str(cache_dir),
    )
    geval = JobResQAGEvalEvaluator()

    mode_records: dict[str, list[dict[str, Any]]] = {
        "extractive_hybrid_rag_k4": [],
        "qwen35_4b_hybrid_rag_k4": [],
        "qwen35_4b_hybrid_rag_k8": [],
        "qwen35_4b_full_context": [],
    }

    print(f"=== Running Local LLM QA Mode Comparison on {len(examples)} stratified held-out questions ===", flush=True)
    for idx, ex in enumerate(examples, start=1):
        # 1. Extractive k=4
        r_ext = qa_ext.answer(ex, passages=passages, mode="hybrid_rag", top_k=4)
        p_ext = geval.evaluate_offline_proxy(
            ex.short_answer, ex.explanation, r_ext.short_answer, r_ext.explanation, ex.resume, ex.jd
        )
        mode_records["extractive_hybrid_rag_k4"].append(
            {
                "example_id": ex.example_id,
                "complexity_level": ex.complexity_level,
                "token_f1": p_ext["token_f1"],
                "short_answer_f1": p_ext["short_answer_f1"],
                "evidence_overlap": p_ext["evidence_overlap"],
                "latency_ms": r_ext.latency_ms,
                "local_geval_score": None,
                "short_answer": r_ext.short_answer,
            }
        )

        # 2. Qwen3.5-4B hybrid_rag k=4 (should be instant SQLite cache hit!)
        r_k4 = qa_llm.answer(ex, passages=passages, mode="hybrid_rag", top_k=4)
        p_k4 = geval.evaluate_offline_proxy(
            ex.short_answer, ex.explanation, r_k4.short_answer, r_k4.explanation, ex.resume, ex.jd
        )
        g_k4 = geval.evaluate_with_local_llm(
            local_llm=local_llm,
            question=ex.question,
            job_description=ex.jd,
            resume=ex.resume,
            expected_short_answer=ex.short_answer,
            expected_explanation=ex.explanation,
            actual_short_answer=r_k4.short_answer,
            actual_explanation=r_k4.explanation,
        )
        mode_records["qwen35_4b_hybrid_rag_k4"].append(
            {
                "example_id": ex.example_id,
                "complexity_level": ex.complexity_level,
                "token_f1": p_k4["token_f1"],
                "short_answer_f1": p_k4["short_answer_f1"],
                "evidence_overlap": p_k4["evidence_overlap"],
                "latency_ms": r_k4.latency_ms,
                "local_geval_score": g_k4["geval_score"],
                "local_geval_band": g_k4["band"],
                "backend": r_k4.backend,
                "short_answer": r_k4.short_answer,
            }
        )

        # 3. Qwen3.5-4B hybrid_rag k=8
        r_k8 = qa_llm.answer(ex, passages=passages, mode="hybrid_rag", top_k=8)
        p_k8 = geval.evaluate_offline_proxy(
            ex.short_answer, ex.explanation, r_k8.short_answer, r_k8.explanation, ex.resume, ex.jd
        )
        g_k8 = geval.evaluate_with_local_llm(
            local_llm=local_llm,
            question=ex.question,
            job_description=ex.jd,
            resume=ex.resume,
            expected_short_answer=ex.short_answer,
            expected_explanation=ex.explanation,
            actual_short_answer=r_k8.short_answer,
            actual_explanation=r_k8.explanation,
        )
        mode_records["qwen35_4b_hybrid_rag_k8"].append(
            {
                "example_id": ex.example_id,
                "complexity_level": ex.complexity_level,
                "token_f1": p_k8["token_f1"],
                "short_answer_f1": p_k8["short_answer_f1"],
                "evidence_overlap": p_k8["evidence_overlap"],
                "latency_ms": r_k8.latency_ms,
                "local_geval_score": g_k8["geval_score"],
                "local_geval_band": g_k8["band"],
                "backend": r_k8.backend,
                "short_answer": r_k8.short_answer,
            }
        )

        # 4. Qwen3.5-4B full_context (safely capped at ~3,000 chars for M1 8 GB unified memory)
        full_cv_text = ex.resume.strip()[:3000]
        full_prompt = USER_MESSAGE_QA.format(
            jd=(ex.jd.strip()[:1000] if ex.jd.strip() else "(Non fornita)"),
            resume_context=full_cv_text,
            question=ex.question.strip(),
        )
        gen_fc = local_llm.generate(
            system_prompt=SYSTEM_PROMPT_QA,
            user_prompt=full_prompt,
            max_tokens=int(local_cfg.get("max_new_tokens", 320)),
            temperature=0.0,
        )
        fc_short, fc_expl = parse_qa_response(gen_fc.text)
        p_fc = geval.evaluate_offline_proxy(
            ex.short_answer, ex.explanation, fc_short, fc_expl, ex.resume, ex.jd
        )
        g_fc = geval.evaluate_with_local_llm(
            local_llm=local_llm,
            question=ex.question,
            job_description=ex.jd,
            resume=ex.resume,
            expected_short_answer=ex.short_answer,
            expected_explanation=ex.explanation,
            actual_short_answer=fc_short,
            actual_explanation=fc_expl,
        )
        mode_records["qwen35_4b_full_context"].append(
            {
                "example_id": ex.example_id,
                "complexity_level": ex.complexity_level,
                "token_f1": p_fc["token_f1"],
                "short_answer_f1": p_fc["short_answer_f1"],
                "evidence_overlap": p_fc["evidence_overlap"],
                "latency_ms": gen_fc.latency_ms,
                "local_geval_score": g_fc["geval_score"],
                "local_geval_band": g_fc["band"],
                "backend": f"{gen_fc.backend}{' [cached]' if gen_fc.cache_hit else ''}",
                "short_answer": fc_short,
            }
        )
        release_accelerator_cache()

        print(
            f"  [{idx:2d}/{len(examples)}] {ex.complexity_level:12s} | "
            f"Ext={p_ext['token_f1']:.3f} | "
            f"k4={p_k4['token_f1']:.3f} (G={g_k4['geval_score']:.1f}) | "
            f"k8={p_k8['token_f1']:.3f} (G={g_k8['geval_score']:.1f}) | "
            f"full={p_fc['token_f1']:.3f} (G={g_fc['geval_score']:.1f})",
            flush=True,
        )

    summary_rows: list[dict[str, Any]] = []
    for mode_name, recs in mode_records.items():
        n = max(1, len(recs))
        g_vals = [r["local_geval_score"] for r in recs if r["local_geval_score"] is not None]
        summary_rows.append(
            {
                "mode": mode_name,
                "n_examples": len(recs),
                "mean_token_f1": round(sum(r["token_f1"] for r in recs) / n, 4),
                "mean_short_answer_f1": round(sum(r["short_answer_f1"] for r in recs) / n, 4),
                "mean_evidence_overlap": round(sum(r["evidence_overlap"] for r in recs) / n, 4),
                "mean_local_geval": round(sum(g_vals) / len(g_vals), 4) if g_vals else None,
                "mean_latency_ms": round(sum(r["latency_ms"] for r in recs) / n, 1),
            }
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "real_executed",
        "backend": local_llm.backend_label,
        "split": "test_heldout_stratified_slice",
        "num_examples": len(examples),
        "judge_note": (
            "Local G-Eval scored by Qwen3.5-4B-MLX-4bit (judge_source='local_llm'); "
            "not directly equivalent to frontier GPT-4o G-Eval."
        ),
        "summary": summary_rows,
        "cache_stats": PersistentLLMCache(llm_db).stats(),
        "details": mode_records,
    }
    out_path = results_dir / "local_llm_qa_modes_comparison.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary_rows, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()

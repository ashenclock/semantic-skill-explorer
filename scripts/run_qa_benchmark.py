#!/usr/bin/env python3
"""Task C Benchmark: Compare full_context, bm25_rag, dense_rag, and hybrid_rag on held-out test QA.

Anti-leakage invariant:
- Evaluates strictly on `manifest.test_resume_ids` QA examples.
- NEVER exposes `short_answer`, `explanation`, or `notes` to the retriever (`ResumeQAEngine`
  enforces `validate_no_reference_leakage`).
- Uses authentic Avature JobResQA G-Eval when `LLM_API_KEY` + `--use-live-geval` are provided;
  otherwise reports transparent offline lexical/citation proxy metrics (`is_live_geval=False`,
  `geval_score=None`) without fabricating G-Eval scores.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.splits import load_split_manifest
from semantic_skill_explorer.evaluation.geval import JobResQAGEvalEvaluator
from semantic_skill_explorer.models.hardware import detect_hardware
from semantic_skill_explorer.models.qa import ResumeQAEngine
from semantic_skill_explorer.models.registry import build_retriever
from semantic_skill_explorer.schemas import PassageRecord, QAExample

logger = logging.getLogger(__name__)

QA_MODES: tuple[Literal["full_context", "bm25_rag", "dense_rag", "hybrid_rag"], ...] = (
    "full_context",
    "bm25_rag",
    "dense_rag",
    "hybrid_rag",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Task C Italian JobResQA benchmark on held-out test split."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip neural modes (dense_rag, hybrid_rag) and mark them pending.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of passages retrieved in RAG modes (default: 4).",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap on held-out test QA examples (default: all held-out test examples).",
    )
    parser.add_argument(
        "--include-jd",
        action="store_true",
        help="Include Job Description passage in the per-example retrieval corpus.",
    )
    parser.add_argument(
        "--use-llm-qa",
        action="store_true",
        help="Use OpenAI-compatible LLM for QA generation when LLM_API_KEY is set.",
    )
    parser.add_argument(
        "--use-live-geval",
        action="store_true",
        help="Use live OpenAI-compatible LLM-as-a-Judge G-Eval when LLM_API_KEY is set.",
    )
    return parser.parse_args(argv)


def run_qa_benchmark(
    config_path: str | Path | None = None,
    include_neural: bool = True,
    top_k: int = 4,
    max_examples: int | None = None,
    include_jd: bool = False,
    use_llm_qa: bool = False,
    use_live_geval: bool = False,
) -> dict[str, Any]:
    """Execute Task C QA benchmark across all 4 modes on the zero-leakage test split."""
    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"])
    results_dir = resolve_path(cfg["evaluation"].get("results_dir", "results/experiments"))
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_split_manifest(processed_dir / "splits.json")
    test_resume_set = set(manifest.test_resume_ids)

    raw_examples = json.loads((processed_dir / "qa_examples.json").read_text(encoding="utf-8"))
    all_examples = [QAExample.model_validate(item) for item in raw_examples]
    test_examples = [ex for ex in all_examples if ex.resume_id in test_resume_set]
    if max_examples is not None and max_examples > 0:
        test_examples = test_examples[:max_examples]

    raw_passages = json.loads((processed_dir / "passages.json").read_text(encoding="utf-8"))
    test_passages = [
        PassageRecord.model_validate(item)
        for item in raw_passages
        if item.get("resume_id") in test_resume_set
    ]

    dense_retriever = None
    neural_error: str | None = None
    if include_neural:
        try:
            dense_retriever = build_retriever("italian_biencoder", config=cfg)
        except Exception as exc:
            neural_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Could not initialize dense retriever for QA RAG: %s", neural_error)

    engine = ResumeQAEngine(dense_retriever=dense_retriever, use_llm=use_llm_qa)
    evaluator = JobResQAGEvalEvaluator()
    live_geval_active = bool(use_live_geval and evaluator.is_llm_configured)

    hw = detect_hardware(str(cfg["training"].get("preferred_device", "auto")))
    summary_rows: list[dict[str, Any]] = []
    detailed_by_mode: dict[str, list[dict[str, Any]]] = {}

    for mode in QA_MODES:
        needs_neural = mode in ("dense_rag", "hybrid_rag")
        if needs_neural and (not include_neural or dense_retriever is None):
            reason = (
                "Skipped (--fast / include_neural=False)."
                if not include_neural
                else f"Dense retriever unavailable ({neural_error})."
            )
            summary_rows.append(
                {
                    "mode": mode,
                    "execution_status": "pending",
                    "split": "test_heldout",
                    "label_source": "jobresqa_qa_gold",
                    "n_examples": len(test_examples),
                    "qa_backend": None,
                    "is_live_geval": False,
                    "mean_geval_score": None,
                    "mean_token_f1": None,
                    "mean_short_answer_f1": None,
                    "mean_explanation_f1": None,
                    "mean_exact_match": None,
                    "mean_evidence_overlap": None,
                    "mean_latency_ms": None,
                    "mean_retrieved_passages": None,
                    "notes": reason,
                }
            )
            detailed_by_mode[mode] = []
            continue

        mode_records: list[dict[str, Any]] = []
        by_complexity: dict[str, list[dict[str, Any]]] = defaultdict(list)

        try:
            for ex in test_examples:
                qa_res = engine.answer(
                    example=ex,
                    passages=test_passages,
                    mode=mode,
                    top_k=top_k,
                    include_jd=include_jd,
                )
                if live_geval_active:
                    eval_out = evaluator.evaluate_with_llm(
                        question=ex.question,
                        job_description=ex.jd,
                        resume=ex.resume,
                        expected_short_answer=ex.short_answer,
                        expected_explanation=ex.explanation,
                        actual_short_answer=qa_res.short_answer,
                        actual_explanation=qa_res.explanation,
                    )
                    offline_out = evaluator.evaluate_offline_proxy(
                        expected_short_answer=ex.short_answer,
                        expected_explanation=ex.explanation,
                        actual_short_answer=qa_res.short_answer,
                        actual_explanation=qa_res.explanation,
                        resume=ex.resume,
                        job_description=ex.jd,
                    )
                    eval_merged = {**offline_out, **eval_out}
                else:
                    eval_merged = evaluator.evaluate_offline_proxy(
                        expected_short_answer=ex.short_answer,
                        expected_explanation=ex.explanation,
                        actual_short_answer=qa_res.short_answer,
                        actual_explanation=qa_res.explanation,
                        resume=ex.resume,
                        job_description=ex.jd,
                    )

                rec = {
                    "example_id": ex.example_id,
                    "resume_id": ex.resume_id,
                    "complexity_level": ex.complexity_level,
                    "mode": mode,
                    "backend": qa_res.backend,
                    "latency_ms": qa_res.latency_ms,
                    "num_retrieved_passages": len(qa_res.retrieved_passage_ids),
                    "retrieved_passage_ids": qa_res.retrieved_passage_ids,
                    "predicted_short_answer": qa_res.short_answer,
                    "reference_short_answer": ex.short_answer,
                    **eval_merged,
                }
                mode_records.append(rec)
                by_complexity[ex.complexity_level].append(rec)
        except Exception as exc:
            logger.warning("QA mode %s failed gracefully: %s", mode, exc)
            summary_rows.append(
                {
                    "mode": mode,
                    "execution_status": "pending",
                    "split": "test_heldout",
                    "label_source": "jobresqa_qa_gold",
                    "n_examples": len(test_examples),
                    "qa_backend": None,
                    "is_live_geval": False,
                    "mean_geval_score": None,
                    "mean_token_f1": None,
                    "mean_short_answer_f1": None,
                    "mean_explanation_f1": None,
                    "mean_exact_match": None,
                    "mean_evidence_overlap": None,
                    "mean_latency_ms": None,
                    "mean_retrieved_passages": None,
                    "notes": f"Runtime fallback to pending ({type(exc).__name__}: {exc}).",
                }
            )
            detailed_by_mode[mode] = []
            continue

        n = max(1, len(mode_records))
        geval_vals = [r["geval_score"] for r in mode_records if r.get("geval_score") is not None]
        row: dict[str, Any] = {
            "mode": mode,
            "execution_status": "real_executed",
            "split": "test_heldout",
            "label_source": "jobresqa_qa_gold",
            "n_examples": len(mode_records),
            "qa_backend": mode_records[0]["backend"] if mode_records else None,
            "is_live_geval": live_geval_active,
            "mean_geval_score": (
                round(float(sum(geval_vals) / len(geval_vals)), 4) if geval_vals else None
            ),
            "mean_token_f1": round(sum(r["token_f1"] for r in mode_records) / n, 4),
            "mean_short_answer_f1": round(sum(r["short_answer_f1"] for r in mode_records) / n, 4),
            "mean_explanation_f1": round(sum(r["explanation_f1"] for r in mode_records) / n, 4),
            "mean_exact_match": round(sum(r["exact_match"] for r in mode_records) / n, 4),
            "mean_evidence_overlap": round(
                sum(r["evidence_overlap"] for r in mode_records) / n, 4
            ),
            "mean_latency_ms": round(sum(r["latency_ms"] for r in mode_records) / n, 3),
            "mean_retrieved_passages": round(
                sum(r["num_retrieved_passages"] for r in mode_records) / n, 2
            ),
            "notes": (
                "Evaluated with live Avature JobResQA G-Eval LLM judge."
                if live_geval_active
                else (
                    "Offline lexical/citation proxy (LLM_API_KEY unset or --use-live-geval not passed); "
                    "geval_score is explicitly None (not fabricated)."
                )
            ),
        }
        for comp_level in ("Basic", "Intermediate", "Complex"):
            comp_recs = by_complexity.get(comp_level, [])
            row[f"token_f1_{comp_level.lower()}"] = (
                round(sum(r["token_f1"] for r in comp_recs) / len(comp_recs), 4)
                if comp_recs
                else None
            )
        summary_rows.append(row)
        detailed_by_mode[mode] = mode_records

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": "test_heldout",
        "test_resumes": len(test_resume_set),
        "test_qa_examples": len(test_examples),
        "top_k": top_k,
        "include_jd": include_jd,
        "is_live_geval": live_geval_active,
        "hardware": hw.model_dump(),
        "summary": summary_rows,
        "examples_by_mode": detailed_by_mode,
    }

    json_path = results_dir / "qa_benchmark.json"
    csv_path = results_dir / "qa_benchmark.csv"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    payload["output_files"] = {"json": str(json_path), "csv": str(csv_path)}
    return payload


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    result = run_qa_benchmark(
        config_path=args.config,
        include_neural=not args.fast,
        top_k=args.top_k,
        max_examples=args.max_examples,
        include_jd=args.include_jd,
        use_llm_qa=args.use_llm_qa,
        use_live_geval=args.use_live_geval,
    )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved JSON: {result['output_files']['json']}")
    print(f"Saved CSV:  {result['output_files']['csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

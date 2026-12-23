"""Unit & integration tests for metrics, grouped bootstrap CIs, G-Eval, ablations, and figures."""

from __future__ import annotations

import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.evaluation.ablations import ABLATION_SPECS, run_ablation_study
from semantic_skill_explorer.evaluation.figures import (
    plot_ablation_chart,
    plot_confusion_matrices,
    plot_latency_vs_quality,
    plot_model_comparison,
    plot_training_curve,
)
from semantic_skill_explorer.evaluation.geval import (
    EVALUATION_STEPS,
    GEVAL_RUBRIC,
    JobResQAGEvalEvaluator,
    format_answer,
    format_input_context,
    map_raw_score_to_band,
)
from semantic_skill_explorer.evaluation.metrics import (
    build_error_analysis,
    compute_classification_metrics,
    compute_retrieval_metrics,
    grouped_bootstrap_ci,
    mrr_score,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    tune_threshold_on_dev,
)
from semantic_skill_explorer.schemas import (
    AnnotationRecord,
    PassageRecord,
    TrainingRunSummary,
)


def test_classification_metrics_implicit_recall_and_confusion_matrix() -> None:
    y_true = [0, 0, 1, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 1, 0]
    explicitness = ["none", "none", "explicit", "explicit", "implicit", "implicit"]

    m = compute_classification_metrics(y_true, y_pred, explicitness=explicitness)
    # TN=1, FP=1, FN=1, TP=3
    assert m["confusion_matrix"] == [[1, 1], [1, 3]]
    assert math.isclose(m["precision_pos"], 3 / 4, rel_tol=1e-6)
    assert math.isclose(m["recall_pos"], 3 / 4, rel_tol=1e-6)
    assert math.isclose(m["f1_pos"], 3 / 4, rel_tol=1e-6)
    assert math.isclose(m["micro_f1"], 4 / 6, rel_tol=1e-6)
    # Neg class: P=1/2, R=1/2, F1=0.5 -> Macro F1 = (0.5 + 0.75)/2 = 0.625
    assert math.isclose(m["macro_f1"], 0.625, rel_tol=1e-6)
    # Explicit positives: 2/2 hit; Implicit positives: 1/2 hit
    assert math.isclose(m["explicit_recall"], 1.0, rel_tol=1e-6)
    assert math.isclose(m["implicit_recall"], 0.5, rel_tol=1e-6)
    assert m["implicit_support"] == 2
    assert m["explicit_support"] == 2

    with pytest.raises(ValueError):
        compute_classification_metrics([0, 1], [0])

    empty = compute_classification_metrics([], [])
    assert empty["confusion_matrix"] == [[0, 0], [0, 0]]
    assert empty["implicit_recall"] is None


def test_tune_threshold_on_dev_separates_classes_without_touching_test() -> None:
    dev_scores = np.array([0.05, 0.12, 0.20, 0.25, 0.72, 0.81, 0.90, 0.95])
    dev_y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    thr = tune_threshold_on_dev(dev_scores, dev_y)
    assert 0.25 < thr < 0.72
    dev_preds = (dev_scores >= thr).astype(int)
    assert dev_preds.tolist() == dev_y.tolist()

    # Apply strictly frozen dev threshold to unseen test scores
    test_scores = np.array([0.10, 0.85])
    test_preds = (test_scores >= thr).astype(int)
    assert test_preds.tolist() == [0, 1]

    # Single-class edge cases
    assert tune_threshold_on_dev(np.array([0.1, 0.3]), np.array([0, 0])) > 0.3
    assert tune_threshold_on_dev(np.array([0.4, 0.9]), np.array([1, 1])) <= 0.4


def test_retrieval_metrics_and_graded_ndcg() -> None:
    assert math.isclose(precision_at_k([2, 0, 1, 0], k=3), 2 / 3, rel_tol=1e-6)
    assert math.isclose(recall_at_k([2, 0, 1, 0], total_relevant=4, k=3), 0.5, rel_tol=1e-6)
    assert math.isclose(mrr_score([[0, 1, 0], [2, 0, 0], [0, 0, 0]]), (0.5 + 1.0 + 0.0) / 3)

    # Graded nDCG@3: [2, 1, 0] is ideal -> 1.0; [1, 2, 0] is strictly suboptimal (< 1.0)
    assert math.isclose(ndcg_at_k([2, 1, 0], k=3), 1.0, rel_tol=1e-6)
    subopt = ndcg_at_k([1, 2, 0], k=3)
    expected_dcg = (2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    expected_idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert math.isclose(subopt, expected_dcg / expected_idcg, rel_tol=1e-6)
    assert subopt < 1.0

    agg = compute_retrieval_metrics(
        rankings_by_query={"q1": [2, 0, 1], "q2": [0, 1, 0]},
        total_relevant_by_query={"q1": 2, "q2": 2},
        k_values=[1, 3],
    )
    assert math.isclose(agg["mrr"], (1.0 + 0.5) / 2, rel_tol=1e-6)
    assert math.isclose(agg["p@1"], 0.5, rel_tol=1e-6)
    assert math.isclose(agg["r@3"], (1.0 + 0.5) / 2, rel_tol=1e-6)
    assert 0.0 < agg["ndcg@3"] <= 1.0


def test_grouped_bootstrap_ci_is_reproducible_and_preserves_groups() -> None:
    # 4 résumés, each with 3 passages; verify every resample pulls whole résumés intact
    group_ids = ["r1", "r1", "r1", "r2", "r2", "r2", "r3", "r3", "r3", "r4", "r4", "r4"]
    values = [0.1, 0.1, 0.1, 0.4, 0.4, 0.4, 0.7, 0.7, 0.7, 0.9, 0.9, 0.9]
    observed_group_integrity: list[bool] = []

    def metric_fn(indices: list[int]) -> float:
        # Check every group appears in exact multiples of its full group size (3)
        counts: dict[str, int] = {}
        for i in indices:
            g = group_ids[i]
            counts[g] = counts.get(g, 0) + 1
        observed_group_integrity.append(all(c % 3 == 0 for c in counts.values()))
        return float(np.mean([values[i] for i in indices]))

    ci_a = grouped_bootstrap_ci(group_ids, metric_fn, n_resamples=200, ci_level=0.95, seed=42)
    ci_b = grouped_bootstrap_ci(group_ids, metric_fn, n_resamples=200, ci_level=0.95, seed=42)

    assert all(observed_group_integrity)
    assert ci_a == ci_b
    assert ci_a["n_groups"] == 4.0
    assert ci_a["ci_low"] <= ci_a["estimate"] <= ci_a["ci_high"]
    assert ci_a["std"] > 0.0


def test_build_error_analysis_highlights_missed_implicit_evidence() -> None:
    records = [
        {
            "passage_id": "p1",
            "resume_id": "r1",
            "skill_id": "leadership",
            "model_name": "exact_keyword",
            "y_true": 1,
            "y_pred": 0,
            "score": 0.05,
            "explicitness": "implicit",
            "text_snippet": "Coordinato sei collaboratori durante la migrazione.",
        },
        {
            "passage_id": "p2",
            "resume_id": "r2",
            "skill_id": "leadership",
            "model_name": "exact_keyword",
            "y_true": 0,
            "y_pred": 1,
            "score": 0.92,
            "explicitness": "none",
            "text_snippet": "Azienda leader nel settore retail.",
        },
        {
            "passage_id": "p3",
            "resume_id": "r2",
            "skill_id": "leadership",
            "model_name": "exact_keyword",
            "y_true": 1,
            "y_pred": 1,
            "score": 0.88,
            "explicitness": "explicit",
            "text_snippet": "Ruolo di leadership tecnica del team.",
        },
    ]
    report = build_error_analysis(records, max_examples=5)
    assert report["summary"]["fp"] == 1
    assert report["summary"]["fn"] == 1
    assert report["summary"]["missed_implicit_count"] == 1
    assert report["missed_implicit_evidence"][0]["passage_id"] == "p1"
    assert report["top_false_positives"][0]["passage_id"] == "p2"


def test_jobresqa_geval_protocol_formatting_offline_proxy_and_mocked_llm() -> None:
    assert len(EVALUATION_STEPS) == 9
    assert len(GEVAL_RUBRIC) == 4
    assert map_raw_score_to_band(1) == "0-2: Factually incorrect."
    assert map_raw_score_to_band(5) == "3-6: Mostly correct."
    assert map_raw_score_to_band(8) == "7-9: Correct but missing minor details."
    assert map_raw_score_to_band(10) == "10-10: 100% correct."

    formatted_ans = format_answer("Sì, 5 anni.", "Il CV cita 5 anni in Python.")
    assert "## Short Answer\nSì, 5 anni." in formatted_ans
    assert "## Explanation\nIl CV cita 5 anni in Python." in formatted_ans

    formatted_ctx = format_input_context("Ha esperienza in Python?", "Cerchiamo dev Python.", "5 anni Python.")
    assert "## Job Description" in formatted_ctx
    assert "## Resume" in formatted_ctx
    assert "## Question" in formatted_ctx

    # Offline evaluator without API key MUST NOT fabricate G-Eval score
    offline_eval = JobResQAGEvalEvaluator(api_key="")
    assert offline_eval.is_llm_configured is False
    proxy = offline_eval.evaluate_offline_proxy(
        expected_short_answer="Sì, esperienza in Python",
        expected_explanation="Il candidato usa Python dal 2020 nel team dati.",
        actual_short_answer="Sì, esperienza in Python",
        actual_explanation="Il candidato utilizza Python dal 2020 nel team dati.",
        resume="Esperienza con Python dal 2020 nel team dati aziendale.",
        job_description="Richiesta esperienza Python.",
    )
    assert proxy["is_live_geval"] is False
    assert proxy["geval_score"] is None
    assert proxy["exact_match"] == 1.0
    assert proxy["token_f1"] > 0.8
    assert proxy["evidence_overlap"] > 0.7

    with pytest.raises(RuntimeError):
        offline_eval.evaluate_with_llm(
            question="Q",
            job_description="JD",
            resume="CV",
            expected_short_answer="A",
            expected_explanation="E",
            actual_short_answer="A",
            actual_explanation="E",
        )

    # Mocked live OpenAI-compatible LLM judge call
    def mock_judge_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer test_key_mock"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"raw_score": 8, "reason": "Main conclusion matches; minor detail omitted."}'
                        }
                    }
                ]
            },
        )

    live_eval = JobResQAGEvalEvaluator(
        api_key="test_key_mock",
        base_url="https://mock.llm.invalid/v1",
        judge_model="gpt-4o-mini",
        transport=httpx.MockTransport(mock_judge_handler),
    )
    res = live_eval.evaluate_with_llm(
        question="Ha esperienza in Python?",
        job_description="Richiesta esperienza Python.",
        resume="Esperienza con Python dal 2020.",
        expected_short_answer="Sì.",
        expected_explanation="Usa Python dal 2020.",
        actual_short_answer="Sì.",
        actual_explanation="Esperienza in Python.",
    )
    assert res["is_live_geval"] is True
    assert res["raw_score"] == 8.0
    assert res["geval_score"] == 0.8
    assert res["band"] == "7-9: Correct but missing minor details."


def test_ablation_specs_cover_all_8_single_factor_comparisons() -> None:
    ids = [s["ablation_id"] for s in ABLATION_SPECS]
    assert ids == [
        "keyword_vs_tfidf",
        "labels_vs_synonyms",
        "synonyms_vs_indicators",
        "cbow_vs_skipgram",
        "pretrained_vs_finetuned",
        "bm25_vs_dense",
        "dense_vs_hybrid",
        "hybrid_without_vs_with_reranking",
    ]

    by_id = {s["ablation_id"]: s for s in ABLATION_SPECS}
    # Verify single-factor isolation
    assert by_id["keyword_vs_tfidf"]["baseline_query_mode"] == "labels_synonyms"
    assert by_id["keyword_vs_tfidf"]["variant_query_mode"] == "labels_synonyms"
    assert by_id["labels_vs_synonyms"]["baseline_model"] == by_id["labels_vs_synonyms"]["variant_model"]
    assert by_id["synonyms_vs_indicators"]["baseline_model"] == by_id["synonyms_vs_indicators"]["variant_model"]
    assert by_id["cbow_vs_skipgram"]["baseline_query_mode"] == by_id["cbow_vs_skipgram"]["variant_query_mode"]


def test_run_ablation_study_offline_controlled_execution_and_honest_statuses() -> None:
    skills = load_taxonomy()[:2]  # leadership, teamwork

    def _mk_passage(pid: str, rid: str, text: str) -> PassageRecord:
        return PassageRecord(
            passage_id=pid,
            resume_id=rid,
            group_id=rid,
            section="ESPERIENZA",
            passage_index=0,
            text=text,
            normalized_text=text.lower(),
            char_start=0,
            char_end=len(text),
            word_count=len(text.split()),
        )

    dev_passages = [
        _mk_passage("d1", "r_d1", "Ruolo di leadership e gestione del team operativo di sei persone."),
        _mk_passage("d2", "r_d1", "Collaborazione con team interfunzionale per lavorare in gruppo."),
        _mk_passage("d3", "r_d2", "Mentoring di colleghi junior e coordinamento di un team tecnico."),
        _mk_passage("d4", "r_d2", "Archiviazione fatture elettroniche e data entry contabile quotidiano."),
        _mk_passage("d5", "r_d3", "Lavoro di squadra e cooperazione quotidiana con i colleghi di reparto."),
        _mk_passage("d6", "r_d3", "Gestione magazzino e inventario automatizzato con codice a barre."),
    ]
    eval_passages = [
        _mk_passage("t1", "r_t1", "Leadership di team e supervisione del personale di progetto."),
        _mk_passage("t2", "r_t1", "Coordinamento di volontari e affiancamento di risorse junior."),
        _mk_passage("t3", "r_t2", "Lavoro di squadra e collaborazione con team multidisciplinare."),
        _mk_passage("t4", "r_t2", "Controllo qualità imballaggi e registrazione spedizioni logistiche."),
    ]

    def _mk_anns(ps: list[PassageRecord], pos_map: dict[tuple[str, str], tuple[str, int]]) -> list[AnnotationRecord]:
        out: list[AnnotationRecord] = []
        for p in ps:
            for s in skills:
                hit = pos_map.get((p.passage_id, s.skill_id))
                out.append(
                    AnnotationRecord(
                        annotation_id=f"ann_{p.passage_id}_{s.skill_id}",
                        passage_id=p.passage_id,
                        resume_id=p.resume_id,
                        skill_id=s.skill_id,
                        label=1 if hit else 0,
                        evidence_explicitness=hit[0] if hit else "none",  # type: ignore[arg-type]
                        relevance_grade=hit[1] if hit else 0,  # type: ignore[arg-type]
                        label_source="silver_weak",
                        annotator_id="unit_test",
                    )
                )
        return out

    dev_anns = _mk_anns(
        dev_passages,
        {
            ("d1", "leadership"): ("explicit", 2),
            ("d3", "leadership"): ("implicit", 2),
            ("d2", "teamwork"): ("explicit", 2),
            ("d5", "teamwork"): ("explicit", 2),
        },
    )
    eval_anns = _mk_anns(
        eval_passages,
        {
            ("t1", "leadership"): ("explicit", 2),
            ("t2", "leadership"): ("implicit", 2),
            ("t3", "teamwork"): ("explicit", 2),
        },
    )

    results = run_ablation_study(
        dev_passages=dev_passages,
        eval_passages=eval_passages,
        dev_annotations=dev_anns,
        eval_annotations=eval_anns,
        skills=skills,
        include_neural=False,
        include_reranker=False,
        finetuned_checkpoint=None,
        n_bootstrap=50,
        seed=42,
        label_source="silver_weak",
    )

    assert len(results) == 8
    by_id = {r["ablation_id"]: r for r in results}

    assert by_id["keyword_vs_tfidf"]["execution_status"] == "real_executed"
    assert by_id["labels_vs_synonyms"]["execution_status"] == "real_executed"
    assert by_id["synonyms_vs_indicators"]["execution_status"] == "real_executed"
    assert by_id["cbow_vs_skipgram"]["execution_status"] == "smoke_test"

    # Neural / finetuned / reranker ablations MUST honestly be pending when disabled
    for pending_id in (
        "pretrained_vs_finetuned",
        "bm25_vs_dense",
        "dense_vs_hybrid",
        "hybrid_without_vs_with_reranking",
    ):
        assert by_id[pending_id]["execution_status"] == "pending"
        assert by_id[pending_id]["delta_macro_f1"] is None

    # Executed ablations include paired bootstrap bounds & label_source stamp
    kw = by_id["keyword_vs_tfidf"]
    assert kw["label_source"] == "silver_weak"
    assert kw["delta_ci_low"] <= kw["delta_ci_high"]
    assert kw["n_bootstrap_groups"] == 2


def test_figures_skip_empty_and_generate_real_pngs(tmp_path: Path) -> None:
    # Empty/pending inputs must cleanly skip without writing bogus files
    assert plot_model_comparison(pd.DataFrame(), tmp_path / "empty_comp.png") is None
    assert not (tmp_path / "empty_comp.png").exists()
    assert plot_ablation_chart(pd.DataFrame(), tmp_path / "empty_abl.png") is None
    assert plot_confusion_matrices({}, tmp_path / "empty_cm.png") is None
    assert plot_latency_vs_quality(pd.DataFrame(), tmp_path / "empty_lat.png") is None
    assert plot_training_curve({"status": "pending", "loss_history": []}, tmp_path / "empty_tr.png") is None

    # Real data generates valid non-empty PNGs
    bench_df = pd.DataFrame(
        [
            {
                "model_name": "exact_keyword",
                "track": "university",
                "split": "test_heldout",
                "label_source": "silver_weak",
                "execution_status": "real_executed",
                "macro_f1": 0.61,
                "implicit_recall": 0.25,
                "mrr": 0.55,
                "ndcg@5": 0.52,
                "latency_ms_per_query": 1.2,
            },
            {
                "model_name": "bm25",
                "track": "research",
                "split": "test_heldout",
                "label_source": "silver_weak",
                "execution_status": "real_executed",
                "macro_f1": 0.72,
                "implicit_recall": 0.48,
                "mrr": 0.71,
                "ndcg@5": 0.68,
                "latency_ms_per_query": 3.4,
            },
        ]
    )
    p1 = plot_model_comparison(bench_df, tmp_path / "comp.png")
    assert p1 is not None and p1.exists() and p1.stat().st_size > 1000

    abl_df = pd.DataFrame(
        [
            {
                "ablation_id": "keyword_vs_tfidf",
                "baseline_label": "exact_keyword[labels_synonyms]",
                "variant_label": "tfidf_cosine[labels_synonyms]",
                "execution_status": "real_executed",
                "delta_macro_f1": 0.08,
                "delta_ci_low": 0.02,
                "delta_ci_high": 0.14,
            }
        ]
    )
    p2 = plot_ablation_chart(abl_df, tmp_path / "abl.png")
    assert p2 is not None and p2.exists() and p2.stat().st_size > 1000

    p3 = plot_confusion_matrices(
        {"exact_keyword": [[50, 5], [10, 15]], "bm25": [[52, 3], [6, 19]]},
        tmp_path / "cm.png",
    )
    assert p3 is not None and p3.exists() and p3.stat().st_size > 1000

    p4 = plot_latency_vs_quality(bench_df, tmp_path / "lat.png")
    assert p4 is not None and p4.exists() and p4.stat().st_size > 1000

    summary = TrainingRunSummary(
        run_id="smoke_1",
        status="smoke_test",
        model_name="italian_biencoder",
        device="cpu",
        mixed_precision="fp32",
        seed=42,
        train_pairs_count=40,
        val_pairs_count=10,
        batch_size=8,
        gradient_accumulation_steps=1,
        max_seq_length=128,
        gradient_checkpointing=False,
        epochs_completed=2,
        steps_completed=4,
        elapsed_seconds=1.2,
        loss_history=[0.42, 0.31],
        val_metric_history=[0.15, 0.24],
    )
    p5 = plot_training_curve(summary, tmp_path / "train.png")
    assert p5 is not None and p5.exists() and p5.stat().st_size > 1000

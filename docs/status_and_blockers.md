# Project Status, Verified Runs & Pending Items

**Last Updated:** 2026-12-23  
**Execution Machine:** Apple MacBook Air M1 (`arm64`, 8 GB unified memory, macOS 15.8.4), PyTorch `2.16.0` (`mps`), Apple **MLX `0.33.0`** + `mlx-embeddings`.  
**Policy:** Every item below distinguishes **Real Executed**, **Smoke Test**, **Mocked Contract**, and **Pending**. No training run, live API test, human annotation, or G-Eval score has been fabricated.

---

## 1. Completed & Verified (`Real Executed`)

- **Dataset Engineering & Zero-Leakage Splits (`scripts/prepare_dataset.py`):**
  - Downloaded & validated Italian JobResQA (`581` rows, `105` unique résumés, `101` unique `jd_id`s / `103` JD text hashes, `101` bipartite connected components).
  - Segmented into `3,342` Italian passages (`100%` exact `char_start:char_end` span integrity).
  - Created & verified 0-overlap splits (`25` held-out test résumés / `80` dev résumés across 5 balanced `StratifiedGroupKFold` folds).
- **ESCO v1.2.0 Italian Taxonomy (`configs/esco_taxonomy_it.json`):**
  - Live-verified EU ESCO URIs & Italian descriptions for `leadership`, `teamwork`, `problem_solving`, enriched with synonyms, psychological definitions, behavioral indicators, positive & hard-negative examples, and live UI editor.
- **Full Model Benchmark + Out-of-Fold Probabilistic Calibration (`results/experiments/benchmark_results.{csv,json}`, `calibration_report.json`):**
  - Executed all 11 registered models (`exact_keyword`, `tfidf_cosine`, `word2vec_cbow` [smoke], `word2vec_skipgram` [smoke], `bm25`, `italian_biencoder`, `multilingual_biencoder`, `finetuned_italian_biencoder` [smoke], `hybrid_rrf`, `hybrid_rrf_rerank`, `mlx_embedding`).
  - Computed per-skill OOF Platt calibration (`PR-AUC`, `Brier Score`, `ECE`), 3 dev-calibrated operating points (`F1`, `F2`, `F0.5`), grouped bootstrap 95% CIs by `resume_id`, and error analysis.
- **Controlled Single-Factor Ablation Study (`results/experiments/ablation_results.{csv,json}`):**
  - Executed **all 8 of 8** controlled comparisons with zero OOM and paired résumé-grouped bootstrap CIs.
- **Task C Résumé QA Benchmark (`results/experiments/qa_benchmark.{csv,json}`):**
  - Executed all 4 modes (`full_context`, `bm25_rag`, `dense_rag`, `hybrid_rag`) on all `136` held-out test QA examples with strict `QALeakageError` enforcement (reference `short_answer`/`explanation` excluded from retrieval indices).
- **Publication Figures (`results/figures/`):**
  - Generated 5 real 300 DPI PNG figures (`model_comparison.png`, `ablation_chart.png`, `confusion_matrices.png`, `latency_vs_quality.png`, `training_curve.png`).
- **External ATS Contract Audit (`results/experiments/ats_benchmark.{csv,json}`):**
  - Verified official API documentation and passed `httpx.MockTransport` contract tests (synthetic CVs only) for **Harly**, **Frappe HR**, and **Zoho Recruit**; honestly marked **OpenCATS** `unsupported`.
- **Advanced Research Modules:**
  - Zero-Shot NLI (`models/zero_shot_nli.py`), Gated Attention Pooling & E2E Résumé MIL (`models/gated_attention.py`), tunable BM25F section weights (`models/lexical.py`).
- **5-Page Streamlit Application + Playwright E2E + 5 Screenshots (`results/screenshots/`):**
  - Verified all 5 pages live with Playwright including synthetic `.txt` and `.pdf` upload and PCA/UMAP projection.

---

## 2. Smoke Tests Completed (Not Full Production Runs)

1. **Contrastive Fine-Tuning Smoke Test (`models/checkpoints/finetuned_italian_biencoder_smoke`):**
   - Executed `4` optimizer steps on Apple M1 `mps` (`fp16`, `batch_size=4`, `grad_accum=2`, `max_seq_length=192`, `gradient_checkpointing=True`, `798` dev verified pairs, `56.71 s`, peak `1,270.44 MB` MPS VRAM / `912.67 MB` RSS).
   - Proves pipeline & memory feasibility, **not** full convergence.
2. **Word2Vec CBOW & Skip-gram (`smoke_test`):**
   - Fitted on the 105 JobResQA résumés with explicit `robustness_warning` (`in_domain_smoke_only_105_resumes`). Supply pretrained Italian Word2Vec/FastText vectors (`configs/default.yaml -> models.word2vec.pretrained_vectors_path`) or an Italian Wikipedia corpus for robust classical embeddings.

---

## 3. Pending Items & Blockers (Ready for Next Phase)

| Pending Item | Reason / Blocker | Exact Next Command / Action |
|---|---|---|
| **Full 5-Seed Contrastive Training on NVIDIA RTX 4060 (8 GB VRAM)** | Current host is Apple Silicon M1 (`cuda_available=false`); full 5-seed (`[42, 101, 202, 303, 404]`) training should run on the RTX 4060 machine (`bf16`). | Clone repo on RTX 4060 PC → `make setup-cuda` → run full training with `configs/rtx4060_8gb.yaml`. |
| **Human Psychologist Gold Annotations (`human_gold_annotations.csv`)** | JobResQA ships without behavioral skill labels; human expert judgment cannot be fabricated. | Open **Annotation Studio** (`make app`) or distribute `data/annotations/human_annotation_template.csv` to ≥2 independent psychologists, import CSVs, verify Cohen's κ / Krippendorff's α, then re-run `make experiments`. |
| **Live LLM QA & Avature G-Eval Judge (`geval_score`)** | `LLM_API_KEY` not configured in current environment (offline proxy metrics reported transparently; `geval_score=None`). | Set `LLM_API_KEY` + `LLM_MODEL` in `.env`, then run `.venv/bin/python scripts/run_qa_benchmark.py --use-llm-qa --use-live-geval`. |
| **Live External ATS API Integration Tests (`@pytest.mark.live_api`)** | No live sandbox credentials configured for Harly, Frappe HR, or Zoho Recruit (mocked contract tests passed; none of the 4 ATS platforms exposes a public passage-level semantic matching API). | Set `HARLY_*`, `FRAPPE_HR_*`, or `ZOHO_RECRUIT_*` in `.env` and run `pytest -m live_api` (synthetic CVs only). |
| **Full Zero-Shot NLI (`mDeBERTa-v3-base-mnli-xnli`) Benchmark Run** | Module & unit tests implemented; running cross-attention NLI over all 3,342 passages × 3 skills (~10k pairs) is fast on RTX 4060 (`bf16`), slower on 8 GB M1 CPU/MPS. | Run via `build_retriever("zero_shot_nli", candidate_prefilter=build_retriever("bm25"))` on RTX 4060 or with pre-filtering on M1. |
| **GitHub Actions Remote CI** | Prior account audit noted GitHub Actions disabled (`HTTP 422`) on `ashenclock`; `.github/workflows/ci.yml` is included and ready once re-enabled. | Local `pytest` + `ruff` executed and verified directly. |

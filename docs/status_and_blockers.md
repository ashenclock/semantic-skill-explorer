# Project Status, Verified Runs & Pending Items

**Last Updated:** 2026-12-24  
**Execution Hardware:**
- **Apple MacBook Air M1** (`arm64`, 8 GB unified memory, macOS 15.8.4), PyTorch `2.16.0` (`mps`), Apple **MLX `0.33.0`** + `mlx-embeddings` + **`mlx-lm 0.32.2`** (`Qwen3.5-4B-MLX-4bit`)
- **Google Colab NVIDIA Tesla T4** (`14.56 GB` VRAM, CUDA `13.0`, PyTorch `2.14.1+cu130`, `bf16` mixed precision) — **0 active sessions**, `197.33` compute units remaining.

**Integrity Policy:** Every metric distinguishes **Real Executed**, **Smoke Test**, **Mocked Contract**, **Proxy**, and **Pending**. Zero training runs, human annotations, live API tests, or frontier G-Eval scores have been fabricated.

---

## 1. Completed & Verified (`Real Executed`)

- **Dataset & Zero-Leakage Splits (`scripts/prepare_dataset.py`):**
  - Italian JobResQA: `581` rows, `105` unique résumés, `101` unique `jd_id`s (`103` JD hashes), `101` bipartite connected components, `3,342` contextualized Italian passages (`100%` exact `char_start:char_end` span fidelity; `1,135` role/org context headers).
  - Zero-overlap split (`seed=42`): `80` dev résumés (`5` folds × `~16` CVs) / `25` held-out test résumés (`702` passages, `2,106` pairs).
- **ESCO v1.2.0 Italian Taxonomy (`configs/esco_taxonomy_it.json`):**
  - Live-verified EU ESCO URIs & Italian descriptions for `leadership`, `teamwork`, `problem_solving` with editable psychological definitions, behavioral indicators, and pos/neg examples.
- **Zero-Repeat-Inference Persistent Caches (`scripts/precompute_cache.py`, `data/cache/`):**
  - Precomputed NPZ passage embeddings (`mlx_embedding` `19.5 ms`, `multilingual_biencoder` `29.3 ms`, `italian_biencoder` `47.6 ms` disk reload), SQLite query/skill vectors (`query_vectors.sqlite`), SQLite pairwise Cross-Encoder/NLI scores (`pair_scores.sqlite`), and SQLite LLM responses (`llm_cache.sqlite`).
- **Colab CUDA v1 + Apple MLX Legacy `silver_weak` Suite (`results/experiments/benchmark_results.{csv,json}`, `ablation_results.{csv,json}`, `calibration_report.json`):**
  - All 11 models executed (`mlx_embedding` on Apple M1; `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, 5-seed `finetuned_italian_biencoder` on Colab T4).
  - 5-seed contrastive training (`colab_5seed_training.json`): `mean val = 0.4445 ± 0.0086`, best `0.4589` (`seed=404`), peak VRAM `2.50 GB`.
  - All **8/8** controlled single-factor ablations with paired bootstrap 95% CIs (`pretrained → finetuned`: $\Delta$ Macro-F1 `+0.0846`, CI `[+0.0498, +0.1271]`, PR-AUC `0.2670 → 0.5162`, Brier `0.0332`, ECE `0.0065`).
  - **Zero-Shot NLI Negative Result (`zero_shot_nli_results.json`):** `mDeBERTa-v3-base-mnli-xnli` at raw threshold `0.5` collapses to all-positive (`Macro-F1=0.0484`, `PR-AUC=0.0710`, `ECE=0.9442`) under 95% negative imbalance.
  - **Gated Attention MIL (`gated_attention_mil_results.json`, `BAAI/bge-m3`):** `leadership` PR-AUC `0.9746`, `problem_solving` `0.7959`, `teamwork` `0.7734`.
- **Multi-Agent Blind Semantic Panel Consensus (`scripts/build_panel_consensus.py`, `results/experiments/panel_agreement_report.json`):**
  - 3 independent blind personas (`psychometrician`, `skeptic`, `linguist`) over all `702` held-out test passages (`2,106` pairs): **Fleiss' $\kappa = 0.9079$**, `251` consensus positives (**`200/251 = 79.7%` implicit**), `61` disagreements exported to `data/annotations/human_priority_review_queue.csv`.
  - 2 independent personas over `531` dev candidates: **Cohen's $\kappa = 0.8669$**, `385` verified positives + `1,128` verified hard-negative pairs.
  - Strictly tagged `label_source="silver_weak"`, `annotator_id="llm_panel_consensus_v1"`; `data/annotations/human_gold_annotations.csv` remains untouched (header-only).
- **Colab CUDA v2 Hard-Negative + Contextual Chunking Benchmark (`results/experiments/blind_panel_benchmark.{csv,json}`, `v2_hardneg_training.json`):**
  - Strict 3-way dev split (`folds 2–4` train, `fold 0` val, `fold 1` cal) + single-shot evaluation on the 25 held-out blind panel CVs with 1,000-resample grouped bootstrap 95% CIs across all 9 models.
  - **`finetuned_v2_hardneg`** (110M, `464.4 s`, `2.50 GB` VRAM): **Macro-F1 `0.8220 [0.794, 0.852]`**, **PR-AUC `0.7412 [0.690, 0.798]`**, **MRR `1.0000`**, **P@5 `1.0000`**, **nDCG@5 `0.7293`**, **nDCG@10 `0.7155`**.
  - **`hybrid_rrf_v2_rerank`** (+ `BAAI/bge-reranker-v2-m3`): highest **Calibrated Positive-F1 `0.5362`**.
- **Context-Gated Ensemble & Tri-Backbone Gated Attention MIL (`results/experiments/gated_ensemble_blind_panel.json`):**
  - `PerSkillGatedFusion` (5 cached models + structural CV section features, zero fine-tuning): `Cal. Pos-F1 = 0.5180`, `nDCG@5 = 0.6220`.
  - **`tri_it_mlx_multi` `GatedAttentionMIL`** (`[SBERT-IT ; MLX E5 ; MiniLM]`): **`mean PR-AUC = 0.9339`**, **`mean Macro-F1 = 0.5880`**, **`81.54%` candidate recall (`53/65`)**.
- **Task C Résumé QA (`qa_benchmark.{csv,json}`, `local_llm_qa_benchmark.json`, `local_llm_qa_modes_comparison.json`):**
  - Extractive baseline on all `136` held-out test QA pairs (`dense_rag` Token F1 `0.1954`, `hybrid_rag` Evidence Overlap `0.3543`).
  - Local **`Qwen3.5-4B-MLX-4bit`** (12 stratified held-out questions, Apple M1 8 GB): `extractive k=4` (`0.2177` F1 / `0.4163` overlap) → `k=4` cached (`0.2888` F1 / `0.4848` overlap / `0.6333` Local G-Eval / **`39.3 ms`**) → **`k=8` contextual** (`0.3033` F1 / **`0.5675` overlap** / **`0.6500` Local G-Eval**) → **`full_context`** (**`0.3119` F1** / **`0.2214` Short F1** / `0.5135` overlap / **`0.6500` Local G-Eval**).
- **External ATS Audit + Lexical-ATS Filter Gap Proxy (`ats_benchmark.{csv,json}`, `ats_lexical_gap_analysis.json`):**
  - Official docs verified & mocked contract tests passed for Harly, Frappe HR, Zoho Recruit; OpenCATS marked `unsupported`.
  - Lexical proxy gap on 25 held-out CVs: `ats_sql_like_canonical` misses `43/65` (`66.2%`) candidates (`0.5%` implicit passage recall); `ats_boolean_expanded` misses `30/65` (`46.2%`); `tri_backbone_gated_mil` recalls `53/65` (`81.5%`, PR-AUC `0.9339`).
- **6 Publication 300-DPI Figures (`results/figures/`) + 5-Page Streamlit App + Playwright E2E + Screenshots (`results/screenshots/`).**

---

## 2. Smoke Tests (Retained for Transparency)
- **Apple M1 MPS Contrastive Smoke (`training_smoke_summary.json`):** 4 steps, `56.71 s`, `1,270.44 MB` MPS VRAM (superseded for modeling by Colab T4 5-seed v1 & Hard-Negative v2 runs).
- **Word2Vec CBOW & Skip-gram (`smoke_test`):** Trained solely on 105 JobResQA résumés with explicit robustness warning.

---

## 3. Honest Remaining Items (Human / External API Only)

| Remaining Item | Reason | Exact Next Step |
|---|---|---|
| **Human Psychologist Gold Labels (`human_gold_annotations.csv`)** | Cannot be fabricated by AI agents. | Open **Annotation Studio** (`make app`) and adjudicate the **`61` pre-queued disagreement items** in `data/annotations/human_priority_review_queue.csv` (plus spot-check consensus items) with ≥2 independent psychologists. |
| **Frontier LLM API G-Eval (All 136 Held-Out Test QA Pairs)** | No `LLM_API_KEY` configured (local 4B G-Eval completed honestly on 12 stratified items with `judge_source="local_llm"`). | Set `LLM_API_KEY` + `LLM_MODEL` in `.env` and run `.venv/bin/python scripts/run_qa_benchmark.py --use-llm-qa --use-live-geval`. |
| **Live External ATS API Tests (`@pytest.mark.live_api`)** | No sandbox credentials configured; none of the 4 audited ATS platforms exposes public passage-level semantic matching REST endpoints. | Set `HARLY_*`, `FRAPPE_HR_*`, or `ZOHO_RECRUIT_*` in `.env` and run `pytest -m live_api` (synthetic CVs only). |
| **Local RTX 4060 8 GB Replication (Optional)** | Full 5-seed v1 & Hard-Negative v2 training already completed on Colab Tesla T4 (`2.50 GB` peak VRAM). | On RTX 4060 host: `make setup-cuda` → run `configs/rtx4060_8gb.yaml`. |

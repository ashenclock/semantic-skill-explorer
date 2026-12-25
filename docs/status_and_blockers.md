# Project Status, Verified Runs & Pending Items

**Last Updated:** 2026-12-25  
**Execution Hardware:**
- **Apple MacBook Air M1** (`arm64`, 8 GB unified memory, macOS 15.8.4), PyTorch `2.16.0` (`mps`), Apple **MLX `0.33.0`** + `mlx-embeddings` + **`mlx-lm 0.32.2`** (`Qwen3.5-4B-MLX-4bit`) — **zero local training, Docker, ATS hosting, or heavy neural inference**.
- **Google Colab NVIDIA Tesla T4** (`14.56 GB` VRAM, CUDA `13.0`, `bf16`/`fp16` mixed precision) — **0 active sessions**, **`196.32` compute units remaining** (out of `200.00`).

**Integrity Policy:** Every metric distinguishes **Real Executed**, **Smoke Test**, **Mocked Contract**, **Proxy**, and **Pending**. Zero training runs, human annotations, live API tests, or frontier G-Eval scores have been fabricated.

---

## 1. Completed & Verified (`Real Executed`)

- **Dataset & Zero-Leakage Splits (`scripts/prepare_dataset.py`):**
  - Italian JobResQA: `581` rows, `105` unique résumés, `101` unique `jd_id`s (`103` JD hashes), `101` bipartite connected components, `3,342` contextualized Italian passages (`100%` exact `char_start:char_end` span fidelity).
  - Zero-overlap split (`seed=42`): `80` dev résumés (`5` folds) / `25` held-out test résumés (`702` passages, `2,106` pairs).
- **ESCO v1.2.0 Italian Taxonomy (`configs/esco_taxonomy_it.json`):**
  - Live-verified EU ESCO URIs & Italian descriptions for `leadership`, `teamwork`, `problem_solving` with editable psychological definitions, behavioral indicators, and pos/neg examples.
- **Colab T4 18-Model SOTA Head-to-Head Benchmark (`results/experiments/sota_head_to_head_benchmark.{csv,json}`):**
  - Subprocess-isolated runs on Colab T4 (`sse-sota2`, 15m39s, `0.28` CCU) evaluating 9 new SOTA models (`Qwen3-Embedding-0.6B`, `Snowflake Arctic-Embed-L v2`, `DeepMount00/Ita-Search`, `TechWolf/JobBERT-v3`, `multilingual-e5-large-instruct`, `TechWolf/ConTeXT-Skill-Extraction-base`, `multilingual-e5-base`, `finetuned_e5_base_hardneg_278m`, `finetuned_v2_hardneg_110m`) alongside 9 reference models.
  - Winner (`<=300M`): **`finetuned_v2_hardneg_110m`** (`110.7M`, `111.6–113.0 s`, `2,361.53 MB` VRAM): **PR-AUC `0.7401 [0.685, 0.798]`**, **Macro-F1 `0.8218 [0.792, 0.852]`**, **nDCG@5 `0.7293`**, **P@5 `1.0000`**, **MRR `1.0000`**.
  - Published 300-DPI chart: `results/figures/sota_head_to_head_comparison.png`.
- **Exported `best_small_sota` Local Checkpoint & Zero-Inference Cache (`sse-export2`, 4m31s, `0.07` CCU):**
  - Downloaded `best_small_sota_ckpt.tar.gz` (`391.8 MB`) → `models/checkpoints/best_small_sota/` (`422 MB` `model.safetensors`, `sota_selection_manifest.json`, gitignored).
  - Downloaded `colab_sota_export.tar.gz` (`9.2 MB`) → NPZ `(3342, 768)` float32 embeddings in `data/cache/embeddings/`, merged `20` query vectors into `data/cache/query_vectors.sqlite` (`42` total rows), copied `best_small_sota_manifest.json` & `best_small_sota_graph_predictions.json` (`90` predictions) into `results/experiments/`.
  - Disk cache hits verified with ZERO local neural inference.
- **Multi-Agent Blind Semantic Panel Consensus (`results/experiments/panel_agreement_report.json`):**
  - 3 independent blind personas over `702` held-out test passages (`2,106` pairs): **Fleiss' $\kappa = 0.9079$**, `251` positives (`200/251 = 79.7%` implicit), `61` disagreements in `data/annotations/human_priority_review_queue.csv`.
  - `data/annotations/human_gold_annotations.csv` strictly untouched (`0` data rows).
- **Context-Gated Ensemble & Tri-Backbone Gated Attention MIL (`results/experiments/gated_ensemble_blind_panel.json`):**
  - `tri_it_mlx_multi` `GatedAttentionMIL`: **`mean PR-AUC = 0.9339`**, **`81.54%` candidate recall (`53/65`)**.
- **Task C Résumé QA (`qa_benchmark.{csv,json}`, `local_llm_qa_modes_comparison.json`):**
  - Local `Qwen3.5-4B-MLX-4bit` (`12` stratified held-out questions, SQLite cache): `k=4` (`0.2888` F1, `39.3 ms` cache hit), `k=8` (`0.3033` F1, `0.5675` overlap), `full_context` (`0.3119` F1, `0.2214` Short F1, `0.6500` Local G-Eval).
- **External ATS Audit + Real AI-ATS Guide (`docs/ats_benchmark_audit.md`):**
  - Mocked contract tests for Harly, Frappe HR, Zoho Recruit; OpenCATS marked `unsupported`.
  - Lexical proxy gap on 25 held-out CVs: SQL-LIKE misses `43/65` (`66.2%`), Boolean expanded misses `30/65` (`46.2%`), `tri_backbone_gated_mil` recalls `53/65` (`81.5%`).
  - Verified live AI-ATS testing guide covering Affinda, Textkernel/Sovren, TechWolf, Lightcast, Greenhouse/Lever/Ashby/Manatal, `srbhr/Resume-Matcher`, and `VeriWorkly/ats-engine`.
- **Colab T4 Open-Source ATS & AI-ATS Benchmark (`results/experiments/opensource_ats_colab_benchmark.{json,csv}`):**
  - Ran `sse-ats` (5m45s) + `sse-jobbert` (1m23s) for `0.06` CCU total (`errors = {}`, `0` local hosting): `srbhr/Resume-Matcher` v1.4 base (`22/65`, `66.2%` missed, `0/10` FP) & expanded (`35/65`, `46.2%` missed, `0/10` FP), `ats.py` Italian regex diagnostics (`0/25` summary/experience/education, `1/25` skills, `17/25` Italian month dates missed), `TechWolf/JobBERT-v3` (`57/65`, `7/10` FP, PR-AUC `0.9383`), `Qwen3-Embedding-0.6B` (`54/65`, `5/10` FP, PR-AUC `0.9518`), `Qwen2.5-3B-Instruct` fp16 (`62/65`, `8/10` FP, PR-AUC `0.9524`, `2,535 ms/cv`), vs **`best_small_sota` 110M (`55/65`, `4/10` FP, PR-AUC `0.9822`)**. Chart: `results/figures/ats_candidate_comparison.png`.
- **FastAPI + React SPA Redesign (6 Guided Routes) & Post-Redesign UX QA:**
  - Replaced legacy Streamlit and redesigned the React + Vite + TypeScript + Tailwind v4 + Plotly SPA (`Home`, `Cerca & Carica CV`, `3 Cluster & CV`, `Evidenze`, `Confronto ATS`, `Revisione`) with sticky top bar, hash routing, distinct cluster palette, aligned 3×2 legend, concentric global-medoid marker (`CV 01353`), stacked ATS chart to `65`, plain-Italian evidence cards, and inner-pane CV scrolling.
  - Verified with `tsc --noEmit`, `vite build`, Playwright Chrome E2E (`tests/test_e2e_webapp.py`), 7 refreshed 1440×900 screenshots (`results/screenshots/`), and an independent read-only UX/QA subagent review (all Critical/Moderate/Minor defects addressed).
- **Two Redesigned Academic Papers (Type 1 `lmodern`, `microtype`, `fancyhdr`, TikZ):**
  - **Paper A (Chiara's course draft, strictly course-compliant, Gate G0–G2 open):** `paper/submission/Elaborato_LC_Chiara_DRAFT.{tex,pdf}` — **4 balanced pages** (0 errors/warnings/Type-3 fonts, `PERIMETER_100%_CLEAN`; gold table kept on `DA ESEGUIRE (dopo G2)`).
  - **Paper B (Antonio's Extended Technical Report, separate from exam draft):** `paper/extended/Relazione_tecnica_estesa.{tex,pdf}` — **8 balanced pages** (updated `FastAPI + React` Fig. 1, full-width confusion matrices, Colab T4 open-source ATS table & 300-DPI chart, framed fresh UI screenshots, standalone References page).
- **MIT `LICENSE`** added at repository root.

---

## 2. Smoke Tests (Retained for Transparency)
- **Apple M1 MPS Contrastive Smoke (`training_smoke_summary.json`):** 4 steps, `56.71 s`, `1,270.44 MB` MPS VRAM.
- **Word2Vec CBOW & Skip-gram (`smoke_test`):** Trained solely on 105 JobResQA résumés with explicit robustness warning.

---

## 3. Honest Remaining Items (Human / Course Gates / External API Only)

| Remaining Item | Reason | Exact Next Step |
|---|---|---|
| **Course Gates G0–G2 (`Elaborato_LC_Chiara_DRAFT.pdf`)** | Requires Kiro's `template_elaborato_LC`, Notebooks 01–05, 3 vs 5 skill decision, and ≥150 real human annotations. | Complete G0–G1 with Chiara/tutor, adjudicate the `61` items in `human_priority_review_queue.csv` (+ sample) via Annotation Studio into `human_gold_annotations.csv`. |
| **Frontier LLM API G-Eval (All 136 Test QA Pairs)** | No `LLM_API_KEY` configured. | Set `LLM_API_KEY` + `LLM_MODEL` in `.env` and run `scripts/run_qa_benchmark.py --use-llm-qa --use-live-geval`. |
| **Live External ATS API Tests (`@pytest.mark.live_api`)** | No sandbox credentials configured. | Follow `docs/ats_benchmark_audit.md` (Affinda 14-day sandbox / `Resume-Matcher`) using synthetic CVs only. |

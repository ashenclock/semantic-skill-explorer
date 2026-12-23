# Semantic Skill Explorer — Italian HR NLP Research Platform

A reproducible, leakage-free research platform for **behavioral skill evidence classification (Task A)**, **semantic evidence retrieval (Task B)**, and **résumé-based question answering (Task C)** on Italian résumés ([JobResQA-IT](https://github.com/Avature/jobresqa-benchmark), [arXiv:2601.23183](https://arxiv.org/abs/2601.23183)) grounded in the **EU ESCO v1.2.0 Italian taxonomy**.

Designed from the ground up for **dual-platform execution**:
- **Apple Silicon (macOS M1/M2/M3/M4):** native **Apple MLX** (`mlx` + `mlx-embeddings`) and **PyTorch MPS** (`configs/apple_mlx.yaml`).
- **NVIDIA GPU (RTX 4060 8 GB VRAM, CUDA):** automatic CUDA detection, `bf16`/`fp16` mixed precision, gradient accumulation, gradient checkpointing, peak VRAM telemetry, and 5-seed contrastive training (`configs/rtx4060_8gb.yaml`).
- **CPU fallback:** deterministic offline execution everywhere.

> **Ethical & Scientific Non-Diagnostic Disclaimer**  
> This platform identifies **textual evidence** (including implicit behavioral expressions) of occupational/psychological skill indicators in Italian résumés. It **does not claim to measure a person's actual psychological competence** and **must not be used for automated hiring or rejection decisions**.

---

## 1. Installation & Environment Setup

Requires **Python 3.11–3.12** (3.12 recommended; prebuilt wheels for PyTorch, Gensim, MLX, and Playwright) and [`uv`](https://docs.astral.sh/uv/).

### Option A — macOS Apple Silicon (MLX + PyTorch MPS)
```zsh
git clone https://github.com/ashenclock/semantic-skill-explorer.git
cd semantic-skill-explorer
make setup-mlx
# or manually:
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-mlx.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

### Option B — NVIDIA RTX 4060 8 GB VRAM (Linux / Windows CUDA 12.4)
```bash
git clone https://github.com/ashenclock/semantic-skill-explorer.git
cd semantic-skill-explorer
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -r requirements-cuda.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

### Optional Environment Variables (Never Commit `.env`)
```bash
cp .env.example .env
# Optional: set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL for live LLM QA & Avature G-Eval judge
# Optional: set HARLY_*, FRAPPE_HR_*, ZOHO_RECRUIT_* for live synthetic-CV ATS tests
```

---

## 2. Exact Execution Commands

```bash
# 1. Download, validate, deduplicate, segment & build zero-leakage splits (25 test / 80 dev 5-fold)
.venv/bin/python scripts/prepare_dataset.py

# 2a. Fast baseline run (University track + BM25 + lexical ablations)
.venv/bin/python scripts/run_experiments.py --fast

# 2b. Full Apple Silicon run (University + Research + MLX + Reranker + Contrastive Smoke + 8 Ablations + Calibration)
.venv/bin/python scripts/run_experiments.py --config configs/apple_mlx.yaml --include-neural --include-reranker --smoke-train

# 2c. Full NVIDIA RTX 4060 8 GB run (CUDA bf16, gradient checkpointing, 5-seed capable)
.venv/bin/python scripts/run_experiments.py --config configs/rtx4060_8gb.yaml --include-neural --include-reranker --smoke-train

# 3. Task C Résumé QA Benchmark (full_context vs bm25_rag vs dense_rag vs hybrid_rag; add --use-live-geval if LLM_API_KEY set)
.venv/bin/python scripts/run_qa_benchmark.py --config configs/apple_mlx.yaml --include-jd

# 4. External ATS Capability & Contract Audit (Harly, Frappe HR, Zoho Recruit, OpenCATS — synthetic CVs only)
.venv/bin/python scripts/run_ats_audit.py

# 5. Launch the 5-page interactive Streamlit Research Application
.venv/bin/python -m streamlit run src/semantic_skill_explorer/app/streamlit_app.py

# 6. Run automated test suite (unit + contract + Playwright E2E) and lint
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python -m pytest -v -m "not live_api"

# 7. Capture fresh Playwright screenshots of all 5 Streamlit pages
.venv/bin/python scripts/capture_screenshots.py
```

---

## 3. Dataset & Zero-Leakage Validation Summary (`jobresqa.it.tsv`)

- **581 QA rows** (`language="it"`, `Complex`: 214, `Intermediate`: 213, `Basic`: 154)
- **105 unique résumés** (`105` unique SHA-256 text hashes; mean `523.7` words), segmented into **3,342 section-aware Italian passages** (`100%` exact `char_start:char_end` span fidelity)
- **Anomalies detected & handled:** `101` unique `jd_id`s map to `103` distinct JD text hashes (`jd_id` `14301` & `9073` have 2 text variants); `4` JDs are shared by 2 résumés each -> grouped into **101 connected components** before splitting
- **Verified Zero-Leakage Splits (`seed=42`, 0/7 overlaps):**
  - **Development:** **80 résumés** (78 groups, 2,640 passages) across 5 balanced `StratifiedGroupKFold` folds (16 résumés/fold)
  - **Held-Out Test:** **25 résumés** (23 groups, 702 passages) — never touched during training, threshold tuning, or calibration
- **Strict Label Separation:** `data/annotations/human_gold_annotations.csv` (empty, reserved for human psychologists) is strictly separated from `data/annotations/silver_labels.csv` (`label_source="silver_weak"`).

---

## 4. Real Executed Benchmark Results (Apple M1 `mps` + `MLX 0.33.0`, Held-Out Test: 25 CVs / 702 Passages)

> **Provenance Notice:** Task A & Task B results below are evaluated against `label_source="silver_weak"` (all thresholds and per-skill Platt calibrators fitted strictly out-of-fold on `dev_cv`). Because `silver_weak` rules use lexical patterns for explicit matches, `exact_keyword` exhibits expected lexical circularity on explicit items (`1.000`) while missing ~70% of implicit behavioral evidence (`0.3043`). Human gold annotation via **Annotation Studio** is required for unbiased publication metrics.

### Task A (Classification + OOF Platt Calibration) & Task B (Retrieval)

| Track | Model | Status | Macro-F1 | PR-AUC | Brier | ECE | Implicit Recall (`F1`) | Implicit Recall (`F2` Human-Review) | MRR | nDCG@5 | Latency (ms/q) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| University | `exact_keyword` | Real Executed | `0.8428` | `0.5554` | `0.0480` | `0.0105` | `0.3043` | `0.0725` | `1.0000` | `0.6408` | `97.4` |
| University | `tfidf_cosine` | Real Executed | `0.7213` | `0.5130` | `0.0459` | `0.0104` | `0.3043` | `0.3913` | `1.0000` | `0.4911` | `55.7` |
| University | `word2vec_cbow` *(105-CV smoke)* | Smoke Test | `0.5390` | `0.1684` | `0.0480` | `0.0107` | `0.0435` | `0.1449` | `0.8333` | `0.4110` | `23.0` |
| University | `word2vec_skipgram` *(105-CV smoke)* | Smoke Test | `0.5436` | `0.1495` | `0.0475` | `0.0153` | `0.0435` | `0.4638` | `0.2421` | `0.2640` | `23.3` |
| Research | `bm25` | Real Executed | `0.7330` | `0.5317` | **`0.0336`** | `0.0125` | `0.2754` | **`0.6957`** | `1.0000` | `0.4969` | `24.7` |
| Research | `italian_biencoder` *(BERT-IT XXL)* | Real Executed | `0.6522` | `0.2670` | `0.0438` | `0.0106` | `0.3043` | **`0.5217`** | `0.7000` | `0.4464` | `1372.4` |
| Research | `multilingual_biencoder` *(MiniLM-L12)* | Real Executed | `0.6575` | `0.3224` | `0.0411` | **`0.0066`** | `0.1594` | `0.4348` | `0.4861` | `0.2001` | `485.0` |
| Research | `finetuned_italian_biencoder` *(4-step MPS smoke)* | Smoke Test | `0.6352` | `0.2878` | `0.0439` | `0.0127` | **`0.3478`** | `0.4493` | `0.6944` | `0.4027` | `1390.2` |
| Research | `hybrid_rrf` *(BM25 + IT Bi-Encoder)* | Real Executed | `0.6967` | `0.4354` | `0.0480` | `0.0106` | `0.2319` | `0.3043` | `0.8333` | `0.4607` | `132.7` |
| Research | `hybrid_rrf_rerank` *(+ mMarco Cross-Encoder)* | Real Executed | `0.6967` | `0.4201` | `0.0420` | `0.0171` | `0.2319` | `0.3913` | `0.8333` | **`0.4979`** | `1890.9` |
| Research | `mlx_embedding` *(Apple MLX E5-Small)* | Real Executed | `0.5945` | `0.2189` | `0.0478` | `0.0103` | `0.2319` | `0.3333` | `0.8333` | `0.3833` | `4496.2` |

### Controlled Single-Factor Ablation Study (All 8/8 Executed)

| Ablation | Status | Baseline Macro-F1 | Variant Macro-F1 | $\Delta$ Macro-F1 | $\Delta$ Implicit Recall | $\Delta$ nDCG@5 |
|---|---|---:|---:|---:|---:|---:|
| 1. `keyword_vs_tfidf` | Real Executed | `0.7890` | `0.7337` | `-0.0553` | **`+0.1014`** | `-0.1083` |
| 2. `labels_vs_synonyms` | Real Executed | `0.6542` | `0.7337` | **`+0.0796`** | `+0.0000` | **`+0.3160`** |
| 3. `synonyms_vs_indicators` | Real Executed | `0.7337` | `0.7213` | `-0.0124` | **`+0.0870`** | `-0.0029` |
| 4. `cbow_vs_skipgram` | Smoke Test | `0.5390` | `0.5436` | `+0.0046` | `+0.0000` | `-0.1470` |
| 5. `pretrained_vs_finetuned` | Smoke Test | `0.6522` | `0.6352` | `-0.0170` | **`+0.0435`** | `-0.0437` |
| 6. `bm25_vs_dense` | Real Executed | `0.7330` | `0.6522` | `-0.0808` | **`+0.0290`** | `-0.0505` |
| 7. `dense_vs_hybrid` | Real Executed | `0.6522` | `0.6967` | **`+0.0445`** | `-0.0725` | **`+0.0143`** |
| 8. `hybrid_without_vs_with_reranking` | Real Executed | `0.6967` | `0.6967` | `+0.0000` | `+0.0000` | **`+0.0372`** |

### Task C — Résumé QA Benchmark (136 Held-Out Test QA Pairs, Anti-Leakage Enforced)

| Mode | Status | Token F1 | Explanation F1 | Evidence Overlap | Basic F1 | Intermediate F1 | Complex F1 | Latency (ms) | Live G-Eval |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `full_context` | Real Executed | `0.1723` | `0.1371` | `0.2107` | `0.1654` | `0.1722` | `0.1771` | `2.8` | `None` *(offline proxy)* |
| `bm25_rag` | Real Executed | `0.1859` | `0.1724` | `0.3123` | `0.1646` | `0.1913` | `0.1942` | `2.8` | `None` *(offline proxy)* |
| **`dense_rag`** | Real Executed | **`0.1954`** | **`0.1830`** | `0.3353` | **`0.1811`** | `0.2002` | **`0.1999`** | `423.3` | `None` *(offline proxy)* |
| **`hybrid_rag`** | Real Executed | `0.1931` | `0.1796` | **`0.3543`** | `0.1810` | **`0.2020`** | `0.1917` | `19.7` | `None` *(offline proxy)* |

### Contrastive Training Smoke Test (`mps` `fp16`, Dev-Only Verified Pairs)
- `nickprock/sentence-bert-base-italian-xxl-uncased`: `798` verified train pairs / `64` val pairs, `batch_size=4`, `grad_accum=2`, `max_seq_length=192`, `gradient_checkpointing=True`, `4` steps in **`56.71 s`**, peak **`1,270.44 MB`** MPS VRAM / **`912.67 MB`** RSS, loss `0.0451`, val cosine separation `0.2058`. Full 5-seed training (`configs/rtx4060_8gb.yaml`) is ready to run on NVIDIA RTX 4060 8 GB.

---

## 5. Additional Research Capabilities
- **Zero-Shot NLI Entailment (`models/zero_shot_nli.py`):** Multilingual `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` for zero-shot Italian behavioral evidence detection without lexical silver-label bias.
- **Gated Attention Pooling & E2E Résumé MIL (`models/gated_attention.py`):** Token-level gated attention pooling and résumé-level Multiple Instance Learning (Ilse et al., ICML 2018) with interpretable per-passage attention weights.
- **Tunable BM25 / BM25F (`models/lexical.py`):** Configurable `(k1, b)` and section-level field weights (`ESPERIENZA`, `PROGETTI`, `SINTESI`, `COMPETENZE`).
- **5-Page Interactive Streamlit App:** Semantic Space Explorer (2D/3D PCA & UMAP + PDF/TXT upload & projection + original-space cosine neighbors), Skill Evidence Graph (6-layer NetworkX+Plotly with clickable verbatim passage provenance), Search & QA (side-by-side comparison), Research Dashboard (benchmarks + calibration + ablations + ATS audit), and Annotation Studio (ESCO taxonomy editor + human gold annotator + Cohen's κ / Fleiss' κ / Krippendorff's α).

---

## 6. Repository Structure & Documentation
- [docs/methodology.md](docs/methodology.md) — Experimental design, zero-leakage protocol, University vs Research separation
- [docs/dataset_and_annotations.md](docs/dataset_and_annotations.md) — Validated JobResQA-IT schema, anomalies, ESCO v1.2 URIs, silver vs gold governance
- [docs/ats_benchmark_audit.md](docs/ats_benchmark_audit.md) — Verified API audit of Harly, Frappe HR, Zoho Recruit, OpenCATS
- [docs/sota_comparison.md](docs/sota_comparison.md) — SOTA comparison (JobBERT, SkillSpan, BGE-M3, Zero-Shot NLI, SPLADE, Avature JobResQA)
- [docs/status_and_blockers.md](docs/status_and_blockers.md) — Honest record of completed runs, smoke tests, and pending NVIDIA RTX 4060 / human gold items
- [notebooks/01_university_experiment_tfidf_word2vec.ipynb](notebooks/01_university_experiment_tfidf_word2vec.ipynb) — Isolated university track notebook
- `results/figures/` — 5 publication-ready 300 DPI PNG figures generated solely from executed runs
- `results/screenshots/` — 5 Playwright screenshots of the running Streamlit app

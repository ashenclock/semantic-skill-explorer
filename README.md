# Semantic Skill Explorer — Italian HR NLP Research Platform

A reproducible, leakage-free research platform for **behavioral skill evidence classification (Task A)**, **semantic evidence retrieval (Task B)**, and **résumé-based question answering (Task C)** on Italian résumés ([JobResQA-IT](https://github.com/Avature/jobresqa-benchmark), [arXiv:2601.23183](https://arxiv.org/abs/2601.23183)) grounded in the **EU ESCO v1.2.0 Italian taxonomy**.

Designed for **dual-platform execution**:
- **Apple Silicon (M1/M2/M3/M4):** native **Apple MLX** (`mlx`, `mlx-embeddings`, **`mlx-lm`** with **`Qwen3.5-4B-MLX-4bit`**) and **PyTorch MPS** (`configs/apple_mlx.yaml`).
- **NVIDIA GPU (RTX 4060 8 GB / Google Colab T4–L4 CUDA):** automatic CUDA detection, `bf16`/`fp16` mixed precision, gradient accumulation, gradient checkpointing, peak VRAM telemetry (`configs/rtx4060_8gb.yaml`, `configs/colab_l4_24gb.yaml`).
- **CPU fallback:** deterministic offline execution everywhere.

> **Ethical & Scientific Non-Diagnostic Disclaimer**  
> This platform identifies **textual evidence** (including implicit behavioral expressions) of occupational/psychological skill indicators in Italian résumés. It **does not claim to measure a person's actual psychological competence** and **must not be used for automated hiring or rejection decisions**.

---

## 1. Installation & Quickstart

Requires **Python 3.11–3.12** (3.12 recommended) and [`uv`](https://docs.astral.sh/uv/).

### macOS Apple Silicon (MLX + PyTorch MPS)
```zsh
git clone https://github.com/ashenclock/semantic-skill-explorer.git
cd semantic-skill-explorer
make setup-mlx
```

### NVIDIA RTX 4060 8 GB (Linux / Windows CUDA 12.4)
```bash
git clone https://github.com/ashenclock/semantic-skill-explorer.git
cd semantic-skill-explorer
make setup-cuda
```

### Exact Reproduction Commands
```bash
# 1. Download, validate, segment (contextual chunks, 100% span fidelity) & build zero-leakage splits
make data

# 2. Precompute & persist embedding caches (.npz) + SQLite query/pair/LLM caches (zero repeat inference)
make precompute

# 3. Run full benchmark + 8 ablations + OOF Platt calibration
.venv/bin/python scripts/run_experiments.py --config configs/apple_mlx.yaml --include-neural --include-reranker --smoke-train

# 4. Run blind multi-agent panel consensus, gated ensemble, ATS gap proxy, and local LLM QA mode comparison
.venv/bin/python scripts/build_panel_consensus.py <panel_annotation_dir>
.venv/bin/python scripts/run_gated_ensemble_blind_panel.py
.venv/bin/python scripts/run_ats_lexical_gap_analysis.py
.venv/bin/python scripts/run_local_llm_qa_modes.py

# 5. Colab CUDA v2 Hard-Negative + Contextual Chunking job & unified merge + 6 publication figures
colab exec -s sse-v2 --timeout 0 -f scripts/colab_v2_hardneg_job.py
.venv/bin/python scripts/merge_experiment_results.py

# 6. Task C Résumé QA benchmark (136 held-out questions) & External ATS contract audit
make qa
make ats

# 7. Launch the 5-page Streamlit Research App
make app

# 8. Lint, full test suite (unit + contract + cache + gated ensemble + Playwright E2E), and screenshots
make lint
.venv/bin/python -m pytest -v -m "not live_api"
make screenshots
```

---

## 2. Dataset & Zero-Leakage Protocol (`jobresqa.it.tsv`)

- **581 QA rows** (`language="it"`, `Complex`: 214, `Intermediate`: 213, `Basic`: 154)
- **105 unique résumés** (SHA-256 deduplicated), segmented into **3,342 section-aware contextual Italian passages** (`[SEZIONE: ... | CONTESTO: ...]`, `100%` exact `char_start:char_end` span integrity)
- **101 unique `jd_id`s** (`103` JD hashes; `4` shared JDs grouped into **101 bipartite connected components**)
- **Zero-leakage split (`seed=42`, 0/7 overlaps):** **80 dev résumés** (`5` folds, `2,640` passages) + **25 held-out test résumés** (`702` passages, `2,106` pairs)
- **Strict label governance:**
  - `data/annotations/human_gold_annotations.csv`: untouched (header-only), reserved strictly for human psychologists.
  - `data/annotations/llm_panel_silver_{dev,test,consensus}.csv`: 3-persona blind semantic panel (`psychometrician`, `skeptic`, `linguist`, **Fleiss' $\kappa = 0.9079$**, `200/251 = 79.7%` implicit; `61` disagreements queued in `human_priority_review_queue.csv`). Explicitly tagged `label_source="silver_weak"`, `annotator_id="llm_panel_consensus_v1"`.
  - `data/annotations/silver_labels.csv`: initial rule-assisted `silver_weak` baseline labels.

---

## 3. Unified Real Benchmark Results (Held-Out Test: 25 CVs / 702 Passages)

### A. Blind 3-Agent Semantic Panel Consensus (`llm_panel_consensus_v1`, 2,106 Pairs, 79.7% Implicit)

| Model | Hardware | Macro-F1 (95% CI) | Cal. Pos-F1 | PR-AUC (95% CI) | Brier | Impl. Rec (F2) | MRR | nDCG@5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`finetuned_v2_hardneg`** *(110M + ctx + hard neg)* | Colab T4 (`bf16`) | **`0.8220`** `[0.794, 0.852]` | `0.4899` | **`0.7412`** `[0.690, 0.798]` | `0.0817` | `0.645` | **`1.0000`** | **`0.7293`** |
| `hybrid_rrf_v2` *(BM25 + v2)* | Colab T4 (`bf16`) | `0.7518` `[0.713, 0.786]` | `0.4663` | `0.7280` `[0.674, 0.784]` | `0.1351` | `0.530` | **`1.0000`** | `0.6276` |
| `hybrid_rrf_v2_rerank` *(+ **`BGE-Reranker-v2-m3`**)* | Colab T4 (`bf16`) | `0.7518` `[0.713, 0.786]` | **`0.5362`** | `0.7043` `[0.646, 0.762]` | `0.1053` | `0.535` | **`1.0000`** | `0.5398` |
| `tfidf_cosine` | Colab T4 / CPU | `0.7460` `[0.719, 0.774]` | `0.4254` | `0.6002` `[0.511, 0.678]` | `0.1318` | `0.710` | **`1.0000`** | `0.5788` |
| `exact_keyword` | Colab T4 / CPU | `0.7359` `[0.699, 0.765]` | `0.4459` | `0.5125` `[0.420, 0.589]` | `0.1352` | `0.635` | `0.8333` | `0.4469` |
| `gated_fusion_ensemble` *(5 cached models + sections)* | Apple M1 (MLX+MPS) | `0.7199` `[0.680, 0.752]` | `0.5180` | `0.5341` `[0.432, 0.622]` | `0.0833` | `0.405` | **`1.0000`** | `0.6220` |
| `italian_biencoder` *(pretrained SBERT-IT)* | Colab T4 (`bf16`) | `0.6922` `[0.645, 0.733]` | `0.2951` | `0.4593` `[0.356, 0.554]` | `0.1265` | **`0.785`** | **`1.0000`** | `0.7192` |
| `bm25` *(Okapi)* | Colab T4 / CPU | `0.6602` `[0.612, 0.708]` | `0.5330` | `0.5951` `[0.518, 0.665]` | **`0.0753`** | `0.560` | **`1.0000`** | `0.6021` |
| `bge_m3_zeroshot` *(**`BAAI/bge-m3`**, 568M)* | Colab T4 (`bf16`) | `0.6345` `[0.597, 0.672]` | `0.2760` | `0.3194` `[0.269, 0.380]` | `0.1298` | `0.745` | `0.8333` | `0.4850` |
| `hybrid_rrf_bge_m3` | Colab T4 (`bf16`) | `0.6341` `[0.584, 0.677]` | `0.3789` | `0.5119` `[0.451, 0.577]` | `0.1352` | **`0.785`** | **`1.0000`** | `0.4824` |

### B. Résumé-Level Multi-Backbone Gated Attention MIL (Ilse et al., ICML 2018)
- **Blind Panel (25 held-out CVs):** **`tri_it_mlx_multi`** (`[SBERT-IT ; MLX E5 ; MiniLM]`): **`mean PR-AUC = 0.9339`**, **`mean Macro-F1 = 0.5880`**, **`81.54%` candidate recall (`53/65`)** (vs `italian_biencoder` `0.9112`, `dual_it_plus_mlx` `0.9039`, `mlx_embedding` `0.8928`).
- **Lexical-ATS Filter Gap Proxy (`execution_mode="lexical_ats_semantics_proxy"`, NOT live API):** `ats_sql_like_canonical` misses **`43/65` (`66.2%`)** candidates (`0.5%` implicit passage recall); `ats_boolean_expanded` misses **`30/65` (`46.2%`)** (`8.0%` implicit passage recall).

### C. Legacy `silver_weak` CUDA v1 + Apple MLX & Controlled Ablations
- Full 11-model benchmark (`results/experiments/benchmark_results.csv`), all 8/8 controlled ablations (`ablation_results.csv`), 5-seed training stability (`colab_5seed_training.json`, `mean val = 0.4445 ± 0.0086`, peak VRAM `2.50 GB`), `BGE-M3` Gated Attention MIL (`leadership` PR-AUC `0.9746`), and honest negative Zero-Shot NLI result (`mDeBERTa-v3` raw `0.5`: `PR-AUC = 0.0710`, `ECE = 0.9442`).

### D. Task C Résumé QA — Local **`Qwen3.5-4B-MLX-4bit`** (Apple M1 8 GB, 12 Stratified Held-Out Questions)

| Mode | Token F1 | Short Answer F1 | Evidence Overlap | Local G-Eval (4B) | Mean Latency |
|---|---:|---:|---:|---:|---:|
| `extractive_hybrid_rag_k4` | `0.2177` | `0.1572` | `0.4163` | — | `61.3 ms` |
| `qwen35_4b_hybrid_rag_k4` *(SQLite cached)* | `0.2888` | `0.1621` | `0.4848` | `0.6333` | **`39.3 ms`** |
| **`qwen35_4b_hybrid_rag_k8`** *(contextual)* | `0.3033` | `0.1828` | **`0.5675`** | **`0.6500`** | `17.4 s` *(cold; cached after)* |
| **`qwen35_4b_full_context`** *(capped 3k chars)* | **`0.3119`** | **`0.2214`** | `0.5135` | **`0.6500`** | `16.2 s` *(cold; cached after)* |

*(Full 136-question extractive Task C comparison across `full_context`, `bm25_rag`, `dense_rag`, and `hybrid_rag` is in `results/experiments/qa_benchmark.csv`.)*

---

## 4. Documentation & Artifacts
- [docs/methodology.md](docs/methodology.md) — Experimental design, zero-leakage protocol, University vs Research tracks
- [docs/dataset_and_annotations.md](docs/dataset_and_annotations.md) — JobResQA-IT schema, anomalies, ESCO v1.2 URIs, silver vs gold governance
- [docs/ats_benchmark_audit.md](docs/ats_benchmark_audit.md) — Verified API audit (Harly, Frappe HR, Zoho Recruit, OpenCATS) + Lexical-ATS Filter Gap proxy
- [docs/sota_comparison.md](docs/sota_comparison.md) — Full SOTA comparison, blind panel v2, multi-backbone MIL, Zero-Shot NLI, and next upgrades
- [docs/status_and_blockers.md](docs/status_and_blockers.md) — Verified runs, smoke tests, and remaining human/API items
- `results/figures/` — 6 publication-ready 300-DPI PNG figures generated strictly from real executed runs
- `results/screenshots/` — 5 Playwright screenshots of the running 5-page Streamlit app

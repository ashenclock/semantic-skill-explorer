# Semantic Skill Explorer — Italian HR NLP Research Platform

A reproducible, leakage-free research platform for **behavioral skill evidence classification (Task A)**, **semantic evidence retrieval (Task B)**, and **résumé-based question answering (Task C)** on Italian résumés ([JobResQA-IT](https://github.com/Avature/jobresqa-benchmark), [arXiv:2601.23183](https://arxiv.org/abs/2601.23183)) grounded in the **EU ESCO v1.2.0 Italian taxonomy**.

Designed for **dual-platform execution**:
- **Apple Silicon (M1/M2/M3/M4):** instant local execution using precomputed `.npz` embeddings, SQLite caches, and native **Apple MLX** (`Qwen3.5-4B-MLX-4bit` for local QA) — zero local heavy training required.
- **NVIDIA GPU (RTX 4060 8 GB / Google Colab Tesla T4 CUDA):** automatic CUDA detection, `bf16`/`fp16` mixed precision, gradient accumulation, gradient checkpointing, and peak VRAM telemetry.
- **CPU fallback:** deterministic offline execution everywhere.

> **Ethical & Scientific Non-Diagnostic Disclaimer**  
> This platform identifies **textual evidence** (including implicit behavioral expressions) of occupational/psychological skill indicators in Italian résumés. It **does not claim to measure a person's actual psychological competence** and **must not be used for automated hiring or rejection decisions**.

---

## 1. Installation & Quickstart

Requires **Python 3.11–3.12** (3.12 recommended) and [`uv`](https://docs.astral.sh/uv/).

```zsh
git clone https://github.com/ashenclock/semantic-skill-explorer.git
cd semantic-skill-explorer
make setup-mlx   # macOS Apple Silicon (or `make setup-cuda` on NVIDIA RTX 4060 8 GB)
```

### Exact Reproduction Commands
```bash
# 1. Download, validate, segment (contextual chunks, 100% span fidelity) & build zero-leakage splits
make data

# 2. Precompute & persist embedding caches (.npz) + SQLite query/pair/LLM caches
make precompute

# 3. Colab T4 18-model SOTA head-to-head comparison & compact winner export (`best_small_sota`)
colab exec -s sse-sota --timeout 0 -f scripts/colab_sota_comparison_job.py
colab exec -s sse-export --timeout 540 -f scripts/colab_export_winner_fast.py

# 4. Launch the FastAPI + React SPA (single port, zero local GPU inference)
make app   # builds frontend/dist if needed, then serves http://127.0.0.1:8000

# 5. Lint, tests (clustering + FastAPI + Playwright E2E), and screenshots
.venv/bin/python -m ruff check src tests scripts
(cd frontend && npx tsc --noEmit && npm run build)
.venv/bin/python -m pytest -v -m "not live_api"
.venv/bin/python scripts/capture_screenshots.py
```

---

## 2. Dataset & Zero-Leakage Protocol (`jobresqa.it.tsv`)

- **581 QA rows** (`language="it"`, `Complex`: 214, `Intermediate`: 213, `Basic`: 154)
- **105 unique résumés** (SHA-256 deduplicated), segmented into **3,342 section-aware contextual Italian passages** (`100%` exact `char_start:char_end` span integrity)
- **101 unique `jd_id`s** (`101` bipartite connected components)
- **Zero-leakage split (`seed=42`, 0/7 overlaps):** **80 dev résumés** (`5` folds, `2,640` passages) + **25 held-out test résumés** (`702` passages, `2,106` pairs)
- **Strict label governance:**
  - `data/annotations/human_gold_annotations.csv`: untouched (header-only), reserved strictly for human psychologists.
  - `data/annotations/llm_panel_silver_{dev,test,consensus}.csv`: 3-persona blind semantic panel (**Fleiss' $\kappa = 0.9079$**, `200/251 = 79.7%` implicit; `61` disagreements in `human_priority_review_queue.csv`), explicitly tagged `label_source="silver_weak"`.

---

## 3. Colab T4 18-Model SOTA Head-to-Head Results (25 Held-Out CVs, 2,106 Pairs)

Full table in [`results/experiments/sota_head_to_head_benchmark.csv`](results/experiments/sota_head_to_head_benchmark.csv) and [`docs/sota_comparison.md`](docs/sota_comparison.md); 300-DPI chart in [`results/figures/sota_head_to_head_comparison.png`](results/figures/sota_head_to_head_comparison.png).

| Model | Params | Category | PR-AUC [95% CI] | Macro-F1 | nDCG@5 | Impl. Recall (F2) |
|---|---:|---|---:|---:|---:|---:|
| **`finetuned_v2_hardneg_110m`** *(exported `best_small_sota`)* | **110.7M** | Fine-tuned IT | **`0.7401`** `[0.685, 0.798]` | **`0.8218`** | **`0.7293`** | `0.630` |
| `hybrid_rrf_v2` *(BM25 + v2)* | 110.7M | Hybrid RRF | `0.7280` `[0.674, 0.784]` | `0.7518` | `0.6276` | `0.530` |
| **`finetuned_e5_base_hardneg_278m`** | **278.0M** | Fine-tuned Multi | **`0.7063`** `[0.651, 0.763]` | **`0.7733`** | `0.6116` | `0.610` |
| `hybrid_rrf_v2_rerank` *(+ `BGE-Reranker-v2-m3`)* | 678.0M | Hybrid + Rerank | `0.7043` `[0.646, 0.762]` | `0.7518` | `0.5398` | `0.535` |
| `tfidf_cosine` / `bm25` / `exact_keyword` | lex | Lexical | `0.6002` / `0.5951` / `0.5125` | `0.746` / `0.660` / `0.736` | `0.579` / `0.602` / `0.447` | `0.710` / `0.560` / `0.635` |
| `gated_fusion_ensemble` *(5 cached models)* | 300.0M | Ensemble | `0.5341` `[0.432, 0.622]` | `0.7199` | `0.6220` | `0.405` |
| `Qwen/Qwen3-Embedding-0.6B` | 595.8M | Zero-shot MTEB | `0.4764` `[0.390, 0.557]` | `0.6890` | `0.5407` | `0.575` |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | 567.8M | Zero-shot MTEB | `0.3996` `[0.332, 0.468]` | `0.6562` | `0.3515` | `0.720` |
| `DeepMount00/Ita-Search` | 595.8M | Zero-shot IT | `0.3937` `[0.324, 0.464]` | `0.6562` | `0.3222` | **`0.850`** |
| `TechWolf/JobBERT-v3` | 278.0M | HR-Domain SOTA | `0.3795` `[0.288, 0.471]` | `0.6381` | `0.4530` | `0.825` |
| `intfloat/multilingual-e5-large-instruct` | 559.9M | Zero-shot MTEB | `0.3790` `[0.304, 0.456]` | `0.6254` | `0.3025` | `0.720` |
| `BAAI/bge-m3` | 568.0M | Zero-shot MTEB | `0.3194` `[0.269, 0.380]` | `0.6345` | `0.4850` | `0.745` |
| `TechWolf/ConTeXT-Skill-Extraction-base` | 109.5M | HR-Domain SOTA | `0.2757` `[0.216, 0.348]` | `0.6055` | `0.3980` | `0.575` |
| `intfloat/multilingual-e5-base` | 278.0M | Zero-shot MTEB | `0.2030` `[0.163, 0.255]` | `0.5274` | `0.2599` | `0.810` |

- **Candidate-Level Open-Source ATS & AI-ATS Benchmark (Colab T4, 25 Held-Out CVs, 65 true pairs / 10 negatives):** `srbhr/Resume-Matcher` v1.4 (`22/65`, `66.2%` missed base; `35/65`, `46.2%` missed with 110 ESCO synonyms), `TechWolf/JobBERT-v3` (`57/65`, `7/10` FP, PR-AUC `0.9383`), `Qwen3-Embedding-0.6B` (`54/65`, `5/10` FP, PR-AUC `0.9518`), `Qwen2.5-3B-Instruct` fp16 (`62/65`, `8/10` FP, PR-AUC `0.9524`, `2.5s/CV`), vs **`best_small_sota` 110M (`55/65`, `15.4%` missed, `4/10` FP, PR-AUC `0.9822`)**. Chart: [`results/figures/ats_candidate_comparison.png`](results/figures/ats_candidate_comparison.png).
- **Redesigned FastAPI + React SPA (6 Guided Routes):** `Home`, `Cerca & Carica CV`, `3 Cluster & CV`, `Evidenze` (card view + 6-layer graph), `Confronto ATS` (stacked bar chart + 18 models), and `Revisione` (blind human review queue + ESCO editor). Zero local GPU inference or external ATS hosting.
- **Résumé-level Tri-Backbone Gated Attention MIL (`1536d`):** **`mean PR-AUC = 0.9339`**, **`81.54%` candidate recall (`53/65`)** vs lexical SQL-LIKE proxy (`66.2%` missed candidates).
- **Original-Space 3-Cluster & Medoid Analysis (Blind 25-CV Panel, `n=152` single-skill positives):** `italian_biencoder` pretrained (`Silhouette=0.0860`, `ARI=0.0230`, `NMI=0.1604`) vs **`best_small_sota` fine-tuned** (`Silhouette=0.3265`, true-label `0.2889`, **`ARI=0.7361`**, **`NMI=0.6619`**). Global Medoid CV: **`01353`** (`cos=0.9611`).
- **Local Task C QA (`Qwen3.5-4B-MLX-4bit`, SQLite cache):** `k=4` (`0.2888` F1, `39.3 ms` hit), `k=8` (`0.3033` F1, `0.5675` overlap), `full_context` (`0.3119` F1, `0.6500` Local G-Eval).

---

## 4. Academic Papers (Compiled PDFs)
- **Course Exam Elaborato Draft (≤5 pp. excl. bib, strictly course-compliant, Gate G0–G2 open):** [`paper/submission/Elaborato_LC_Chiara_DRAFT.pdf`](paper/submission/Elaborato_LC_Chiara_DRAFT.pdf) (**4 pp.**, Type 1 `lmodern` + `microtype` + TikZ)
- **Extended Technical Report (separate from exam draft, full SOTA, ATS benchmark & figures):** [`paper/extended/Relazione_tecnica_estesa.pdf`](paper/extended/Relazione_tecnica_estesa.pdf) (**8 pp.**, Type 1 `lmodern` + `microtype` + TikZ + 15 cited references)

---

## 5. Documentation & Artifacts
- [`docs/methodology.md`](docs/methodology.md) — Experimental design, zero-leakage protocol, University vs Research tracks
- [`docs/dataset_and_annotations.md`](docs/dataset_and_annotations.md) — JobResQA-IT schema, ESCO v1.2.0 URIs, silver vs gold governance
- [`docs/ats_benchmark_audit.md`](docs/ats_benchmark_audit.md) — Verified API audit (Harly, Frappe HR, Zoho Recruit, OpenCATS) + Real AI-ATS testing guide
- [`docs/sota_comparison.md`](docs/sota_comparison.md) — Full 18-model SOTA comparison & architectural upgrades
- [`docs/status_and_blockers.md`](docs/status_and_blockers.md) — Verified runs, Colab CCU balance, and remaining human/API items
- [`LICENSE`](LICENSE) — MIT License (2026 Antonio Spedito)

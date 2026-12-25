# State-of-the-Art (SOTA) Architectural & Empirical Comparison — Italian HR NLP

This document positions **Semantic Skill Explorer** honestly against current academic and industrial State-of-the-Art (SOTA) in HR skill extraction, implicit behavioral evidence detection, semantic IR, and résumé QA.

---

## 1. Empirical Results Summary (Real Executed — Zero Fabrication)

### A. 18-Model Head-to-Head SOTA Benchmark on Blind 3-Agent Panel (`llm_panel_consensus_v1`, 25 Held-Out CVs, 702 Passages, 2,106 Pairs)
- **Inter-annotator reliability (strictly blind, zero regex):** **Fleiss' $\kappa = 0.9079$** (`leadership`: `0.9182`, `problem_solving`: `0.9076`, `teamwork`: `0.8780`; pairwise Cohen's $\kappa$: `0.8826–0.9355`). **251 positives** (`220` unanimous 3/3, `31` 2/3), **`200 / 251` (79.7%) implicit**.
- **DEV hard-negative mining (80 CVs, 531 pooled candidates, 2 personas):** Cohen's $\kappa = 0.8669$, **`385` verified positives** + **`1,128` verified hard-negative pairs**.
- **Label governance:** Tagged `label_source="silver_weak"`, `annotator_id="llm_panel_consensus_v1"`; `data/annotations/human_gold_annotations.csv` remains header-only for real human psychologists (`61` disagreement items queued in `human_priority_review_queue.csv`).
- **Source artifact:** `results/experiments/sota_head_to_head_benchmark.{csv,json}` and `results/figures/sota_head_to_head_comparison.png`. Models marked `*` executed in isolated subprocesses on Google Colab Tesla T4 (`sse-sota2`, 15m39s, `0.28` CCU).

| Model | Params | Category | PR-AUC [95% CI] | Macro-F1 | nDCG@5 | Impl. Recall (F2) |
|---|---:|---|---:|---:|---:|---:|
| **`finetuned_v2_hardneg_110m`* *(exported as `best_small_sota`)* | **110.7M** | Fine-tuned IT | **`0.7401`** `[0.685, 0.798]` | **`0.8218`** | **`0.7293`** | `0.630` |
| `hybrid_rrf_v2` *(BM25 + v2)* | 110.7M | Hybrid RRF | `0.7280` `[0.674, 0.784]` | `0.7518` | `0.6276` | `0.530` |
| **`finetuned_e5_base_hardneg_278m`* | **278.0M** | Fine-tuned Multi | **`0.7063`** `[0.651, 0.763]` | **`0.7733`** | `0.6116` | `0.610` |
| `hybrid_rrf_v2_rerank` *(+ `BGE-Reranker-v2-m3`)* | 678.0M | Hybrid + Rerank | `0.7043` `[0.646, 0.762]` | `0.7518` | `0.5398` | `0.535` |
| `tfidf_cosine` | lex | Lexical | `0.6002` `[0.511, 0.678]` | `0.7460` | `0.5788` | `0.710` |
| `bm25` *(Okapi)* | lex | Lexical | `0.5951` `[0.518, 0.665]` | `0.6602` | `0.6021` | `0.560` |
| `gated_fusion_ensemble` *(5 cached models + sections)* | 300.0M | Ensemble | `0.5341` `[0.432, 0.622]` | `0.7199` | `0.6220` | `0.405` |
| `exact_keyword` | lex | Lexical | `0.5125` `[0.420, 0.589]` | `0.7359` | `0.4469` | `0.635` |
| `hybrid_rrf_bge_m3` | 568.0M | Hybrid RRF | `0.5119` `[0.451, 0.577]` | `0.6341` | `0.4824` | `0.785` |
| `Qwen/Qwen3-Embedding-0.6B`* | 595.8M | Zero-shot MTEB | `0.4764` `[0.390, 0.557]` | `0.6890` | `0.5407` | `0.575` |
| `italian_biencoder` *(pretrained SBERT-IT)* | 110.7M | Pretrained IT | `0.4593` `[0.356, 0.554]` | `0.6922` | `0.7192` | `0.785` |
| `Snowflake/snowflake-arctic-embed-l-v2.0`* | 567.8M | Zero-shot MTEB | `0.3996` `[0.332, 0.468]` | `0.6562` | `0.3515` | `0.720` |
| `DeepMount00/Ita-Search`* | 595.8M | Zero-shot IT | `0.3937` `[0.324, 0.464]` | `0.6562` | `0.3222` | **`0.850`** |
| `TechWolf/JobBERT-v3`* | 278.0M | HR-Domain SOTA | `0.3795` `[0.288, 0.471]` | `0.6381` | `0.4530` | `0.825` |
| `intfloat/multilingual-e5-large-instruct`* | 559.9M | Zero-shot MTEB | `0.3790` `[0.304, 0.456]` | `0.6254` | `0.3025` | `0.720` |
| `BAAI/bge-m3` | 568.0M | Zero-shot MTEB | `0.3194` `[0.269, 0.380]` | `0.6345` | `0.4850` | `0.745` |
| `TechWolf/ConTeXT-Skill-Extraction-base`* | 109.5M | HR-Domain SOTA | `0.2757` `[0.216, 0.348]` | `0.6055` | `0.3980` | `0.575` |
| `intfloat/multilingual-e5-base`* | 278.0M | Zero-shot MTEB | `0.2030` `[0.163, 0.255]` | `0.5274` | `0.2599` | `0.810` |

*(Note: original `blind_panel_benchmark.json` run of `finetuned_v2_hardneg` achieved `PR-AUC 0.7412`, `Macro-F1 0.8220`; exact Colab T4 re-run `sse-sota2` + exported `sse-export2` checkpoint both reproduced `PR-AUC 0.7401`, `Macro-F1 0.8218`, `nDCG@5 0.7293`, `P@5 1.0`, `MRR 1.0` in `111.6–113.0 s` and `2,361.53 MB` VRAM.)*

**Key Scientific Findings:**
- **Domain adaptation + hard negatives beats 5.4× larger zero-shot SOTA:** `finetuned_v2_hardneg_110m` (110.7M) beats **`Qwen3-Embedding-0.6B`** (`+0.264` PR-AUC), **`Snowflake Arctic-Embed-L v2`** (`+0.341`), **`DeepMount00/Ita-Search`** (`+0.346`), **`TechWolf/JobBERT-v3`** (`+0.361`), and **`BAAI/bge-m3`** (`+0.421`).
- **Generalizes across architectures:** Hard-negative contrastive fine-tuning lifts **`intfloat/multilingual-e5-base`** from `0.2030` to **`0.7063`** (`+0.503` PR-AUC, `226.7 s`, `5,765.6 MB` VRAM) and **`SBERT-IT`** from `0.4593` to **`0.7401`** (`+0.281` PR-AUC).
- **Local Zero-Inference Deployment:** Exported `best_small_sota` (`models/checkpoints/best_small_sota/`, `422 MB` safetensors, gitignored), precomputed `(3342, 768)` float32 NPZ passage cache, 20 SQLite query vectors (`42` total rows in `data/cache/query_vectors.sqlite`), and 90 precomputed graph predictions (`results/experiments/best_small_sota_graph_predictions.json`) are unpacked locally so the FastAPI + React SPA runs instantaneously with ZERO local neural inference.

### A2. Candidate-Level Open-Source ATS & AI-ATS Comparison (Colab T4, 25 Held-Out CVs, 65 True Pairs / 10 Negatives)
- Executed via `scripts/colab_opensource_ats_benchmark.py` (`sse-ats` + `sse-jobbert`, `0.06` CCU, `errors = {}`, thresholds tuned strictly on dev fold 1); chart: `results/figures/ats_candidate_comparison.png`.
- `srbhr/Resume-Matcher` v1.4 (`text_match.py`): `22/65` (`66.2%` missed, `0/10` FP, PR-AUC `0.9051`) base; `35/65` (`46.2%` missed, `0/10` FP, PR-AUC `0.9323`) with 110 ESCO synonyms.
- `TechWolf/JobBERT-v3` (278M, plain fallback): `57/65` (`12.3%` missed, **`7/10` FP**, PR-AUC `0.9383`, `90.2 ms/cv`).
- `Qwen/Qwen3-Embedding-0.6B` (596M): `54/65` (`16.9%` missed, `5/10` FP, PR-AUC `0.9518`, `173.6 ms/cv`).
- `Qwen/Qwen2.5-3B-Instruct` (fp16 JSON screener): `62/65` (`4.6%` missed, **`8/10` FP**, PR-AUC `0.9524`, `2,534.8 ms/cv`).
- **`best_small_sota` (110.7M, 27× smaller than Qwen2.5-3B):** **`55/65` (`15.4%` missed, `4/10` FP, PR-AUC `0.9822`)** — highest ranking PR-AUC and half the false positives of `Qwen2.5-3B`.

### B. Résumé-Level Gated Attention MIL (Ilse et al., ICML 2018)
- **Blind 3-Agent Semantic Panel (`25` held-out CVs, cached embeddings):**
  - `mlx_embedding` (384d): `mean PR-AUC = 0.8928`, `mean Macro-F1 = 0.4639`
  - `dual_it_plus_mlx` (1152d): `mean PR-AUC = 0.9039`, `mean Macro-F1 = 0.4998`
  - `italian_biencoder` (768d): `mean PR-AUC = 0.9112`, `mean Macro-F1 = 0.5084`
  - **`tri_it_mlx_multi` (1536d, `[SBERT-IT ; MLX E5 ; MiniLM]`)**: **`mean PR-AUC = 0.9339`**, **`mean Macro-F1 = 0.5880`**, **`81.54%` candidate recall (`53/65`)**.
- **Legacy `silver_weak` (`BAAI/bge-m3`, Colab T4):** `leadership` PR-AUC **`0.9746`**, `problem_solving` **`0.7959`**, `teamwork` **`0.7734`**.

### C. Legacy `silver_weak` CUDA v1 Suite & Negative Result (Zero-Shot NLI)
- **5-seed Contrastive Training Stability (`colab_5seed_training.json`):** `mean = 0.4445 ± 0.0086`, peak VRAM `2.50 GB`.
- **Pretrained → 5-seed Fine-tuned (`ablation #5`):** $\Delta\text{Macro-F1} = +0.0846$ (95% CI **`[+0.0498, +0.1271]`**), PR-AUC `0.2670 → 0.5162` (**+93.4%**).
- **Zero-Shot NLI Negative Result (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, raw threshold `0.5`):** Macro-F1 `0.0484`, PR-AUC `0.0710`, ECE `0.9442`.

---

## 2. Architectural Landscape Comparison

| Dimension | Literature / Industry SOTA (2025–2026) | Semantic Skill Explorer (Implemented) | Next High-ROI Upgrades |
|---|---|---|---|
| **Taxonomy Grounding** | **ESCO v1.2** multilingual interlingua + SkillSpan guidelines | Live-verified EU **ESCO v1.2.0 Italian** URIs + editable psychological definitions, behavioral indicators & pos/neg examples | Expand from 3 soft skills to full transversal ESCO graph |
| **Contextual Retrieval** | Contextual Chunking + **Qwen3-Emb** / **Arctic-L v2** / **JobBERT-v3** / **BGE-M3** | Structural `[SEZIONE: ... | CONTESTO: ...]` chunks + 18-model Colab T4 head-to-head + locally cached **`best_small_sota`** (110.7M, PR-AUC `0.7401`) | LoRA (`r=8`) on `Qwen3-Embedding-0.6B` or `BAAI/bge-m3` with MarginMSE distillation |
| **Gated Ensemble & MIL** | Learned Mixture-of-Experts fusion & **Gated Attention MIL** | `PerSkillGatedFusion` + **`tri_it_mlx_multi` GatedAttentionMIL** (PR-AUC `0.9339`) | Feed `best_small_sota` + `BGE-Reranker-v2-m3` logits into `PerSkillGatedFusion` |
| **Real AI-ATS Benchmarking** | Documented commercial HR-AI APIs (Affinda, Textkernel, TechWolf, Lightcast) | Offline contract adapters (Harly, Frappe HR, Zoho Recruit, OpenCATS) + Lexical-ATS proxy + verified live testing guide ([ats_benchmark_audit.md](ats_benchmark_audit.md)) | Run synthetic CVs against Affinda 14-day sandbox / open-source `Resume-Matcher` |
| **Local LLM QA & Caching** | Quantized open instruct LLMs + JobResQA G-Eval (arXiv:2601.23183) | **`Qwen3.5-4B-MLX-4bit`** (Apple M1 8 GB) + persistent NPZ/SQLite caches | Frontier API G-Eval judge on all 136 held-out test QA pairs |
| **Human Gold Governance** | Multi-annotator consensus + adjudication queue | 3-persona blind panel (`Fleiss' κ = 0.9079`) + `human_priority_review_queue.csv` (61 items) + Annotation Studio | Psychologist adjudication of ≥150 real human annotations (`human_gold_annotations.csv`) |

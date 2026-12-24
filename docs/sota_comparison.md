# State-of-the-Art (SOTA) Architectural & Empirical Comparison — Italian HR NLP

This document positions **Semantic Skill Explorer** honestly against current academic and industrial State-of-the-Art (SOTA) in HR skill extraction, implicit behavioral evidence detection, semantic IR, and résumé QA.

---

## 1. Empirical Results Summary (Real Executed — Zero Fabrication)

### A. Blind 3-Agent Semantic Panel Consensus (`llm_panel_consensus_v1`, 25 Held-Out CVs, 702 Passages, 2,106 Pairs)
- **Inter-annotator reliability (strictly blind, zero regex):** **Fleiss' $\kappa = 0.9079$** (`leadership`: `0.9182`, `problem_solving`: `0.9076`, `teamwork`: `0.8780`; pairwise Cohen's $\kappa$: `0.8826–0.9355`). **251 positives** (`220` unanimous 3/3, `31` 2/3), **`200 / 251` (79.7%) implicit**.
- **DEV hard-negative mining (80 CVs, 531 pooled candidates, 2 personas):** Cohen's $\kappa = 0.8669$, **`385` verified positives** + **`1,128` verified hard-negative pairs**.
- **Label governance:** Tagged `label_source="silver_weak"`, `annotator_id="llm_panel_consensus_v1"`; `data/annotations/human_gold_annotations.csv` remains header-only for real human psychologists (`61` disagreement items queued in `human_priority_review_queue.csv`).

| Model | Hardware | Macro-F1 (95% CI) | Cal. Pos-F1 | PR-AUC (95% CI) | Brier | Impl. Recall (F2) | MRR | nDCG@5 |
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

*(Exact values for `gated_fusion_ensemble` including CIs, Brier, ECE, and MRR are recorded in `results/experiments/gated_ensemble_blind_panel.json`.)*

**Key Scientific Findings:**
- **Domain adaptation + hard negatives beats zero-shot 5× larger encoders:** `finetuned_v2_hardneg` (110M) outperforms **`BAAI/bge-m3` zero-shot (568M)** by **`+0.4218` PR-AUC** (`0.7412` vs `0.3194`) and **`+0.1875` Macro-F1** with completely non-overlapping 95% CIs!
- **Hard-negative mining fixes top-k ranking:** Compared to pretrained `italian_biencoder`, `finetuned_v2_hardneg` improves PR-AUC by **`+0.2819`** (`+61.4%`), Macro-F1 by **`+0.1298`**, and lifts `P@5` to **`1.0000`** and `nDCG@5` to **`0.7293`**.
- **Reranking boosts calibrated precision-recall balance:** `hybrid_rrf_v2_rerank` (`BAAI/bge-reranker-v2-m3`) achieves the highest **Calibrated Positive-F1 (`0.5362`)** across all 10 models on the blind panel.

### B. Résumé-Level Gated Attention MIL (Ilse et al., ICML 2018)
- **Blind 3-Agent Semantic Panel (`25` held-out CVs, cached embeddings):**
  - `mlx_embedding` (384d): `mean PR-AUC = 0.8928`, `mean Macro-F1 = 0.4639`
  - `dual_it_plus_mlx` (1152d): `mean PR-AUC = 0.9039`, `mean Macro-F1 = 0.4998`
  - `italian_biencoder` (768d): `mean PR-AUC = 0.9112`, `mean Macro-F1 = 0.5084`
  - **`tri_it_mlx_multi` (1536d, `[SBERT-IT ; MLX E5 ; MiniLM]`)**: **`mean PR-AUC = 0.9339`**, **`mean Macro-F1 = 0.5880`**, **`81.54%` candidate recall (`53/65`)**!
- **Legacy `silver_weak` (`BAAI/bge-m3`, Colab T4):** `leadership` PR-AUC **`0.9746`**, `problem_solving` **`0.7959`**, `teamwork` **`0.7734`**, concentrating `98–100%` attention mass on the exact implicit supporting passage.

### C. Legacy `silver_weak` CUDA v1 Suite & Negative Result (Zero-Shot NLI)
- **5-seed Contrastive Training Stability (`colab_5seed_training.json`):** `0.4436 / 0.4372 / 0.4472 / 0.4356 / 0.4589` (`mean = 0.4445 ± 0.0086`, peak VRAM `2.50 GB`).
- **Pretrained → 5-seed Fine-tuned (`ablation #5`):** $\Delta\text{Macro-F1} = +0.0846$ (95% CI **`[+0.0498, +0.1271]`**), PR-AUC `0.2670 → 0.5162` (**+93.4%**), best Brier (`0.0332`) & ECE (`0.0065`).
- **Zero-Shot NLI Negative Result (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, uncalibrated threshold `0.5`):** Macro-F1 `0.0484`, PR-AUC `0.0710`, ECE `0.9442` — collapses to all-positive under 95% negative imbalance without Stage-1 pre-filtering + OOF calibration.

---

## 2. Architectural Landscape Comparison

| Dimension | Literature / Industry SOTA (2025–2026) | Semantic Skill Explorer (Implemented) | Next High-ROI Upgrades |
|---|---|---|---|
| **Taxonomy Grounding** | **ESCO v1.2** multilingual interlingua + SkillSpan guidelines | Live-verified EU **ESCO v1.2.0 Italian** URIs + editable psychological definitions, behavioral indicators & pos/neg examples | Expand from 3 soft skills to full transversal ESCO graph |
| **Contextual Retrieval** | Contextual Chunking + **BGE-M3** / **E5** / **JobBERT** | Structural `[SEZIONE: ... | CONTESTO: ...]` headers (100% span integrity) + **SBERT-IT**, **BGE-M3**, **Apple MLX E5**, and verified **Hard-Negative v2 Bi-Encoder** | LoRA (`r=8`) on `BAAI/bge-m3` with `GatedAttentionPooling` + **MarginMSE** distillation from `BGE-Reranker-v2-m3` |
| **Gated Ensemble & MIL** | Learned Mixture-of-Experts fusion & **Gated Attention MIL** | `PerSkillGatedFusion` (section-aware score stacking) + **`tri_it_mlx_multi` GatedAttentionMIL** (PR-AUC `0.9339`) | Feed `finetuned_v2_hardneg` + `BGE-Reranker-v2-m3` logits into `PerSkillGatedFusion` |
| **Zero-Shot NLI** | **mDeBERTa-v3-XNLI** Premise→Hypothesis | Implemented & benchmarked honestly (negative result at raw `0.5` under 95% imbalance) | Stage-2 calibrated NLI on RRF top-20 shortlist only |
| **Local LLM QA & Caching** | Quantized open instruct LLMs + JobResQA G-Eval (arXiv:2601.23183) | **`Qwen3.5-4B-MLX-4bit`** (Apple M1 8 GB) / **`Qwen/Qwen3.5-4B`** (CUDA) + persistent NPZ/SQLite zero-repeat-inference caches (`66 ms` repeat hit) | Frontier API G-Eval judge on all 136 held-out test QA pairs for direct parity with arXiv:2601.23183 |
| **Human Gold Governance** | Multi-annotator consensus + adjudication queue | 3-persona blind panel (`Fleiss' κ = 0.9079`) + `human_priority_review_queue.csv` (61 items) + Annotation Studio | Psychologist adjudication of the 61 disagreements + sample check into `human_gold_annotations.csv` |

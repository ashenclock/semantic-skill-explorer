# State-of-the-Art (SOTA) Architectural Comparison — Italian HR NLP

This document positions **Semantic Skill Explorer** honestly against current academic and industrial State-of-the-Art (SOTA) in HR skill extraction, implicit behavioral evidence detection, semantic IR, and résumé QA.

---

## 1. Architectural Landscape Comparison

| Dimension | Literature / Industry SOTA (2025–2026) | Semantic Skill Explorer (This Platform) | Gaps & Next Research Upgrades (RTX 4060 / Full Gold) |
|---|---|---|---|
| **Taxonomy Grounding** | **ESCO v1.2** multilingual interlingua (13,000+ skills) + SkillSpan span guidelines | Official EU **ESCO v1.2.0 Italian** URIs verified live (`dirigere gli altri`, `lavorare in gruppo`, `risolvere problemi`) + researcher-editable psychological definitions, behavioral indicators & pos/neg examples | Easily extensible from 3 core soft skills to full transversal ESCO graph via `data/taxonomy.py` live sync |
| **Zero-Shot Semantic Retrieval** | **BGE-M3** (dense + lexical sparse + multi-vector), **Multilingual-E5-Large**, **JobBERT-v2 / JobBERT-v3** (domain-adapted on millions of job postings) | Interchangeable zero-shot bi-encoders: Italian BERT XXL (`nickprock/sentence-bert-base-italian-xxl-uncased`), Multilingual MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`), and native **Apple MLX** (`mlx-community/multilingual-e5-small-mlx`) | Ready to plug in `BAAI/bge-m3` / `mlx-community/bge-m3-mlx-4bit` or `TechWolf/JobBERT-v2` via single YAML line on RTX 4060 8 GB (`bf16`) |
| **Zero-Shot NLI Classification** | **DeBERTa-v3 / mDeBERTa-v3-XNLI** framing skill detection as Premise→Hypothesis entailment | Implemented in `models/zero_shot_nli.py` (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) with optional BM25/dense top-N pre-filtering | Zero lexical silver-label circularity; directly evaluates implicit behavioral phrasing without labeled training data |
| **Lexical & Learned Sparse** | **BM25 / BM25F** (tuned $k_1, b$, field weights) & **SPLADE** (differentiable MLM sparse expansion) | Tunable **BM25 / BM25F** (`k1`, `b` + section field weights tuned strictly on `dev_cv`) + Hybrid **RRF** fusion | **SPLADE** Italian/multilingual sparse encoder is a strong future E2E sparse training extension on RTX 4060 |
| **Two-Stage Reranking & Late Interaction** | **Cross-Encoder Reranking** (`bge-reranker-v2-m3`, `mmarco-mMiniLMv2`) and **ColBERTv2** late interaction | Two-stage **Hybrid RRF + Cross-Encoder Reranking** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) | `BAAI/bge-reranker-v2-m3` drop-in ready on RTX 4060 8 GB; ColBERTv2 justified once corpus scales beyond 105 CVs |
| **Supervised Adaptation & E2E Pooling** | Contrastive fine-tuning with hard-negative mining (e.g., MultipleNegativesRankingLoss with verified negatives), LoRA/PEFT, **Gated Attention MIL** (Ilse et al., ICML 2018) | Verified-pair contrastive bi-encoder (`models/contrastive.py`, explicitly preventing false in-batch negatives) + **Gated Attention Pooling** & **E2E Résumé MIL** (`models/gated_attention.py`) | On 80 dev CVs, full end-to-end fine-tuning risks overfitting: freeze lower layers / LoRA + 5-seed RTX 4060 training on **human gold** labels is the scientifically sound path |
| **Score Calibration & Decision Theory** | Out-of-fold **Platt / Temperature Scaling**, threshold-free **PR-AUC**, ECE, Brier, recall-oriented operating points | `evaluation/calibration.py`: per-skill OOF **Platt / Isotonic**, **PR-AUC**, **Brier**, **ECE**, and 3 operating points (`F1`, `F2` human-review, `F0.5` high-precision) | Prevents optimistic bias while aligning thresholds to non-diagnostic human-in-the-loop review costs |
| **Résumé QA & Evaluation** | **JobResQA** (Avature & UPC, arXiv:2601.23183): multilingual MRC + **G-Eval** 9-step LLM-as-a-Judge; open LLMs degrade markedly on Italian vs English | Authentic Avature `EVALUATION_STEPS` + 4-band Rubric (`evaluation/geval.py`), comparing `full_context` vs `bm25_rag` vs `dense_rag` vs `hybrid_rag` with strict anti-leakage guard (`QALeakageError`) | Plug in `LLM_API_KEY` (or local MLX Qwen2.5/Llama-3.1) for live G-Eval scores comparable directly to Table results in arXiv:2601.23183 |

---

## 2. Can We Do Zero-Shot? (Scientific Summary)

**Yes — at three complementary levels, all supported by this repository:**

1. **Zero-Shot Bi-Encoder Retrieval (Fast, Scalable):** Embeds ESCO definitions / behavioral indicators and résumé passages independently (`italian_biencoder`, `multilingual_biencoder`, `mlx_embedding`), ranking by cosine similarity. Ideal for first-stage recall and 2D/3D Semantic Space exploration.
2. **Zero-Shot NLI Entailment (`models/zero_shot_nli.py`):** Evaluates full cross-attention between each passage (*premise*) and an Italian behavioral hypothesis (*"Questo passaggio del curriculum contiene evidenza comportamentale della competenza: ..."*) via `mDeBERTa-v3-base-mnli-xnli`. Captures **implicit behavioral phrasing** without needing labeled training data and without inheriting `silver_weak` lexical bias. Best deployed as **Stage 2** after high-recall Hybrid RRF pre-filtering.
3. **Zero-Shot Grounded LLM QA (`models/qa.py`):** Uses Avature's official Italian/multilingual prompt format (`## Short Answer` / `## Explanation`) grounded in retrieved résumé passages, never exposing reference answers to the retrieval index.

# Research Methodology — Semantic Skill Explorer

> **Non-Diagnostic & Ethical Research Disclaimer**  
> This platform identifies **textual evidence** (including implicit behavioral expressions) of occupational/psychological skill indicators in Italian résumés. It **does not measure actual psychological competence**, personality traits, or job suitability, and **must not be used to make automated hiring or rejection decisions** (consistent with EU AI Act high-risk employment system safeguards and organizational psychology standards).

---

## 1. Research Framing & Task Taxonomy

We formulate Italian HR skill analysis as three distinct, complementary NLP tasks grounded in the Italian split of **JobResQA** (`Avature/jobresqa-benchmark`, arXiv:2601.23183) and the **European Skills, Competences, Qualifications and Occupations (ESCO v1.2.0)** Italian taxonomy:

### Task A — Behavioral Skill Evidence Classification
- **Input:** A segmented Italian résumé passage $p$ and an ESCO-grounded behavioral skill definition $s$ (`leadership`, `teamwork`, `problem_solving`).
- **Output:** Binary evidence presence $\hat{y} \in \{0, 1\}$ and calibrated evidence score $f(p, s) \in \mathbb{R}$, explicitly tracking **explicit** vs. **implicit** evidence expressions.
- **Core Scientific Distinction:** Explicit evidence mentions the construct label or direct synonym (e.g., *"ottime doti di leadership"*, *"problem solving"*); **implicit evidence** describes observable workplace behavior without naming the construct (e.g., *"ho coordinato un gruppo di 6 analisti ridefinendo le priorità operative durante un picco di incidenti"*).

### Task B — Semantic Evidence Retrieval
- **Input:** A natural-language Italian HR query or ESCO/psychological skill definition $q$, and the corpus of segmented résumé passages $\mathcal{P}$.
- **Output:** Ranked passage list ordered by lexical, dense, or hybrid relevance, evaluated via **Precision@k**, **Recall@k**, **MRR**, and graded **nDCG@k** ($k \in \{1, 3, 5, 10\}$).

### Task C — Résumé-Based Question Answering (JobResQA Italian)
- **Input:** An Italian JobResQA `(resume, jd, question)` triplet (`Basic`, `Intermediate`, or `Complex` reasoning).
- **Output:** Structured `## Short Answer` and `## Explanation` grounded strictly in the candidate's résumé and job description.
- **Anti-Leakage Rule:** Reference `short_answer`, `explanation`, and `notes` are **strictly excluded** from all retrieval indices and test prompts.
- **Evaluated Retrieval Regimes:** `full_context` vs. `bm25_rag` vs. `dense_rag` vs. `hybrid_rag`, with the official Avature **G-Eval** 9-step / 4-band rubric (`0–2`, `3–6`, `7–9`, `10`) implemented as an optional LLM-as-a-judge pipeline alongside transparent offline token-F1/citation overlap diagnostics.

---

## 2. Separation Between University Track & Research Track

To maintain academic clarity and fair benchmarking, models are partitioned into two explicit tracks via `models/registry.py`:

| Track | Models | Purpose |
|---|---|---|
| **University Experiment Track** | (1) Exact Keyword Matching, (2) TF-IDF + Cosine Similarity, (3) Word2Vec CBOW, (4) Word2Vec Skip-gram | Reproducible classical NLP baseline for undergraduate/graduate coursework (`notebooks/01_university_experiment_tfidf_word2vec.ipynb`). Word2Vec explicitly reports corpus provenance and warns against treating 105-résumé models as robust Italian embeddings unless pretrained Italian vectors or an external Italian corpus are supplied. |
| **Research Extension Track** | (5) BM25, (6) Pretrained Italian Bi-Encoder (`nickprock/sentence-bert-base-italian-xxl-uncased`), (7) Multilingual Bi-Encoder (`paraphrase-multilingual-MiniLM-L12-v2`), (8) Contrastive Fine-Tuned Italian Bi-Encoder, (9) Hybrid Lexical+Dense RRF, (10) Cross-Encoder Reranking (`mmarco-mMiniLMv2-L12-H384-v1`), (11) Apple Silicon MLX Embedding Backend & Grounded/LLM QA | Modern neural IR, cross-platform hardware acceleration (Apple Silicon MLX/MPS + NVIDIA RTX 4060 CUDA), supervised contrastive adaptation on verified pairs, and RAG-based QA. |

---

## 3. Zero-Leakage Partitioning & Evaluation Protocol

1. **Bipartite Connected-Component Grouping (`resume_id <-> jd_id`):**
   - Inspection of `jobresqa.it.tsv` (581 QA rows) revealed **105 unique résumés** linked to **101 unique `jd_id`s**, forming **101 connected components** (4 JDs are each paired with 2 résumés; 97 JDs have 1 résumé).
   - Splitting solely on `resume_id` would risk leaking a shared Job Description between development and test sets. We therefore group by connected component (`group_id`) before partitioning.
2. **Held-Out Test Isolation:**
   - Exactly **25 distinct résumés** (preserving whole connected components) are locked as an independent final test set.
   - The remaining **80 distinct résumés** form the development set, partitioned with 5-fold `StratifiedGroupKFold`.
   - Classification thresholds, hyperparameters, and early-stopping checkpoints are selected **strictly on development folds** — never on the held-out test set.
3. **Statistical Uncertainty:**
   - All primary metrics report **grouped bootstrap 95% confidence intervals** resampled by `resume_id` (1,000 resamples by default) to respect within-résumé passage correlation.
4. **Label Provenance Hygiene (`human_gold` vs. `silver_weak`):**
   - JobResQA provides QA references, **not** behavioral skill labels or passage-level ESCO annotations.
   - Any heuristic/rule-derived annotations used for pipeline bootstrapping or smoke benchmarking are explicitly stored in `data/annotations/silver_labels.csv` with `label_source="silver_weak"` and are strictly separated from `data/annotations/human_gold_annotations.csv` (`label_source="human_gold"`).
   - Contrastive fine-tuning (`models/contrastive.py`) trains exclusively on **explicitly verified positive (`label=1`) and explicitly verified negative (`label=0`) pairs**, avoiding naive in-batch random negatives that risk penalizing true unlabeled skill evidence.

---

## 4. Controlled Single-Factor Ablation Design

Every ablation in `evaluation/ablations.py` holds partitions, preprocessing, and evaluation metrics constant while varying a **single** experimental component:

1. Exact Keyword vs. TF-IDF (`labels_synonyms` query representation)
2. ESCO Taxonomy Labels vs. Labels + Expanded Synonyms
3. Labels + Synonyms vs. Full Behavioral Indicators + Psychological Definition
4. Word2Vec CBOW vs. Word2Vec Skip-gram (identical hyperparameters & corpus)
5. Pretrained Italian Bi-Encoder vs. Contrastively Fine-Tuned Bi-Encoder
6. BM25 vs. Dense Bi-Encoder Retrieval
7. Dense Retrieval vs. Hybrid RRF Retrieval
8. Hybrid RRF without Reranking vs. Hybrid RRF + Cross-Encoder Reranking

---

## 5. Dual-Platform Reproducibility (Apple Silicon MLX/MPS & NVIDIA RTX 4060 CUDA)

The repository is structured so experiments can be developed and validated locally on Apple Silicon (macOS M1/M2/M3 with **MLX** and **PyTorch MPS**) and scaled on an **NVIDIA GeForce RTX 4060 (8 GB VRAM, CUDA)** without code changes:

- `configs/apple_mlx.yaml`: conservative batch size (`4`), `max_seq_length=192`, MLX embedding acceleration + PyTorch MPS/CPU fallback.
- `configs/rtx4060_8gb.yaml`: `bf16` mixed precision (Ada Lovelace native, auto-fallback to `fp16`), `batch_size=16`, `gradient_accumulation_steps=2`, `gradient_checkpointing=True`, `max_seq_length=256`, 5 predefined seeds (`[42, 101, 202, 303, 404]`), and peak CUDA VRAM telemetry via `torch.cuda.max_memory_allocated()`.

# Dataset & Annotation Documentation — Italian JobResQA + ESCO v1.2

## 1. Source Dataset (`jobresqa.it.tsv`)

- **Benchmark:** JobResQA (Avature & Universitat Politècnica de Catalunya, [arXiv:2601.23183](https://arxiv.org/abs/2601.23183))
- **Repository:** [Avature/jobresqa-benchmark](https://github.com/Avature/jobresqa-benchmark)
- **Subset used exclusively:** Italian (`data/jobresqa.it.tsv`)

### Validated Schema (11 columns, 581 rows)

| Column | Type | Validated Range / Notes |
|---|---|---|
| `example_id` | `str` | 581 unique QA instance IDs (`it-...`) |
| `resume_id` | `str` | 105 unique résumés |
| `resume` | `str` | De-identified Italian résumé text (2,220 structural placeholders across 42 types: `[CITTÀ]` 465, `[AZIENDA]` 397, `[STATO]` 357, `[SCUOLA]` 199, `[PAESE]` 170, `[NOME]` 155, etc.) |
| `jd_id` | `str` | 101 unique job description IDs |
| `jd` | `str` | Italian job description text |
| `question` | `str` | HR reading-comprehension question in Italian |
| `short_answer` | `str` | Reference concise answer *(excluded from retrieval indices during Task C evaluation)* |
| `explanation` | `str` | Reference grounded justification *(excluded from retrieval indices during Task C evaluation)* |
| `notes` | `str` | Auxiliary notes (non-empty in 531/581 rows) |
| `complexity_level` | `enum` | `Basic`: 154, `Intermediate`: 213, `Complex`: 214 |
| `language` | `str` | 100% `it` (581/581) |

### Key Structural Findings & Anomalies Found During Validation

1. **Résumé Deduplication:** 581 QA rows collapse cleanly to **105 unique `resume_id`s** and **105 unique SHA-256 text hashes** (0 cross-ID résumé duplicates; 3–8 QA questions per résumé, mean `5.53`, median `6.0`; mean length `4,094.99` chars / `523.65` words).
2. **JD ID vs. Text Hash Anomaly:** `101` unique `jd_id`s map to **`103` unique JD SHA-256 hashes** because `jd_id` `"14301"` and `"9073"` each have 2 minor textual variants across rows.
3. **Shared Job Descriptions (Leakage Vector):** `4` `jd_id`s are paired with 2 résumés each:
   - `243376` → `["01283", "01346"]` (`grp_015`)
   - `65176` → `["01291", "01362"]` (`grp_022`)
   - `33914` → `["01336", "01373"]` (`grp_060`)
   - `4176` → `["01354", "01378"]` (`grp_076`)
   Grouping by connected components yields **101 disjoint groups**, eliminating both résumé and JD leakage simultaneously.

---

## 2. Italian Preprocessing & Passage Segmentation

All 105 résumés are segmented via `data/preprocessing.py` into **3,342 section-aware passages** (mean `31.83` passages/résumé, median `30.0`, mean `15.83` words, max `120` words), with **100% exact character-offset integrity** (`resume_text[char_start:char_end] == passage.text`):

| Section | Passages | Section | Passages |
|---|---:|---|---:|
| `ESPERIENZA` | 1,575 | `LINGUE` | 94 |
| `COMPETENZE` | 384 | `REFERENZE` | 93 |
| `ISTRUZIONE` | 269 | `INTERESSI` | 93 |
| `GENERALE` | 251 | `VOLONTARIATO` | 86 |
| `PROGETTI` | 129 | `RICONOSCIMENTI` | 84 |
| `CERTIFICAZIONI` | 120 | `CONTATTI` | 45 |
| `SINTESI` | 99 | `PUBBLICAZIONI` / `AFFILIAZIONI` | 20 |

---

## 3. Zero-Leakage Splits (`data/processed/splits.json`, `seed=42`)

| Partition | Résumés | Connected Groups | Unique JDs | Passages |
|---|---:|---:|---:|---:|
| **Development (`dev_cv`, 5 folds × 16 résumés)** | **80** | 78 | 78 | 2,640 |
| **Held-Out Test (`test_heldout`)** | **25** | 23 | 23 | 702 |
| **All 7 Overlap Checks** | `0` | `0` | `0` | `0` |

---

## 4. ESCO v1.2 Italian Taxonomy (`configs/esco_taxonomy_it.json`)

Verified live against the European Commission ESCO REST API (`v1.2.0`, `language=it`):

| Skill ID | ESCO URI | Preferred Label (IT / EN) | Psychological Construct |
|---|---|---|---|
| `leadership` | `http://data.europa.eu/esco/skill/75d8e5d9-bef3-418b-9011-01bff9f27207` | `dirigere gli altri` / `lead others` | Transformational & Operational Team Leadership |
| `teamwork` | `http://data.europa.eu/esco/skill/60c78287-22eb-4103-9c8c-28deaa460da0` | `lavorare in gruppo` / `work in teams` | Collaborative Interdependence & Cross-Functional Teamwork |
| `problem_solving` | `http://data.europa.eu/esco/skill/adc6dc11-3376-467b-96c5-9b0a21edc869` | `risolvere problemi` / `solve problems` | Analytical & Adaptive Workplace Problem Solving |

Researchers can edit, enrich, and mark definitions as `validated_by_researcher=True` directly inside **Annotation Studio**.

---

## 5. Human Gold vs. Silver Label Governance

> **Critical Rule:** JobResQA does **not** ship with behavioral skill annotations or passage-level ESCO relevance labels.

- **Human Gold Labels (`data/annotations/human_gold_annotations.csv`):** Initialized empty (header-only). Populated exclusively by human experts through **Annotation Studio** or CSV import (`label_source="human_gold"`).
- **Exportable Templates:**
  - `data/annotations/human_annotation_template.csv` (180 stratified substantive passages × 3 skills)
  - `data/annotations/human_annotation_template_dev.csv` (dev split)
  - `data/annotations/human_annotation_template_test.csv` (held-out test split, kept separate for blind evaluation)
- **Silver Weak Labels (`data/annotations/silver_labels.csv`):** Strictly tagged `label_source="silver_weak"` for transparent pipeline bootstrapping and ablations while human annotation is in progress:
  - `leadership`: 194 positive (`96` explicit / `98` implicit), 3,148 negative
  - `teamwork`: 110 positive (`10` explicit / `100` implicit), 3,232 negative
  - `problem_solving`: 122 positive (`44` explicit / `78` implicit), 3,220 negative
- **Inter-Rater Agreement:** `data/annotations.py` and **Annotation Studio** compute **Cohen's $\kappa$**, **Fleiss' $\kappa$**, **Krippendorff's $\alpha$ (nominal & ordinal)**, and raw percent agreement across independent annotator IDs.

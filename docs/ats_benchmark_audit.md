# External ATS Capability & API Benchmark Audit

**Verification Date:** 2026-12-23  
**Policy:** Every capability claim below was verified directly against official public documentation before implementing adapters. No Workday proprietary functionality is claimed or replicated. Live integration tests (when credentials are provided via environment variables) strictly use **synthetic Italian CVs only** (`ats/base.py`).

---

## Capability Matrix (Verified Against Official Documentation)

| ATS Platform | Official Docs Verified | Public REST API Available | Résumé Storage via API | Lexical Candidate Search via API | Genuine Semantic Passage Matching via API | Same-Task Benchmark Supported | Implementation Status |
|---|---|---|---|---|---|---|---|
| **Harly** (`harly.dev` / `Vytral/harly`) | [docs.harly.dev/developers/api-reference](https://docs.harly.dev/developers/api-reference) & [ai-features](https://docs.harly.dev/product/ai-features) | **Yes** (REST API v1, scoped keys `harly_sk_*`) | **Yes** (`/api/v1/candidates`, `/api/v1/candidates/{id}/files`, local/S3 storage) | **Yes** (cursor-paginated candidate listing & filtering) | **No** *(AI features are BYOK advisory dashboard scoring via OpenAI/Anthropic/Gemini/OpenRouter, not a reproducible passage-level embedding/semantic retrieval REST endpoint)* | **No** *(marked unsupported for same-task passage semantic benchmark)* | Adapter + mocked contract tests implemented (`ats/harly.py`) |
| **Frappe HR** (`frappe/hrms`) | [docs.frappe.io/hr](https://docs.frappe.io/hr) | **Yes** (Frappe Resource REST API, `Authorization: token key:secret`) | **Yes** (`POST /api/resource/Job Applicant` + `POST /api/method/upload_file`) | **Yes** (`GET /api/resource/Job Applicant?filters=...` SQL `like` / structured filters) | **No** *(native Frappe HR provides structured/keyword filters; semantic matching requires external vector pipelines or third-party custom apps)* | **No** *(marked unsupported for same-task passage semantic benchmark)* | Adapter + mocked contract tests implemented (`ats/frappe_hr.py`) |
| **Zoho Recruit** | [zoho.com/recruit/developer-guide/api](https://www.zoho.com/recruit/developer-guide/api/) | **Yes** (REST API v2, OAuth `Zoho-oauthtoken`) | **Yes** (`POST /recruit/v2/Candidates` + Attachments API) | **Yes** (`GET /recruit/v2/Candidates/search` using `criteria`, `word`, `email`, `phone`) | **No** *(Zoho Recruit's UI offers AI candidate recommendations/semantic search, but the public v2 REST search endpoint exposes structured `criteria`/`word` lookup rather than reproducible passage-level semantic evidence retrieval)* | **No** *(marked unsupported for same-task passage semantic benchmark)* | Adapter + mocked contract tests implemented (`ats/zoho_recruit.py`) |
| **OpenCATS** | [opencats-documentation.readthedocs.io](https://opencats-documentation.readthedocs.io/) | **No** *(legacy PHP/MySQL architecture without a standardized, documented modern REST API out of the box)* | **No** (no standard public REST contract) | **No** (no standard public REST contract) | **No** | **No** (`unsupported`) | Explicit unsupported adapter + contract test (`ats/opencats.py`) |

---

## Key Scientific Takeaway

Separating **API availability**, **résumé storage**, **lexical search**, and **genuine semantic matching** reveals an important empirical finding for HR NLP research:

1. Modern open-source and SaaS ATS platforms (**Harly**, **Frappe HR**, **Zoho Recruit**) expose solid CRUD and structured/lexical search REST APIs for candidate records and résumé attachments.
2. However, **none of the four audited ATS platforms exposes a reproducible, passage-level semantic skill evidence retrieval endpoint** comparable to Task A/Task B in Semantic Skill Explorer. Where AI matching exists (Harly BYOK advisory scoring, Zoho Recruit UI AI recommendations), it operates as an opaque job-level UI feature rather than an auditable, evidence-grounded passage retriever.
3. Consequently, **no fabricated ATS F1/nDCG scores** are reported. Instead, `scripts/run_ats_audit.py` and `tests/test_ats_contracts.py` strictly separate:
   - **`mocked_contract`**: Automated offline verification of request headers, endpoints, synthetic CV payload schemas, and error handling via `httpx.MockTransport`.
   - **`live_api`**: Optional live connectivity & synthetic CV smoke checks executed **only** when environment credentials (`HARLY_*`, `FRAPPE_HR_*`, `ZOHO_RECRUIT_*`) are explicitly provided.
   - **`unsupported`**: Transparent reporting when an ATS lacks the required API capability.

---

## Lexical-ATS Filter Gap Analysis (Proxy — NOT a Live Third-Party API Call)

To quantify *how much* keyword-only ATS search misses on realistic Italian behavioral evidence without fabricating live vendor API scores, `scripts/run_ats_lexical_gap_analysis.py` (`execution_mode="lexical_ats_semantics_proxy"`) evaluates canonical and expanded boolean keyword filters locally against the **25 held-out CVs** from the blind 3-agent semantic panel consensus (`llm_panel_consensus_v1`, Fleiss' $\kappa = 0.9079$, **65** true `(candidate, skill)` pairs, **200/251 = 79.7%** implicit passages):

| Filter / Pipeline | Mode | Candidate Recall | Candidates Missed (of 65) | Candidate Miss Rate | Passage Recall | Implicit Passage Recall |
|---|---|---:|---:|---:|---:|---:|
| **`ats_sql_like_canonical`** *(Frappe `like` / Zoho `word` proxy)* | `lexical_ats_semantics_proxy` | `0.3385` | `43 / 65` | **`66.2%`** *(teamwork: `90.0%`)* | `0.1195` | **`0.0050`** |
| **`ats_boolean_expanded`** *(Boolean OR, 110 ESCO synonyms/cues)* | `lexical_ats_semantics_proxy` | `0.5385` | `30 / 65` | **`46.2%`** | `0.1992` | **`0.0800`** |
| **`tri_backbone_gated_mil`** *(Semantic Skill Explorer, résumé-level)* | Real Executed (Blind Panel) | **`0.8154`** | `12 / 65` *(`53/65` found)* | **`18.5%`** *(PR-AUC `0.9339`)* | — | — |
| **`best_small_sota`** *(110M, `max_p cos >= 0.600` tuned on dev fold 1, zero leakage)* | Real Executed (Blind Panel) | **`0.8462`** | **`10 / 65`** *(`55/65` found; `4/10` FP, Prec `0.932`, F1 `0.887`)* | **`15.4%`** *(Mean PR-AUC `0.9822`; lead `22/22`, team `17/20`, ps `16/23`)* | — | **`0.630–0.645`** *(passage F2 cal.)* |

> **Important disclaimer:** This proxy measures **only** the gap between keyword/SQL-LIKE/Boolean ATS search semantics and dense/MIL semantic retrieval. It does **not** claim to benchmark proprietary UI-only AI ranking features (Workday, Harly BYOK dashboard scoring, or Zoho Recruit UI AI).

---

## Real Open-Source ATS & AI-ATS Benchmark on Google Colab T4 (Zero Local Hosting)

To compare directly against real open-source ATS code and DIY LLM screeners without hosting anything locally on Apple M1, `scripts/colab_opensource_ats_benchmark.py` (`sse-ats` + `sse-jobbert`, `0.06` CCU total, `errors = {}`) cloned `srbhr/Resume-Matcher` v1.4 and benchmarked 5 systems on the exact **25 held-out Italian CVs** (`65` true `(CV, skill)` pairs, `10` negatives; all thresholds tuned strictly on dev fold 1):

| System / Model | Mode | Found (of 65) | Missed (of 65) | Miss Rate | FP (of 10) | Mean PR-AUC (CV) | Latency / CV |
|---|---|---:|---:|---:|---:|---:|---:|
| **`srbhr/Resume-Matcher` v1.4** (`text_match.py`, canonical) | Real Executed (Colab T4) | `22 / 65` | `43 / 65` | **`66.2%`** | `0 / 10` | `0.9051` | `5.0 ms` |
| **`srbhr/Resume-Matcher` v1.4** (`text_match.py`, 110 ESCO syn.) | Real Executed (Colab T4) | `35 / 65` | `30 / 65` | **`46.2%`** | `0 / 10` | `0.9323` | `45.4 ms` |
| **`TechWolf/JobBERT-v3`** (278M, plain-string fallback) | Real Executed (Colab T4) | `57 / 65` | `8 / 65` | `12.3%` | **`7 / 10`** | `0.9383` | `90.2 ms` |
| **`Qwen/Qwen3-Embedding-0.6B`** (596M, max-passage) | Real Executed (Colab T4) | `54 / 65` | `11 / 65` | `16.9%` | `5 / 10` | `0.9518` | `173.6 ms` |
| **AI-ATS LLM `Qwen/Qwen2.5-3B-Instruct`** (fp16 JSON `[0..100]`) | Real Executed (Colab T4) | `62 / 65` | `3 / 65` | `4.6%` | **`8 / 10`** | `0.9524` | `2,534.8 ms` |
| **`best_small_sota` 110M** *(F2 cal. `p >= 0.25`)* | Real Executed (Cache) | `54 / 65` | `11 / 65` | `16.9%` | `5 / 10` | **`0.9822`** | cache |
| **`best_small_sota` 110M** *(dev thr `cos >= 0.5996`)* | Real Executed (Cache) | **`55 / 65`** | **`10 / 65`** | **`15.4%`** | **`4 / 10`** | **`0.9822`** | cache |

- **Italian parser diagnostic (`srbhr/Resume-Matcher:apps/backend/app/services/ats.py`):** On the 25 Italian CVs, English-only section regexes detected **`0/25` summary**, **`0/25` experience**, **`0/25` education**, and **`1/25` skills**; **`17/25` CVs** contained Italian month names missed by the English date regex (only `2/25` matched English months).
- **Artifacts:** `results/experiments/opensource_ats_colab_benchmark.{json,csv}`, `results/experiments/ats_lexical_gap_analysis.json`, and 300-DPI chart `results/figures/ats_candidate_comparison.png`.

---

## Commercial AI-Enabled ATS / HR-AI APIs & How to Benchmark Them Live

To answer *"how can we test real AI-enabled ATS platforms?"*, the table below separates **opaque commercial SaaS ATS** from **dedicated HR-AI parsing/matching APIs** and **open-source self-hostable AI matchers** (all verified against official documentation as of 2026-12):

| Platform / API | Type | AI Semantic Capability | Public Sandbox / Free Trial | How to Test Reproducibly (Synthetic CVs Only) |
|---|---|---|---|---|
| **Affinda** (`affinda/resume-parser`) | HR-AI Parsing & Matching API | Resume parsing + semantic skill normalization + match scoring | **Yes** — Web sandbox (no signup), 14-day hosted API trial, **self-hosted Docker trial license** | Upload synthetic Italian CVs (`ats/base.py`) to the hosted trial or Docker container; compare normalized skill output vs our ESCO v1.2.0 ground truth |
| **Eden AI** (`edenai.co`) | Unified HR-AI API Aggregator | Multi-engine resume parser & semantic embeddings under 1 REST key | **Yes** — Free developer sandbox credits | Compare multiple parser backends side by side with the same synthetic Italian CVs |
| **OpenResume** (`xitanggg/open-resume`) | Open-source Parser & ATS Check | Client-side PDF formatting & keyword extraction test | **Free & Open-Source** (runs locally/in browser) | Check ATS text extraction quality on synthetic Italian PDFs |
| **Textkernel / Sovren** | Enterprise HR-AI Search & Match | Multilingual parsing (29+ languages) + semantic matching engine | **Demo/Trial via sales** (no instant self-serve API key) | Request a PoC sandbox key, then run synthetic CVs against Italian JDs (`job_description`) |
| **TechWolf Skill Engine** | Enterprise Skill Intelligence | Ontology-backed skill inference across HR systems | **PoC via sales** (closed SaaS) | **Open-weight proxy already benchmarked head-to-head!** We evaluate `TechWolf/JobBERT-v3` and `TechWolf/ConTeXT-Skill-Extraction-base` directly on Colab T4 against our exact 25 held-out Italian CVs |
| **Lightcast Open Skills** | Skill Taxonomy API | Standardized skill dictionary & normalization | Developer account / licensing tiers | Map extracted Italian skills to Lightcast IDs alongside EU ESCO v1.2.0 URIs |
| **Greenhouse / Lever / Ashby / Manatal** | Commercial ATS SaaS | Mostly job-level UI AI / partner marketplace; clean REST CRUD + webhooks | Trial/partner sandbox required | Standard integration pattern: **Webhook (`New Application`) → Download PDF → External AI Scorer (Semantic Skill Explorer) → Scorecard API write-back** |
| **Harly BYOK / Zoho Recruit** | Open-source BYOK / SaaS ATS | Advisory LLM dashboard scoring (Harly) / UI AI recommendations (Zoho) | Harly self-host / Zoho trial (`HARLY_*`, `ZOHO_RECRUIT_*`) | Use our existing adapters (`ats/harly.py`, `ats/zoho_recruit.py`) with synthetic CVs; UI-only AI scores cannot be audited at passage level via REST |
| **`srbhr/Resume-Matcher`** | Open-source AI Matcher | Self-hosted resume-to-JD semantic scoring (embeddings / local LLM) | **Free & Open-Source** (MIT/Apache, self-host locally/Docker) | Run locally against synthetic Italian CV + JD pairs (job-level comparison, complementary to our passage-level task) |
| **`VeriWorkly/ats-engine`** | Open-source ATS Simulator | Deterministic ATS rubric CLI + live job board connector (Greenhouse/Lever/Ashby) | **Free & Open-Source** | Test synthetic CVs for formatting/keyword ATS pass-rate diagnostics |

### Why Open-Weight HR-NLP SOTA Benchmarking Is More Rigorous Than SaaS UI Spot-Checks

1. **Passage-level evidence vs black-box job score:** Commercial SaaS ATS UIs output an opaque candidate↔job percentage without exposing calibrated passage-level behavioral evidence or letting us separate `explicit` vs `implicit` skill cues (`79.7%` of our blind panel positives are implicit!).
2. **Reproducibility & zero PII leakage:** By benchmarking open-weight HR-domain SOTA models (**TechWolf `JobBERT-v3`**, **`ConTeXT-Skill-Extraction-base`**) and multilingual MTEB SOTA models (**`Qwen3-Embedding-0.6B`**, **`DeepMount00/Ita-Search`**, **`intfloat/multilingual-e5-large-instruct`**, **`Snowflake/snowflake-arctic-embed-l-v2.0`**, **`BAAI/bge-m3`**) on the exact same 25 held-out Italian CVs, every metric carries **1,000-resample grouped bootstrap 95% CIs** and zero vendor lock-in.
3. **Never fabricate live API scores:** Any commercial trial test (Affinda, Textkernel, Harly, Frappe HR, Zoho Recruit) must be executed with **explicit credentials via `.env`** and **synthetic CVs only** (`pytest -m live_api`).

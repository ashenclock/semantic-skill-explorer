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
| **`finetuned_v2_hardneg`** *(Semantic Skill Explorer, passage-level)* | Real Executed (Blind Panel) | — | — | — | — | **`0.6450`** *(F2 cal.; Macro-F1 `0.8220`, PR-AUC `0.7412`)* |

> **Important disclaimer:** This proxy measures **only** the gap between keyword/SQL-LIKE/Boolean ATS search semantics and dense/MIL semantic retrieval. It does **not** claim to benchmark proprietary UI-only AI ranking features (Workday, Harly BYOK dashboard scoring, or Zoho Recruit UI AI).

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

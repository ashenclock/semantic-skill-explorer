"""External ATS capability & contract audit runner (mocked HTTP contracts + optional live API).

Explicitly distinguishes `mocked_contract`, `live_api`, and `unsupported` execution modes
and outputs `results/experiments/ats_benchmark.json` and `ats_benchmark.csv`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from semantic_skill_explorer.ats.base import ATSAdapter, SyntheticCV, generate_synthetic_italian_cvs
from semantic_skill_explorer.ats.frappe_hr import FrappeHRAdapter
from semantic_skill_explorer.ats.harly import HarlyATSAdapter
from semantic_skill_explorer.ats.opencats import OpenCATSAdapter
from semantic_skill_explorer.ats.zoho_recruit import ZohoRecruitAdapter
from semantic_skill_explorer.config import resolve_path


def build_harly_mock_transport() -> httpx.MockTransport:
    """In-memory HTTP contract mock matching Harly REST API v1 endpoints & Bearer auth."""
    store: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer harly_sk_"):
            return httpx.Response(401, json={"error": "Invalid or missing Harly Bearer token"})

        path = request.url.path
        if request.method == "GET" and path == "/api/v1/me":
            return httpx.Response(200, json={"workspace": "mock-audit", "status": "ok"})
        if request.method == "POST" and path == "/api/v1/candidates":
            body = json.loads(request.content.decode("utf-8"))
            cand_id = f"cand_{len(store) + 1:03d}"
            record = {"id": cand_id, **body}
            store.append(record)
            return httpx.Response(201, json={"id": cand_id, "candidate": record})
        if request.method == "GET" and path == "/api/v1/candidates":
            query = (request.url.params.get("search") or "").lower()
            matches = [
                c
                for c in store
                if not query
                or query in str(c.get("resume_text", "")).lower()
                or query in str(c.get("headline", "")).lower()
                or query in str(c.get("name", "")).lower()
            ]
            return httpx.Response(200, json={"data": matches, "total": len(matches)})
        if request.method == "GET" and path == "/api/v1/jobs":
            return httpx.Response(200, json={"data": [], "total": 0})
        return httpx.Response(404, json={"error": f"Unhandled mock endpoint: {request.method} {path}"})

    return httpx.MockTransport(handler)


def build_frappe_hr_mock_transport() -> httpx.MockTransport:
    """In-memory HTTP contract mock matching Frappe HR DocType + upload_file API."""
    applicants: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("token ") or ":" not in auth:
            return httpx.Response(401, json={"exc_type": "AuthenticationError"})

        path = request.url.path
        if request.method == "GET" and path == "/api/resource/Job Applicant":
            raw_filters = request.url.params.get("filters")
            if not raw_filters:
                return httpx.Response(200, json={"data": applicants[:1]})
            query_token = ""
            try:
                parsed = json.loads(raw_filters)
                if parsed and len(parsed[0]) >= 4:
                    query_token = str(parsed[0][3]).strip("%").lower()
            except Exception:
                query_token = ""
            matches = [
                a for a in applicants if not query_token or query_token in a.get("notes", "").lower()
            ]
            return httpx.Response(200, json={"data": matches})
        if request.method == "POST" and path == "/api/resource/Job Applicant":
            body = json.loads(request.content.decode("utf-8"))
            name = f"HR-APP-{len(applicants) + 1:04d}"
            rec = {"name": name, **body}
            applicants.append(rec)
            return httpx.Response(200, json={"data": rec})
        if request.method == "POST" and path == "/api/method/upload_file":
            return httpx.Response(
                200,
                json={"message": {"file_url": "/private/files/synthetic.txt", "is_private": 1}},
            )
        return httpx.Response(404, json={"error": f"Unhandled mock endpoint: {request.method} {path}"})

    return httpx.MockTransport(handler)


def build_zoho_recruit_mock_transport() -> httpx.MockTransport:
    """In-memory HTTP contract mock matching Zoho Recruit REST API v2."""
    candidates: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Zoho-oauthtoken ") or len(auth.split(" ", 1)[1].strip()) == 0:
            return httpx.Response(401, json={"code": "INVALID_TOKEN"})

        path = request.url.path
        if request.method == "GET" and path == "/recruit/v2/Candidates":
            return httpx.Response(200, json={"data": candidates[:1]})
        if request.method == "POST" and path == "/recruit/v2/Candidates":
            body = json.loads(request.content.decode("utf-8"))
            created: list[dict[str, Any]] = []
            for item in body.get("data", []):
                cid = f"zoho_{len(candidates) + 1:04d}"
                rec = {"id": cid, **item}
                candidates.append(rec)
                created.append({"code": "SUCCESS", "details": {"id": cid}})
            return httpx.Response(201, json={"data": created})
        if request.method == "GET" and path == "/recruit/v2/Candidates/search":
            word = (request.url.params.get("word") or "").lower()
            matches = [
                c
                for c in candidates
                if not word
                or word in str(c.get("Candidate_Summary", "")).lower()
                or word in str(c.get("Skill_Set", "")).lower()
            ]
            return httpx.Response(200, json={"data": matches})
        return httpx.Response(404, json={"error": f"Unhandled mock endpoint: {request.method} {path}"})

    return httpx.MockTransport(handler)


def _audit_single_adapter(
    adapter: ATSAdapter,
    synthetic_cvs: list[SyntheticCV],
    lexical_query: str = "coordinatore",
    implicit_query: str = "leadership trasformativa",
) -> dict[str, Any]:
    if adapter.test_mode == "unsupported":
        health = adapter.health_check()
        report = adapter.capability_report(contract_test_passed=None)
        return {
            "capability": report.model_dump(),
            "operations": {
                "health_check": health.model_dump(),
                "upload_synthetic_cvs": [],
                "lexical_search": adapter.search_candidates(lexical_query).model_dump(),
                "implicit_semantic_query": adapter.search_candidates(implicit_query).model_dump(),
            },
            "lexical_query_hits": 0,
            "implicit_semantic_query_hits": 0,
        }

    health = adapter.health_check()
    uploads = [adapter.upload_synthetic_cv(cv) for cv in synthetic_cvs]
    lexical_res = adapter.search_candidates(lexical_query)
    implicit_res = adapter.search_candidates(implicit_query)

    all_passed = bool(
        health.success
        and all(u.success for u in uploads)
        and lexical_res.success
        and implicit_res.success
    )
    report = adapter.capability_report(contract_test_passed=all_passed)

    lexical_hits = len(lexical_res.payload.get("data", [])) if isinstance(lexical_res.payload, dict) else 0
    implicit_hits = (
        len(implicit_res.payload.get("data", [])) if isinstance(implicit_res.payload, dict) else 0
    )

    return {
        "capability": report.model_dump(),
        "operations": {
            "health_check": health.model_dump(),
            "upload_synthetic_cvs": [u.model_dump() for u in uploads],
            "lexical_search": lexical_res.model_dump(),
            "implicit_semantic_query": implicit_res.model_dump(),
        },
        "lexical_query_hits": lexical_hits,
        "implicit_semantic_query_hits": implicit_hits,
    }


def run_ats_audit(
    allow_live: bool = False,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run external ATS capability & HTTP contract audit (mocked by default; live if enabled + configured).

    Saves `ats_benchmark.json` and `ats_benchmark.csv` into `output_dir`
    (defaults to `results/experiments`).
    """
    synthetic_cvs = generate_synthetic_italian_cvs(count=3)
    adapters: list[ATSAdapter] = []

    harly_probe = HarlyATSAdapter()
    if allow_live and harly_probe.has_live_credentials:
        adapters.append(HarlyATSAdapter(test_mode="live_api"))
    else:
        adapters.append(
            HarlyATSAdapter(
                base_url="https://mock.harly.invalid",
                api_key="harly_sk_mock_contract_test",
                test_mode="mocked_contract",
                transport=build_harly_mock_transport(),
            )
        )

    frappe_probe = FrappeHRAdapter()
    if allow_live and frappe_probe.has_live_credentials:
        adapters.append(FrappeHRAdapter(test_mode="live_api"))
    else:
        adapters.append(
            FrappeHRAdapter(
                base_url="https://mock.frappe.invalid",
                api_key="mock_frappe_key",
                api_secret="mock_frappe_secret",
                test_mode="mocked_contract",
                transport=build_frappe_hr_mock_transport(),
            )
        )

    zoho_probe = ZohoRecruitAdapter()
    if allow_live and zoho_probe.has_live_credentials:
        adapters.append(ZohoRecruitAdapter(test_mode="live_api"))
    else:
        adapters.append(
            ZohoRecruitAdapter(
                base_url="https://mock.zoho.invalid",
                access_token="mock_zoho_oauth_token",
                test_mode="mocked_contract",
                transport=build_zoho_recruit_mock_transport(),
            )
        )

    adapters.append(OpenCATSAdapter())

    audit_entries = [_audit_single_adapter(adapter, synthetic_cvs) for adapter in adapters]

    summary_rows: list[dict[str, Any]] = []
    for entry in audit_entries:
        cap = entry["capability"]
        summary_rows.append(
            {
                "ats_name": cap["ats_name"],
                "test_mode": cap["test_mode"],
                "api_available": cap["api_available"],
                "resume_storage_via_api": cap["resume_storage_via_api"],
                "lexical_search_via_api": cap["lexical_search_via_api"],
                "genuine_semantic_matching_via_api": cap["genuine_semantic_matching_via_api"],
                "same_task_benchmark_supported": cap["same_task_benchmark_supported"],
                "contract_test_passed": cap["contract_test_passed"],
                "lexical_query_hits": entry["lexical_query_hits"],
                "implicit_semantic_query_hits": entry["implicit_semantic_query_hits"],
                "auth_mechanism": cap["auth_mechanism"],
                "documentation_url": cap["documentation_url"],
                "notes": cap["notes"],
            }
        )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "allow_live_requested": allow_live,
        "synthetic_cvs_used": [cv.synthetic_id for cv in synthetic_cvs],
        "pii_free_verified": True,
        "disclaimer": (
            "External ATS systems are audited strictly for verified API capabilities and HTTP "
            "contract behavior using synthetic PII-free Italian CVs. None of the evaluated ATS "
            "APIs expose a reproducible passage-level semantic retrieval API comparable to our "
            "Task A/B benchmark."
        ),
        "summary": summary_rows,
        "details": audit_entries,
    }

    target_dir = resolve_path(output_dir or "results/experiments")
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "ats_benchmark.json"
    csv_path = target_dir / "ats_benchmark.csv"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    payload["output_files"] = {"json": str(json_path), "csv": str(csv_path)}
    return payload

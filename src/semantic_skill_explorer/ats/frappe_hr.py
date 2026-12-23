"""Frappe HR REST API contract adapter (https://docs.frappe.io/hr).

Honest capability disclosure:
Frappe HR provides standard Frappe DocType REST endpoints (`Authorization: token key:secret`)
for `Job Applicant` records and file uploads (`/api/method/upload_file`), plus SQL/filter
lexical querying. It does NOT provide a native semantic passage-level retrieval API.
"""

from __future__ import annotations

import json
import os
from time import perf_counter
from typing import Literal

import httpx

from semantic_skill_explorer.ats.base import ATSAdapter, ATSResponse, SyntheticCV
from semantic_skill_explorer.schemas import ATSCapabilityReport


class FrappeHRAdapter(ATSAdapter):
    """REST API adapter for Frappe HR (`Job Applicant` + `upload_file`)."""

    ats_name = "Frappe HR"
    documentation_url = "https://docs.frappe.io/hr"
    verified_endpoints = [
        "GET /api/resource/Job Applicant",
        "POST /api/resource/Job Applicant",
        "POST /api/method/upload_file",
    ]

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        test_mode: Literal["mocked_contract", "live_api", "unsupported"] = "mocked_contract",
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_url = (
            base_url
            if base_url is not None
            else os.getenv("FRAPPE_HR_BASE_URL", "https://frappe-hr.example.invalid")
        )
        super().__init__(
            base_url=resolved_url,
            test_mode=test_mode,
            timeout=timeout,
            transport=transport,
        )
        self.api_key = (
            api_key if api_key is not None else os.getenv("FRAPPE_HR_API_KEY", "").strip()
        )
        self.api_secret = (
            api_secret if api_secret is not None else os.getenv("FRAPPE_HR_API_SECRET", "").strip()
        )

    @property
    def has_live_credentials(self) -> bool:
        return bool(
            os.getenv("FRAPPE_HR_BASE_URL", "").strip()
            and os.getenv("FRAPPE_HR_API_KEY", "").strip()
            and os.getenv("FRAPPE_HR_API_SECRET", "").strip()
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"token {self.api_key}:{self.api_secret}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def capability_report(self, contract_test_passed: bool | None = None) -> ATSCapabilityReport:
        return ATSCapabilityReport(
            ats_name=self.ats_name,
            documentation_url=self.documentation_url,
            api_available=True,
            resume_storage_via_api=True,
            lexical_search_via_api=True,
            genuine_semantic_matching_via_api=False,
            same_task_benchmark_supported=False,
            test_mode=self.test_mode,
            auth_mechanism="Frappe token auth (Authorization: token <api_key>:<api_secret>)",
            verified_endpoints=list(self.verified_endpoints),
            contract_test_passed=contract_test_passed,
            notes=(
                "Frappe HR exposes DocType REST CRUD on `Job Applicant` and attachment uploads "
                "via `/api/method/upload_file`, with SQL/LIKE lexical filters. No built-in "
                "semantic embedding or behavioral evidence retrieval API is provided."
            ),
        )

    def health_check(self) -> ATSResponse:
        endpoint = "/api/resource/Job Applicant"
        start = perf_counter()
        try:
            with self._build_client(self._headers()) as client:
                resp = client.get(endpoint, params={"limit_page_length": 1})
                latency = (perf_counter() - start) * 1000.0
                ok = 200 <= resp.status_code < 300
                payload = resp.json() if resp.content else {}
                return ATSResponse(
                    ats_name=self.ats_name,
                    operation="health_check",
                    success=ok,
                    status_code=resp.status_code,
                    test_mode=self.test_mode,
                    endpoint=f"GET {endpoint}",
                    payload=payload if isinstance(payload, dict) else {"data": payload},
                    latency_ms=round(latency, 3),
                    error=None if ok else resp.text[:300],
                )
        except Exception as exc:
            return ATSResponse(
                ats_name=self.ats_name,
                operation="health_check",
                success=False,
                test_mode=self.test_mode,
                endpoint=f"GET {endpoint}",
                latency_ms=round((perf_counter() - start) * 1000.0, 3),
                error=str(exc),
            )

    def upload_synthetic_cv(self, cv: SyntheticCV) -> ATSResponse:
        self._assert_synthetic_cv(cv)
        applicant_endpoint = "/api/resource/Job Applicant"
        upload_endpoint = "/api/method/upload_file"
        body = {
            "applicant_name": cv.full_name,
            "email_id": cv.email,
            "phone_number": cv.phone,
            "notes": cv.resume_text_it,
        }
        start = perf_counter()
        try:
            with self._build_client(self._headers()) as client:
                resp = client.post(applicant_endpoint, json=body)
                if not (200 <= resp.status_code < 300):
                    latency = (perf_counter() - start) * 1000.0
                    return ATSResponse(
                        ats_name=self.ats_name,
                        operation="upload_synthetic_cv",
                        success=False,
                        status_code=resp.status_code,
                        test_mode=self.test_mode,
                        endpoint=f"POST {applicant_endpoint}",
                        latency_ms=round(latency, 3),
                        error=resp.text[:300],
                    )
                applicant_payload = resp.json() if resp.content else {}
                docname = (
                    applicant_payload.get("data", {}).get("name", cv.synthetic_id)
                    if isinstance(applicant_payload, dict)
                    else cv.synthetic_id
                )

                # Attach synthetic résumé text file via Frappe upload_file endpoint
                file_headers = {
                    "Authorization": f"token {self.api_key}:{self.api_secret}",
                    "Accept": "application/json",
                }
                upload_resp = client.post(
                    upload_endpoint,
                    headers=file_headers,
                    data={
                        "doctype": "Job Applicant",
                        "docname": str(docname),
                        "is_private": "1",
                    },
                    files={
                        "file": (
                            f"{cv.synthetic_id}.txt",
                            cv.resume_text_it.encode("utf-8"),
                            "text/plain",
                        )
                    },
                )
                latency = (perf_counter() - start) * 1000.0
                ok = 200 <= upload_resp.status_code < 300
                upload_payload = upload_resp.json() if upload_resp.content else {}
                return ATSResponse(
                    ats_name=self.ats_name,
                    operation="upload_synthetic_cv",
                    success=ok,
                    status_code=upload_resp.status_code,
                    test_mode=self.test_mode,
                    endpoint=f"POST {applicant_endpoint} + POST {upload_endpoint}",
                    payload={
                        "applicant": applicant_payload,
                        "file_upload": upload_payload,
                    },
                    latency_ms=round(latency, 3),
                    error=None if ok else upload_resp.text[:300],
                )
        except Exception as exc:
            return ATSResponse(
                ats_name=self.ats_name,
                operation="upload_synthetic_cv",
                success=False,
                test_mode=self.test_mode,
                endpoint=f"POST {applicant_endpoint}",
                latency_ms=round((perf_counter() - start) * 1000.0, 3),
                error=str(exc),
            )

    def search_candidates(self, query: str) -> ATSResponse:
        endpoint = "/api/resource/Job Applicant"
        filters = json.dumps([["Job Applicant", "notes", "like", f"%{query}%"]])
        start = perf_counter()
        try:
            with self._build_client(self._headers()) as client:
                resp = client.get(
                    endpoint,
                    params={
                        "fields": json.dumps(["name", "applicant_name", "email_id"]),
                        "filters": filters,
                    },
                )
                latency = (perf_counter() - start) * 1000.0
                ok = 200 <= resp.status_code < 300
                payload = resp.json() if resp.content else {}
                return ATSResponse(
                    ats_name=self.ats_name,
                    operation="search_candidates",
                    success=ok,
                    status_code=resp.status_code,
                    test_mode=self.test_mode,
                    endpoint=f"GET {endpoint}",
                    payload=payload if isinstance(payload, dict) else {"data": payload},
                    latency_ms=round(latency, 3),
                    error=None if ok else resp.text[:300],
                )
        except Exception as exc:
            return ATSResponse(
                ats_name=self.ats_name,
                operation="search_candidates",
                success=False,
                test_mode=self.test_mode,
                endpoint=f"GET {endpoint}",
                latency_ms=round((perf_counter() - start) * 1000.0, 3),
                error=str(exc),
            )

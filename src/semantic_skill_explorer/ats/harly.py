"""Harly ATS REST API v1 contract adapter (https://docs.harly.dev/developers/api-overview).

Honest capability disclosure:
Harly exposes a clean REST API v1 (`Bearer harly_sk_*`) for candidate storage, files,
jobs, and lexical listing/search. Its BYOK AI matching is an advisory dashboard scoring
feature rather than a public passage-level semantic embedding retrieval API, so identical
Task A/B benchmarking against JobResQA passages is NOT supported.
"""

from __future__ import annotations

import os
from time import perf_counter
from typing import Literal

import httpx

from semantic_skill_explorer.ats.base import ATSAdapter, ATSResponse, SyntheticCV
from semantic_skill_explorer.schemas import ATSCapabilityReport


class HarlyATSAdapter(ATSAdapter):
    """REST API v1 adapter for Harly ATS."""

    ats_name = "Harly ATS"
    documentation_url = "https://docs.harly.dev/developers/api-overview"
    verified_endpoints = [
        "GET /api/v1/me",
        "GET /api/v1/candidates",
        "POST /api/v1/candidates",
        "GET /api/v1/candidates/{id}/files",
        "GET /api/v1/jobs",
    ]

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        test_mode: Literal["mocked_contract", "live_api", "unsupported"] = "mocked_contract",
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_url = (
            base_url
            if base_url is not None
            else os.getenv("HARLY_BASE_URL", "https://api.harly.dev")
        )
        super().__init__(
            base_url=resolved_url,
            test_mode=test_mode,
            timeout=timeout,
            transport=transport,
        )
        self.api_key = api_key if api_key is not None else os.getenv("HARLY_API_KEY", "").strip()

    @property
    def has_live_credentials(self) -> bool:
        return bool(os.getenv("HARLY_BASE_URL", "").strip() and os.getenv("HARLY_API_KEY", "").strip())

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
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
            auth_mechanism="Bearer API key (Authorization: Bearer harly_sk_*)",
            verified_endpoints=list(self.verified_endpoints),
            contract_test_passed=contract_test_passed,
            notes=(
                "Harly REST API v1 supports candidate CRUD, résumé file attachments, jobs, and "
                "lexical search. Harly's BYOK AI matching is an advisory dashboard score and is "
                "not exposed as a reproducible passage-level semantic embedding retrieval API."
            ),
        )

    def health_check(self) -> ATSResponse:
        endpoint = "/api/v1/me"
        start = perf_counter()
        try:
            with self._build_client(self._headers()) as client:
                resp = client.get(endpoint)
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
        endpoint = "/api/v1/candidates"
        body = {
            "name": cv.full_name,
            "email": cv.email,
            "phone": cv.phone,
            "headline": cv.headline,
            "resume_text": cv.resume_text_it,
            "tags": ["synthetic-audit", *cv.target_skills],
        }
        start = perf_counter()
        try:
            with self._build_client(self._headers()) as client:
                resp = client.post(endpoint, json=body)
                latency = (perf_counter() - start) * 1000.0
                ok = 200 <= resp.status_code < 300
                payload = resp.json() if resp.content else {}
                return ATSResponse(
                    ats_name=self.ats_name,
                    operation="upload_synthetic_cv",
                    success=ok,
                    status_code=resp.status_code,
                    test_mode=self.test_mode,
                    endpoint=f"POST {endpoint}",
                    payload=payload if isinstance(payload, dict) else {"data": payload},
                    latency_ms=round(latency, 3),
                    error=None if ok else resp.text[:300],
                )
        except Exception as exc:
            return ATSResponse(
                ats_name=self.ats_name,
                operation="upload_synthetic_cv",
                success=False,
                test_mode=self.test_mode,
                endpoint=f"POST {endpoint}",
                latency_ms=round((perf_counter() - start) * 1000.0, 3),
                error=str(exc),
            )

    def search_candidates(self, query: str) -> ATSResponse:
        endpoint = "/api/v1/candidates"
        start = perf_counter()
        try:
            with self._build_client(self._headers()) as client:
                resp = client.get(endpoint, params={"search": query})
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

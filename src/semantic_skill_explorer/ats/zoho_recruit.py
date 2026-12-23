"""Zoho Recruit REST API v2 contract adapter (https://www.zoho.com/recruit/developer-guide/api/).

Honest capability disclosure:
Zoho Recruit REST API v2 supports OAuth2 (`Authorization: Zoho-oauthtoken ...`), candidate
creation (`POST /recruit/v2/Candidates`), and lexical candidate search
(`GET /recruit/v2/Candidates/search` using `word` or `criteria`). UI semantic recommendations
are not exposed as a reproducible passage-level semantic retrieval API.
"""

from __future__ import annotations

import os
from time import perf_counter
from typing import Literal

import httpx

from semantic_skill_explorer.ats.base import ATSAdapter, ATSResponse, SyntheticCV
from semantic_skill_explorer.schemas import ATSCapabilityReport


class ZohoRecruitAdapter(ATSAdapter):
    """REST API v2 adapter for Zoho Recruit."""

    ats_name = "Zoho Recruit"
    documentation_url = "https://www.zoho.com/recruit/developer-guide/api/"
    verified_endpoints = [
        "GET /recruit/v2/Candidates",
        "POST /recruit/v2/Candidates",
        "GET /recruit/v2/Candidates/search",
    ]

    def __init__(
        self,
        base_url: str | None = None,
        access_token: str | None = None,
        test_mode: Literal["mocked_contract", "live_api", "unsupported"] = "mocked_contract",
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_url = (
            base_url
            if base_url is not None
            else os.getenv("ZOHO_RECRUIT_BASE_URL", "https://recruit.zoho.eu")
        )
        super().__init__(
            base_url=resolved_url,
            test_mode=test_mode,
            timeout=timeout,
            transport=transport,
        )
        self.access_token = (
            access_token
            if access_token is not None
            else os.getenv("ZOHO_RECRUIT_ACCESS_TOKEN", "").strip()
        )

    @property
    def has_live_credentials(self) -> bool:
        return bool(os.getenv("ZOHO_RECRUIT_ACCESS_TOKEN", "").strip())

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Zoho-oauthtoken {self.access_token}",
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
            auth_mechanism="OAuth 2.0 (Authorization: Zoho-oauthtoken <access_token>)",
            verified_endpoints=list(self.verified_endpoints),
            contract_test_passed=contract_test_passed,
            notes=(
                "Zoho Recruit REST API v2 supports candidate creation and lexical `word`/`criteria` "
                "search. Product-UI AI recommendations are not exposed via a reproducible "
                "passage-level semantic retrieval API for JobResQA benchmarking."
            ),
        )

    def health_check(self) -> ATSResponse:
        endpoint = "/recruit/v2/Candidates"
        start = perf_counter()
        try:
            with self._build_client(self._headers()) as client:
                resp = client.get(endpoint, params={"per_page": 1})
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
        endpoint = "/recruit/v2/Candidates"
        parts = cv.full_name.split(" ", 1)
        first_name = parts[0]
        last_name = parts[1] if len(parts) > 1 else "Synthetic"
        body = {
            "data": [
                {
                    "First_Name": first_name,
                    "Last_Name": last_name,
                    "Email": cv.email,
                    "Phone": cv.phone,
                    "Current_Job_Title": cv.headline,
                    "Skill_Set": ", ".join(cv.target_skills),
                    "Candidate_Summary": cv.resume_text_it,
                }
            ]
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

    def search_candidates(self, query: str, criteria: str | None = None) -> ATSResponse:
        endpoint = "/recruit/v2/Candidates/search"
        params = {"criteria": criteria} if criteria else {"word": query}
        start = perf_counter()
        try:
            with self._build_client(self._headers()) as client:
                resp = client.get(endpoint, params=params)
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

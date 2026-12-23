"""OpenCATS ATS audit adapter (honest unsupported-API disclosure).

OpenCATS is an open-source legacy PHP ATS that does NOT ship a standardized modern public
REST API or semantic retrieval endpoint out of the box. This adapter documents that
limitation transparently and NEVER claims Workday or enterprise ATS replication.
"""

from __future__ import annotations

import os
from typing import Literal

import httpx

from semantic_skill_explorer.ats.base import ATSAdapter, ATSResponse, SyntheticCV
from semantic_skill_explorer.schemas import ATSCapabilityReport


class OpenCATSAdapter(ATSAdapter):
    """Audit adapter documenting OpenCATS lack of standardized public REST/semantic API."""

    ats_name = "OpenCATS"
    documentation_url = "https://www.opencats.org/"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        test_mode: Literal["mocked_contract", "live_api", "unsupported"] = "unsupported",
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_url = (
            base_url if base_url is not None else os.getenv("OPENCATS_BASE_URL", "").strip()
        )
        super().__init__(
            base_url=resolved_url,
            test_mode="unsupported",
            timeout=timeout,
            transport=transport,
        )
        self.api_key = api_key if api_key is not None else os.getenv("OPENCATS_API_KEY", "").strip()

    @property
    def has_live_credentials(self) -> bool:
        return False

    def capability_report(self, contract_test_passed: bool | None = None) -> ATSCapabilityReport:
        return ATSCapabilityReport(
            ats_name=self.ats_name,
            documentation_url=self.documentation_url,
            api_available=False,
            resume_storage_via_api=False,
            lexical_search_via_api=False,
            genuine_semantic_matching_via_api=False,
            same_task_benchmark_supported=False,
            test_mode="unsupported",
            auth_mechanism="None (no standardized public REST API in core OpenCATS)",
            verified_endpoints=[],
            contract_test_passed=None,
            notes=(
                "OpenCATS does not provide a standardized modern public REST or semantic "
                "matching API out of the box (requiring custom PHP plugins or direct DB access). "
                "Automated API benchmarking is therefore honestly marked unsupported, and no "
                "Workday or proprietary enterprise ATS replication is claimed."
            ),
        )

    def _unsupported(self, operation: str) -> ATSResponse:
        return ATSResponse(
            ats_name=self.ats_name,
            operation=operation,
            success=False,
            status_code=None,
            test_mode="unsupported",
            endpoint="",
            payload={},
            latency_ms=0.0,
            error=(
                "OpenCATS lacks a standardized public REST API out of the box; "
                "operation is marked unsupported."
            ),
        )

    def health_check(self) -> ATSResponse:
        return self._unsupported("health_check")

    def upload_synthetic_cv(self, cv: SyntheticCV) -> ATSResponse:
        self._assert_synthetic_cv(cv)
        return self._unsupported("upload_synthetic_cv")

    def search_candidates(self, query: str) -> ATSResponse:
        return self._unsupported("search_candidates")

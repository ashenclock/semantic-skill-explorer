"""Contract tests for external ATS adapters (Harly, Frappe HR, Zoho Recruit, OpenCATS).

All default tests run offline via `httpx.MockTransport` with strictly synthetic, PII-free
Italian CVs. Optional live API tests are marked `@pytest.mark.live_api` and skip cleanly
when environment credentials are unset.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx
import pandas as pd
import pytest
from pydantic import ValidationError

from semantic_skill_explorer.ats.base import SyntheticCV, generate_synthetic_italian_cvs
from semantic_skill_explorer.ats.benchmark import (
    build_frappe_hr_mock_transport,
    build_harly_mock_transport,
    build_zoho_recruit_mock_transport,
    run_ats_audit,
)
from semantic_skill_explorer.ats.frappe_hr import FrappeHRAdapter
from semantic_skill_explorer.ats.harly import HarlyATSAdapter
from semantic_skill_explorer.ats.opencats import OpenCATSAdapter
from semantic_skill_explorer.ats.zoho_recruit import ZohoRecruitAdapter


def test_synthetic_cvs_enforce_pii_free_invalid_tld() -> None:
    cvs = generate_synthetic_italian_cvs(count=4)
    assert len(cvs) == 4
    for cv in cvs:
        assert cv.is_synthetic is True
        assert cv.pii_free_verified is True
        assert cv.email.endswith(".invalid")
        assert "SINTETICO" in cv.resume_text_it.upper()

    with pytest.raises(ValidationError):
        SyntheticCV(
            synthetic_id="BAD-001",
            full_name="Mario Rossi",
            email="mario.rossi@gmail.com",
            headline="Engineer",
            resume_text_it="Real email should be rejected.",
        )


def test_harly_mocked_contract_and_honest_capabilities() -> None:
    transport = build_harly_mock_transport()
    adapter = HarlyATSAdapter(
        base_url="https://mock.harly.invalid",
        api_key="harly_sk_test_123",
        test_mode="mocked_contract",
        transport=transport,
    )
    cvs = generate_synthetic_italian_cvs(count=2)

    health = adapter.health_check()
    assert health.success is True
    assert health.status_code == 200
    assert health.test_mode == "mocked_contract"

    upload = adapter.upload_synthetic_cv(cvs[0])
    assert upload.success is True
    assert upload.status_code == 201

    lexical = adapter.search_candidates("coordinatore")
    assert lexical.success is True
    assert len(lexical.payload["data"]) == 1

    # Lexical search misses implicit psychological construct terms not literally in CV
    implicit = adapter.search_candidates("leadership trasformativa")
    assert implicit.success is True
    assert len(implicit.payload["data"]) == 0

    # Auth rejection check
    bad_adapter = HarlyATSAdapter(
        base_url="https://mock.harly.invalid",
        api_key="invalid_prefix_token",
        test_mode="mocked_contract",
        transport=transport,
    )
    assert bad_adapter.health_check().status_code == 401

    cap = adapter.capability_report(contract_test_passed=True)
    assert cap.api_available is True
    assert cap.resume_storage_via_api is True
    assert cap.lexical_search_via_api is True
    assert cap.genuine_semantic_matching_via_api is False
    assert cap.same_task_benchmark_supported is False
    assert cap.test_mode == "mocked_contract"
    assert "GET /api/v1/me" in cap.verified_endpoints
    assert "GET /api/v1/candidates/{id}/files" in cap.verified_endpoints
    assert "GET /api/v1/jobs" in cap.verified_endpoints


def test_frappe_hr_mocked_contract_and_honest_capabilities() -> None:
    transport = build_frappe_hr_mock_transport()
    adapter = FrappeHRAdapter(
        base_url="https://mock.frappe.invalid",
        api_key="test_key",
        api_secret="test_secret",
        test_mode="mocked_contract",
        transport=transport,
    )
    cv = generate_synthetic_italian_cvs(count=1)[0]

    assert adapter.health_check().success is True
    upload = adapter.upload_synthetic_cv(cv)
    assert upload.success is True
    assert "applicant" in upload.payload
    assert "file_upload" in upload.payload

    search = adapter.search_candidates("team interfunzionale")
    assert search.success is True
    assert len(search.payload["data"]) == 1

    bad_adapter = FrappeHRAdapter(
        base_url="https://mock.frappe.invalid",
        api_key="",
        api_secret="",
        test_mode="mocked_contract",
        transport=httpx.MockTransport(lambda req: httpx.Response(401, json={"error": "unauth"})),
    )
    assert bad_adapter.health_check().success is False

    cap = adapter.capability_report(contract_test_passed=True)
    assert cap.api_available is True
    assert cap.resume_storage_via_api is True
    assert cap.lexical_search_via_api is True
    assert cap.genuine_semantic_matching_via_api is False
    assert cap.same_task_benchmark_supported is False


def test_zoho_recruit_mocked_contract_and_honest_capabilities() -> None:
    transport = build_zoho_recruit_mock_transport()
    adapter = ZohoRecruitAdapter(
        base_url="https://mock.zoho.invalid",
        access_token="mock_oauth_token_xyz",
        test_mode="mocked_contract",
        transport=transport,
    )
    cv = generate_synthetic_italian_cvs(count=1)[0]

    assert adapter.health_check().success is True
    upload = adapter.upload_synthetic_cv(cv)
    assert upload.success is True
    assert upload.status_code == 201

    search = adapter.search_candidates("migrazione")
    assert search.success is True
    assert len(search.payload["data"]) == 1

    # Also verify criteria parameter forwarding
    criteria_search = adapter.search_candidates("ignored", criteria="(Email:equals:synthetic.candidate.001@example.invalid)")
    assert criteria_search.success is True

    cap = adapter.capability_report(contract_test_passed=True)
    assert cap.api_available is True
    assert cap.resume_storage_via_api is True
    assert cap.lexical_search_via_api is True
    assert cap.genuine_semantic_matching_via_api is False
    assert cap.same_task_benchmark_supported is False


def test_opencats_reports_honest_unsupported_contract() -> None:
    adapter = OpenCATSAdapter()
    cv = generate_synthetic_italian_cvs(count=1)[0]

    cap = adapter.capability_report()
    assert cap.api_available is False
    assert cap.resume_storage_via_api is False
    assert cap.lexical_search_via_api is False
    assert cap.genuine_semantic_matching_via_api is False
    assert cap.same_task_benchmark_supported is False
    assert cap.test_mode == "unsupported"
    assert "not" in cap.notes.lower()

    for resp in (
        adapter.health_check(),
        adapter.upload_synthetic_cv(cv),
        adapter.search_candidates("leadership"),
    ):
        assert resp.success is False
        assert resp.test_mode == "unsupported"


def test_run_ats_audit_writes_json_and_csv(tmp_path: Path) -> None:
    result = run_ats_audit(allow_live=False, output_dir=tmp_path)
    assert result["pii_free_verified"] is True
    assert len(result["summary"]) == 4

    json_path = tmp_path / "ats_benchmark.json"
    csv_path = tmp_path / "ats_benchmark.csv"
    assert json_path.exists()
    assert csv_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    modes = {row["ats_name"]: row["test_mode"] for row in loaded["summary"]}
    assert modes == {
        "Harly ATS": "mocked_contract",
        "Frappe HR": "mocked_contract",
        "Zoho Recruit": "mocked_contract",
        "OpenCATS": "unsupported",
    }

    df = pd.read_csv(csv_path)
    assert len(df) == 4
    assert (df["genuine_semantic_matching_via_api"] == False).all()  # noqa: E712
    assert (df["same_task_benchmark_supported"] == False).all()  # noqa: E712


def test_no_hardcoded_real_secrets_in_ats_modules() -> None:
    ats_dir = Path(__file__).resolve().parents[1] / "src" / "semantic_skill_explorer" / "ats"
    secret_patterns = [
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"harly_sk_(?!mock|test)[A-Za-z0-9_]{16,}"),
        re.compile(r"1000\.[a-f0-9]{24,}\.[a-f0-9]{24,}"),  # Zoho real OAuth token pattern
    ]
    for py_file in ats_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for pat in secret_patterns:
            assert pat.search(text) is None, f"Potential secret found in {py_file.name}"


@pytest.mark.live_api
def test_harly_live_api_health_check() -> None:
    if not (os.getenv("HARLY_BASE_URL") and os.getenv("HARLY_API_KEY")):
        pytest.skip("HARLY_BASE_URL / HARLY_API_KEY not set")
    adapter = HarlyATSAdapter(test_mode="live_api")
    resp = adapter.health_check()
    assert resp.test_mode == "live_api"
    assert resp.success is True


@pytest.mark.live_api
def test_frappe_hr_live_api_health_check() -> None:
    if not (
        os.getenv("FRAPPE_HR_BASE_URL")
        and os.getenv("FRAPPE_HR_API_KEY")
        and os.getenv("FRAPPE_HR_API_SECRET")
    ):
        pytest.skip("FRAPPE_HR_* credentials not set")
    adapter = FrappeHRAdapter(test_mode="live_api")
    resp = adapter.health_check()
    assert resp.test_mode == "live_api"
    assert resp.success is True


@pytest.mark.live_api
def test_zoho_recruit_live_api_health_check() -> None:
    if not os.getenv("ZOHO_RECRUIT_ACCESS_TOKEN"):
        pytest.skip("ZOHO_RECRUIT_ACCESS_TOKEN not set")
    adapter = ZohoRecruitAdapter(test_mode="live_api")
    resp = adapter.health_check()
    assert resp.test_mode == "live_api"
    assert resp.success is True

"""Tests for Jev / Cloudflare Clef-compatible System One models, schemas & mocked REST adapters."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from semantic_skill_explorer.app.api import create_app
from semantic_skill_explorer.config import REPO_ROOT, resolve_path
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.models.system_one import (
    CloudflareClefWorkersAdapter,
    LocalSystemOneEngine,
    TypeSafeJevAdapter,
    build_hr_cv_systemone_request,
    build_hr_passage_systemone_request,
    format_systemone_answer,
)


def _skills():
    return load_taxonomy(resolve_path("configs/esco_taxonomy_it.json"))


def test_format_systemone_answer_primitives() -> None:
    noul = format_systemone_answer({"type": "noul"}, {"true": 0.82, "false": 0.18})
    assert noul == {"type": "noul", "noul": 0.82}

    choice = format_systemone_answer(
        {"type": "choice", "criteria": {"a": "opt a", "b": "opt b"}},
        {"a": 2.0, "b": 8.0},
    )
    assert choice["type"] == "choice" and choice["choice"] == "b"
    assert abs(sum(choice["probabilities"].values()) - 1.0) < 1e-3

    score = format_systemone_answer(
        {"type": "score", "criteria": ["l0", "l1", "l2", "l3"]},
        {"0": 0.0, "1": 0.0, "2": 0.5, "3": 0.5},
    )
    assert score["type"] == "score" and score["score"] == 2.5
    assert score["legend"]["3"] == "l3"


def test_hr_schemas_and_local_engine_traps() -> None:
    skills = _skills()
    lead = next(s for s in skills if s.skill_id == "leadership")
    engine = LocalSystemOneEngine(skills)

    # Implicit grounded episode
    req_pos = build_hr_passage_systemone_request(
        "Ho riorganizzato i turni di 14 magazzinieri riducendo i ritardi del 28%.", lead
    )
    res_pos = engine.decide(req_pos)
    assert res_pos.usage["output_tokens"] == 0
    assert res_pos.answers["skill_present"]["noul"] >= 0.7
    assert res_pos.answers["evidence_type"]["choice"] == "implicit_behavior"
    assert res_pos.answers["is_negated_or_third_party"]["noul"] < 0.2

    # Explicit negation trap
    req_neg = build_hr_passage_systemone_request(
        "Non ho mai coordinato altri colleghi né gestito turni.", lead
    )
    res_neg = engine.decide(req_neg)
    assert res_neg.answers["skill_present"]["noul"] < 0.2
    assert res_neg.answers["is_negated_or_third_party"]["noul"] > 0.8
    assert res_neg.answers["evidence_type"]["choice"] == "none"

    # Empty buzzword trap
    req_buzz = build_hr_passage_systemone_request(
        "Leadership carismatica, gestione team, visione strategica.", lead
    )
    res_buzz = engine.decide(req_buzz)
    assert res_buzz.answers["is_empty_buzzword"]["noul"] > 0.8
    assert res_buzz.answers["skill_present"]["noul"] < 0.2

    # Full-CV multi-skill schema
    req_cv = build_hr_cv_systemone_request(
        "Ho guidato 8 tecnici e risolto un blocco critico riducendo i tempi del 40%.", skills
    )
    res_cv = engine.decide(req_cv)
    assert "dominant_skill" in res_cv.answers and res_cv.usage["output_tokens"] == 0


def test_systemone_fastapi_endpoint(tmp_path: Path) -> None:
    tax_tmp = tmp_path / "esco.json"
    shutil.copy2(REPO_ROOT / "configs" / "esco_taxonomy_it.json", tax_tmp)
    client = TestClient(create_app(gold_annotations_path=tmp_path / "gold.csv", taxonomy_path=tax_tmp))
    lead = next(s for s in _skills() if s.skill_id == "leadership")
    body = build_hr_passage_systemone_request(
        "Leadership di un team di 5 sviluppatori: ho ridotto i bug del 30%.", lead, model="local-systemone-esco"
    )
    resp = client.post("/v1/systemone", json=body)
    assert resp.status_code == 200
    data = resp.json()
    assert data["usage"]["output_tokens"] == 0
    assert data["answers"]["skill_present"]["type"] == "noul"
    assert data["answers"]["evidence_type"]["choice"] == "explicit_grounded"


@pytest.mark.parametrize("adapter_cls", [CloudflareClefWorkersAdapter, TypeSafeJevAdapter])
def test_external_systemone_adapters_mocked_contract(adapter_cls) -> None:
    mock_payload = {
        "model": "mock-systemone",
        "answers": {"urgent": {"type": "noul", "noul": 0.91}},
        "usage": {"input_tokens": 12, "output_tokens": 0},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        sent = json.loads(request.content.decode("utf-8"))
        assert "state" in sent and "questions" in sent
        if adapter_cls is CloudflareClefWorkersAdapter:
            return httpx.Response(200, json={"success": True, "result": mock_payload})
        return httpx.Response(200, json=mock_payload)

    transport = httpx.MockTransport(handler)
    if adapter_cls is CloudflareClefWorkersAdapter:
        adapter = adapter_cls(account_id="acc123", api_token="tok_test", transport=transport)
    else:
        adapter = adapter_cls(api_url="https://mock.typesafe.ai/v1/systemone", api_key="jev_test", transport=transport)

    res = adapter.decide({"state": "test", "questions": {"urgent": {"type": "noul", "instructions": "Urgent?"}}})
    assert res.answers["urgent"]["noul"] == 0.91
    assert res.usage["output_tokens"] == 0

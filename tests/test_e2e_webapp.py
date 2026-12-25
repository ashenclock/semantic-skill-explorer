"""Playwright E2E test for the redesigned FastAPI + React SPA (zero Streamlit, zero local neural inference)."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from semantic_skill_explorer.config import REPO_ROOT


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, timeout: float = 25.0) -> None:
    url = f"http://127.0.0.1:{port}/api/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"FastAPI server did not become healthy on {url}")


@pytest.fixture(scope="module")
def webapp_url() -> Iterator[str]:
    dist_index = REPO_ROOT / "frontend" / "dist" / "index.html"
    assert dist_index.exists(), "Run `npm run build` inside frontend/ before E2E tests."
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "semantic_skill_explorer.app.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _wait_health(port)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.e2e
def test_react_spa_all_six_routes_and_interactions(webapp_url: str, tmp_path: Path) -> None:
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chrome")
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(webapp_url, wait_until="networkidle", timeout=30000)

        # 1. Guided Home Landing
        page.get_by_text("Skill Explorer").first.wait_for(timeout=10000)
        page.get_by_role("heading", name="Trova soft skill reali nei CV, anche quando non sono scritte alla lettera.").wait_for(timeout=10000)

        # 2. Search & Upload CV
        page.get_by_role("button", name="Cerca & Carica CV").click()
        page.get_by_role("heading", name="Cerca & Carica CV").wait_for(timeout=10000)
        page.get_by_text("Confronta con parole").first.click()
        page.wait_for_timeout(300)

        sample_cv = tmp_path / "cv_test.txt"
        sample_cv.write_text(
            "ESPERIENZE\n\nHo coordinato un team di 5 sviluppatori Python risolvendo blocchi in produzione.",
            encoding="utf-8",
        )
        page.get_by_role("button", name="Carica il tuo CV").click()
        page.locator('input[type="file"]').set_input_files(str(sample_cv))
        page.get_by_text("Gruppo più vicino").first.wait_for(timeout=10000)

        # 3. 3 Cluster & CV
        page.get_by_role("button", name="3 Cluster & CV").click()
        page.get_by_role("heading", name="I 3 gruppi di profili (e il CV tipico)").wait_for(timeout=10000)
        page.get_by_role("button", name="Elenco").click()
        page.wait_for_timeout(300)
        page.get_by_role("button", name="Mappa visiva").click()
        page.get_by_role("button", name="Dettagli tecnici").click()
        page.wait_for_timeout(300)

        # 4. Evidenze (Vista chiara default + Grafo tecnico)
        page.get_by_role("button", name="Evidenze").click()
        page.get_by_role("heading", name="Percorso delle evidenze").wait_for(timeout=10000)
        page.get_by_role("button", name="Grafo tecnico").click()
        page.wait_for_timeout(400)
        page.get_by_role("button", name="Vista chiara").click()

        # 5. Confronto ATS & 18 Modelli AI
        page.get_by_role("button", name="Confronto ATS").click()
        page.get_by_role("heading", name="Confronto con gli ATS e 18 Modelli AI").wait_for(timeout=10000)
        page.get_by_text("Resume-Matcher v1.4").first.wait_for(timeout=10000)
        page.get_by_role("button", name="Stress-Test & System 2").click()
        page.wait_for_timeout(300)
        page.get_by_role("button", name="18 Modelli AI").click()
        page.get_by_text("Addestrati (nostri)").first.wait_for(timeout=10000)
        page.get_by_role("button", name="Livello CV & QA").click()
        page.get_by_text("Qwen 4B locale").first.wait_for(timeout=10000)
        page.get_by_role("button", name="Test dei componenti (8)").click()
        page.wait_for_timeout(300)

        # 6. Revisione umana (NEVER submit — keep human_gold_annotations.csv untouched!)
        page.get_by_role("button", name="Revisione").click()
        page.get_by_role("heading", name="Revisione umana (casi dubbi)").wait_for(timeout=10000)
        page.get_by_role("button", name="Mostra CV completo").click()
        page.wait_for_timeout(300)
        page.get_by_role("button", name="Vedi bozza AI").click()
        page.wait_for_timeout(200)
        page.get_by_role("button", name="Modifica definizioni").click()
        page.wait_for_timeout(300)

        browser.close()

    assert not console_errors, f"Console errors detected: {console_errors}"
    assert not page_errors, f"Uncaught page errors detected: {page_errors}"

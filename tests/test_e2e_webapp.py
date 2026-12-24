"""Playwright E2E test for the FastAPI + React SPA (zero Streamlit, zero local neural inference)."""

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
def test_react_spa_all_five_tabs_and_interactions(webapp_url: str, tmp_path: Path) -> None:
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chrome")
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(webapp_url, wait_until="networkidle", timeout=30000)

        # 1. Clusters & Medoids landing
        page.get_by_role("heading", name="Esplora i 3 Cluster e il CV Medioide").wait_for(timeout=10000)
        page.get_by_text("CV Medioide Globale").wait_for(timeout=10000)
        page.get_by_role("button", name="Vedi Medioide").first.click()
        page.get_by_text("Evidenza testuale principale per competenza").wait_for(timeout=10000)

        # Switch to Evidence Passages mode and Pretrained model
        page.get_by_role("button", name="Evidenze (Passaggi top)").click()
        page.get_by_text("Testo del passaggio").wait_for(timeout=10000)
        page.get_by_role("button", name="SBERT-IT Pretrained").click()
        page.wait_for_timeout(400)
        page.get_by_role("button", name="105 CV (Profili)").click()
        page.get_by_role("button", name="Fine-Tuned SOTA (110M)").click()

        # Upload synthetic TXT CV
        sample_cv = tmp_path / "cv_test.txt"
        sample_cv.write_text(
            "ESPERIENZE\n\nHo coordinato un team di 5 sviluppatori Python risolvendo blocchi in produzione.",
            encoding="utf-8",
        )
        page.get_by_role("button", name="Carica il tuo CV (PDF/TXT)").click()
        page.locator('input[type="file"]').set_input_files(str(sample_cv))
        page.get_by_text("Cluster assegnato").wait_for(timeout=10000)

        # 2. Search & QA
        page.get_by_role("button", name="Cerca nei CV & QA").click()
        page.get_by_role("heading", name="Cerca nei CV & Question Answering").wait_for(timeout=10000)
        page.get_by_text("Risposta sintetica basata sulle evidenze").wait_for(timeout=10000)

        # 3. Evidence Graph
        page.get_by_role("button", name="Grafo Evidenze").click()
        page.get_by_role("heading", name="Grafo delle Evidenze (6 livelli)").wait_for(timeout=10000)
        page.get_by_text("Passaggio testuale verificabile").wait_for(timeout=10000)

        # 4. Benchmarks SOTA & ATS
        page.get_by_role("button", name="Benchmark SOTA & ATS").click()
        page.get_by_role("heading", name="Benchmark SOTA & Audit ATS").wait_for(timeout=10000)
        page.get_by_text("finetuned_v2_hardneg_110m").first.wait_for(timeout=10000)
        page.get_by_role("button", name="Audit ATS & Guida AI-ATS").click()
        page.get_by_text("Affinda").wait_for(timeout=10000)

        # 5. Annotation & ESCO (do NOT submit — keep human_gold_annotations.csv untouched!)
        page.get_by_role("button", name="Annotazione & ESCO").click()
        page.get_by_role("heading", name="Annotazione Cieca & Tassonomia ESCO").wait_for(timeout=10000)
        page.get_by_role("button", name="Rivela voti pannello AI").click()
        page.get_by_text("silver_weak — NON è gold umano").wait_for(timeout=10000)
        page.get_by_role("button", name="Editor ESCO v1.2.0").click()
        page.get_by_text("Definizione psicologica operativa").wait_for(timeout=10000)

        browser.close()

    assert not console_errors, f"Console errors detected: {console_errors}"
    assert not page_errors, f"Uncaught page errors detected: {page_errors}"

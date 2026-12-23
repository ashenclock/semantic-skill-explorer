"""Playwright end-to-end tests for the 5-page Streamlit Semantic Skill Explorer application."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Iterator

import pymupdf
import pytest
from playwright.sync_api import Page, sync_playwright

from semantic_skill_explorer.config import REPO_ROOT

APP_PATH = REPO_ROOT / "src" / "semantic_skill_explorer" / "app" / "streamlit_app.py"
SYSTEM_CHROME_PATH = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

ALL_PAGES = [
    ("Semantic Space Explorer", "Semantic Space Explorer"),
    ("Skill Evidence Graph", "Skill Evidence Knowledge Graph"),
    ("Search & Question Answering", "Search & Grounded Question Answering"),
    ("Research Dashboard", "Research Dashboard"),
    ("Annotation Studio", "Annotation Studio"),
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_streamlit(port: int, timeout: float = 45.0) -> None:
    url = f"http://127.0.0.1:{port}/_stcore/health"
    deadline = time.time() + timeout
    last_exc: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_exc = exc
        time.sleep(0.5)
    raise RuntimeError(f"Streamlit server failed to start on port {port}: {last_exc}")


def _wait_idle(page: Page, timeout_ms: int = 30000) -> None:
    page.wait_for_selector('[data-testid="stSidebar"]', timeout=timeout_ms)
    try:
        page.wait_for_selector('[data-testid="stStatusWidget"]', state="hidden", timeout=timeout_ms)
    except Exception:
        pass
    page.wait_for_timeout(1000)


def _assert_zero_exceptions(page: Page, context_name: str) -> None:
    exc_locator = page.locator('[data-testid="stException"]')
    if exc_locator.count() > 0:
        pytest.fail(f"Streamlit exception on {context_name}:\n{exc_locator.first.inner_text()}")


@pytest.fixture(scope="module")
def streamlit_base_url() -> Iterator[str]:
    port = _free_port()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.headless=true",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--browser.gatherUsageStats=false",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_streamlit(port)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.e2e
def test_navigate_all_five_pages_and_upload_resumes(
    streamlit_base_url: str, tmp_path: Path
) -> None:
    # Create synthetic Italian .txt and .pdf résumés for upload verification
    txt_file = tmp_path / "synthetic_cv_it.txt"
    txt_file.write_text(
        "ESPERIENZE\n\n"
        "Coordinatrice di progetto IT a Torino. Ho guidato un team multidisciplinare di 5 persone "
        "sviluppando microservizi Python e gestendo il dialogo con i clienti.\n\n"
        "COMPETENZE\n\n"
        "Leadership collaborativa, analisi dati, SQL, comunicazione efficace.",
        encoding="utf-8",
    )

    pdf_file = tmp_path / "synthetic_cv_it.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_textbox(
        pymupdf.Rect(50, 50, 540, 760),
        "ESPERIENZE\n\nResponsabile controllo di gestione con esperienza in budget, analisi KPI e leadership.",
        fontsize=11,
    )
    doc.save(str(pdf_file))
    doc.close()

    with sync_playwright() as pw:
        launch_kwargs = {"headless": True}
        if SYSTEM_CHROME_PATH.exists():
            launch_kwargs["executable_path"] = str(SYSTEM_CHROME_PATH)
        browser = pw.chromium.launch(**launch_kwargs)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        page.goto(streamlit_base_url, wait_until="domcontentloaded", timeout=45000)
        _wait_idle(page)

        sidebar = page.locator('[data-testid="stSidebar"]')
        assert "Semantic Skill Explorer" in sidebar.inner_text()
        assert "does NOT claim to measure actual psychological competence" in sidebar.inner_text()

        # 1. Navigate across all 5 pages and verify zero Streamlit exceptions
        for nav_label, expected_heading in ALL_PAGES:
            sidebar.get_by_text(nav_label, exact=True).click()
            _wait_idle(page)
            _assert_zero_exceptions(page, nav_label)
            body_text = page.locator('[data-testid="stAppViewContainer"]').inner_text()
            assert expected_heading in body_text, f"Heading '{expected_heading}' missing on '{nav_label}'"

        # 2. Return to Semantic Space Explorer and upload synthetic .txt and .pdf résumés
        sidebar.get_by_text("Semantic Space Explorer", exact=True).click()
        _wait_idle(page)
        _assert_zero_exceptions(page, "Semantic Space Explorer (return)")

        file_input = page.locator('input[type="file"]').first
        file_input.set_input_files(str(txt_file))
        _wait_idle(page)
        _assert_zero_exceptions(page, "Semantic Space Explorer (TXT upload)")
        assert "synthetic_cv_it.txt" in page.locator('[data-testid="stAppViewContainer"]').inner_text()

        file_input.set_input_files(str(pdf_file))
        _wait_idle(page)
        _assert_zero_exceptions(page, "Semantic Space Explorer (PDF upload)")
        assert "synthetic_cv_it.pdf" in page.locator('[data-testid="stAppViewContainer"]').inner_text()

        context.close()
        browser.close()

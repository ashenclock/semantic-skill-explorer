"""Capture 1440x900 Playwright screenshots of all 6 redesigned views of the FastAPI + React SPA."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "screenshots"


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
    raise RuntimeError(f"Server did not start on {url}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in OUT_DIR.glob("*.png"):
        old_png.unlink()

    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "semantic_skill_explorer.app.api:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _wait_health(port)
        url = f"http://127.0.0.1:{port}"
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel="chrome")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(url, wait_until="networkidle", timeout=30000)

            def snap(filename: str, wait_ms: int = 600) -> None:
                page.evaluate("window.scrollTo(0, 0)")
                page.wait_for_timeout(wait_ms)
                page.screenshot(path=str(OUT_DIR / filename), full_page=True)
                print(f"[OK] {filename}")

            page.get_by_role("heading", name="Trova soft skill reali nei CV, anche quando non sono scritte alla lettera.").wait_for(timeout=10000)
            snap("01_home.png", 500)

            page.get_by_role("button", name="3 Cluster & CV").click()
            page.get_by_text("Profilo tipico globale").first.wait_for(timeout=15000)
            page.get_by_text("Contorno rombo").wait_for(timeout=15000)
            snap("02_clusters_medoids.png", 1200)

            page.get_by_role("button", name="Cerca & Carica CV").click()
            page.get_by_role("heading", name="Cerca & Carica CV").wait_for(timeout=10000)
            snap("03_search_upload.png", 600)

            page.get_by_role("button", name="Evidenze").click()
            page.get_by_role("heading", name="Percorso delle evidenze").wait_for(timeout=10000)
            snap("04_evidence_cards.png", 600)

            page.get_by_role("button", name="Grafo tecnico").click()
            snap("04b_evidence_graph.png", 600)

            page.get_by_role("button", name="Confronto ATS").click()
            page.get_by_role("heading", name="Confronto con gli ATS e 18 Modelli AI").wait_for(timeout=10000)
            snap("05_benchmarks_ats.png", 900)

            page.get_by_role("button", name="Stress-Test & System 2").click()
            page.wait_for_timeout(600)
            snap("05b_stress_test_system2.png", 500)

            page.get_by_role("button", name="Revisione").click()
            page.get_by_role("heading", name="Revisione umana (casi dubbi)").wait_for(timeout=10000)
            snap("06_annotation_review.png", 500)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()

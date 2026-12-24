"""Capture 1440x900 Playwright screenshots of all 5 pages of the FastAPI + React SPA."""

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

            page.get_by_text("CV Medioide Globale").wait_for(timeout=10000)
            page.wait_for_timeout(800)
            page.screenshot(path=str(OUT_DIR / "01_clusters_medoids.png"), full_page=True)
            print("[OK] 01_clusters_medoids.png")

            page.get_by_role("button", name="Evidenze (Passaggi top)").click()
            page.get_by_text("Testo del passaggio").wait_for(timeout=10000)
            page.wait_for_timeout(700)
            page.screenshot(path=str(OUT_DIR / "01b_evidence_clusters.png"), full_page=True)
            print("[OK] 01b_evidence_clusters.png")

            page.get_by_role("button", name="Cerca nei CV & QA").click()
            page.get_by_text("Risposta sintetica basata sulle evidenze").wait_for(timeout=10000)
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT_DIR / "02_search_qa.png"), full_page=True)
            print("[OK] 02_search_qa.png")

            page.get_by_role("button", name="Grafo Evidenze").click()
            page.get_by_text("Passaggio testuale verificabile").wait_for(timeout=10000)
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT_DIR / "03_evidence_graph.png"), full_page=True)
            print("[OK] 03_evidence_graph.png")

            page.get_by_role("button", name="Benchmark SOTA & ATS").click()
            page.get_by_text("finetuned_v2_hardneg_110m").first.wait_for(timeout=10000)
            page.wait_for_timeout(700)
            page.screenshot(path=str(OUT_DIR / "04_benchmarks_sota_ats.png"), full_page=True)
            print("[OK] 04_benchmarks_sota_ats.png")

            page.get_by_role("button", name="Annotazione & ESCO").click()
            page.get_by_role("heading", name="Annotazione Cieca & Tassonomia ESCO").wait_for(timeout=10000)
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "05_annotation_esco.png"), full_page=True)
            print("[OK] 05_annotation_esco.png")

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()

"""Automated Playwright screenshot capture and smoke verification across all 5 Streamlit pages.

Launches Streamlit headless on 127.0.0.1:8511 (or a free fallback port), navigates across all 5 pages,
verifies zero Streamlit exception banners, interacts with page controls, and saves PNG screenshots to
`results/screenshots/`.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "src" / "semantic_skill_explorer" / "app" / "streamlit_app.py"
SCREENSHOT_DIR = REPO_ROOT / "results" / "screenshots"
SYSTEM_CHROME_PATH = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

PAGES_TO_CAPTURE: list[tuple[str, str, str]] = [
    ("Semantic Space Explorer", "Semantic Space Explorer", "01_semantic_space.png"),
    ("Skill Evidence Graph", "Skill Evidence Knowledge Graph", "02_skill_graph.png"),
    ("Search & Question Answering", "Search & Grounded Question Answering", "03_search_qa.png"),
    ("Research Dashboard", "Research Dashboard", "04_research_dashboard.png"),
    ("Annotation Studio", "Annotation Studio", "05_annotation_studio.png"),
]


def _pick_port(preferred: int = 8511) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])


def _wait_for_health(port: int, timeout_seconds: float = 45.0) -> None:
    health_url = f"http://127.0.0.1:{port}/_stcore/health"
    deadline = time.time() + timeout_seconds
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Streamlit did not become healthy on port {port}: {last_err}")


def _wait_for_streamlit_idle(
    page: Page,
    expected_heading: str | None = None,
    timeout_ms: int = 45000,
) -> None:
    page.wait_for_selector('[data-testid="stSidebar"]', timeout=timeout_ms)
    # Give Streamlit a brief beat to mount its running status indicator after a click
    page.wait_for_timeout(600)
    if expected_heading:
        page.get_by_role("heading", name=expected_heading).first.wait_for(
            state="visible", timeout=timeout_ms
        )
    deadline = time.time() + (timeout_ms / 1000.0)
    while time.time() < deadline:
        running = page.locator('[data-testid="stStatusWidget"]').count()
        spinners = page.locator('[data-testid="stSpinner"]').count()
        skeletons = page.locator('[data-testid="stSkeleton"]').count()
        if running == 0 and spinners == 0 and skeletons == 0:
            # Verify briefly that a follow-up rerun did not start immediately
            page.wait_for_timeout(500)
            if (
                page.locator('[data-testid="stStatusWidget"]').count() == 0
                and page.locator('[data-testid="stSpinner"]').count() == 0
            ):
                return
        page.wait_for_timeout(300)
    page.wait_for_timeout(800)


def _assert_no_streamlit_exceptions(page: Page, page_label: str) -> None:
    exceptions = page.locator('[data-testid="stException"]')
    count = exceptions.count()
    if count > 0:
        detail = exceptions.first.inner_text()
        raise AssertionError(f"Streamlit exception banner detected on '{page_label}':\n{detail}")


def _launch_browser(pw: Any):
    launch_kwargs: dict[str, Any] = {"headless": True}
    if SYSTEM_CHROME_PATH.exists():
        launch_kwargs["executable_path"] = str(SYSTEM_CHROME_PATH)
    return pw.chromium.launch(**launch_kwargs)


def capture_all_screenshots(port: int | None = None, output_dir: Path | None = None) -> list[Path]:
    """Start headless Streamlit, capture all 5 pages cleanly, and verify zero UI exceptions."""
    target_port = port if port is not None else _pick_port(8511)
    out_dir = output_dir or SCREENSHOT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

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
        f"--server.port={target_port}",
        "--browser.gatherUsageStats=false",
    ]

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    saved_paths: list[Path] = []
    try:
        _wait_for_health(target_port, timeout_seconds=45.0)
        base_url = f"http://127.0.0.1:{target_port}"

        with sync_playwright() as pw:
            browser = _launch_browser(pw)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.goto(base_url, wait_until="domcontentloaded", timeout=45000)
            _wait_for_streamlit_idle(page)

            sidebar = page.locator('[data-testid="stSidebar"]')

            for nav_label, expected_heading, filename in PAGES_TO_CAPTURE:
                sidebar.get_by_text(nav_label, exact=True).click()
                _wait_for_streamlit_idle(page, expected_heading=expected_heading)
                _assert_no_streamlit_exceptions(page, nav_label)

                # Light page-specific interaction to verify live widgets respond cleanly
                if nav_label == "Semantic Space Explorer":
                    query_box = page.locator('input[placeholder*="Gestione conflitti"]')
                    if query_box.count() > 0:
                        query_box.first.fill("Leadership di team e problem solving analitico")
                        query_box.first.press("Enter")
                        _wait_for_streamlit_idle(page, expected_heading=expected_heading)
                        _assert_no_streamlit_exceptions(page, nav_label)
                elif nav_label == "Annotation Studio":
                    # Ensure Tab 1 loads cleanly and verify Tab 3 is reachable, then return to Tab 1 for screenshot
                    tab3 = page.get_by_role("tab", name="Tab 3 — Export, Import & Inter-Rater Agreement")
                    if tab3.count() > 0:
                        tab3.click()
                        _wait_for_streamlit_idle(page, expected_heading=expected_heading)
                        _assert_no_streamlit_exceptions(page, f"{nav_label} (Tab 3)")
                        page.get_by_role("tab", name="Tab 1 — Taxonomy Editor (Psychologist Workspace)").click()
                        _wait_for_streamlit_idle(page, expected_heading=expected_heading)

                dest = out_dir / filename
                page.screenshot(path=str(dest), full_page=True)
                saved_paths.append(dest)
                print(f"[OK] Captured {nav_label} -> {dest}")

            context.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    return saved_paths


def main() -> None:
    paths = capture_all_screenshots()
    print(f"Saved {len(paths)} screenshots in {SCREENSHOT_DIR}")


if __name__ == "__main__":
    main()

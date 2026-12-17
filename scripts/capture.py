"""Local browser smoke test. Uses only the offline report and a loopback server."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check_map(page: Page) -> None:
    """Verify data geometry, keyboard inspection, switching layouts and zoom."""
    points = page.locator(".canvas .node")
    assert points.count() and not page.locator('.canvas [transform*="NaN"]').count()
    assert not page.locator('.canvas [d*="NaN"]').count()
    inspector = page.locator(".txid b")
    center = inspector.inner_text()
    item = page.locator(".canvas .node:not(.root)").first
    if points.count() > 1:
        tx = item.get_attribute("data-id")
        item.focus()
        item.press("Enter")
        assert inspector.inner_text() == f"TX {tx}"
        assert page.locator(".st-key-report .heading").inner_text().endswith(center)
        page.locator('aside [data-act="back"]').click()
        assert inspector.inner_text() == center
    page.locator('[data-act="flow"]').click()
    assert not page.locator('.canvas [transform*="NaN"]').count()
    page.locator('[data-act="plus"]').click()
    assert page.locator(".pct").inner_text() == "%125"
    page.locator('[data-act="fit"]').click()
    assert page.locator(".pct").inner_text() == "%100"
    page.locator('[data-act="radial"]').click()
    page.mouse.move(1, 1)


def verify_target(page: Page) -> None:
    """The selected transaction, inspector and report must agree after a filter change."""
    identifier = page.locator(".txid b").inner_text().removeprefix("TX ")
    control = page.get_by_role("combobox", name="İşlem kimliği")
    assert control.input_value().split()[0] == identifier
    assert identifier in page.locator(".st-key-report .heading").inner_text()
    assert page.locator(".node.root").get_attribute("data-id") == identifier


def check_period(page: Page) -> None:
    # Choose a different populated period using the chart, not a hard-coded test ID.
    active = page.locator(".profile-heading span").inner_text()
    periods = page.locator(".metrics .danger rect[height]").evaluate_all(
        "rects => rects.filter(r => +r.getAttribute('height') > 0).map(r => r.textContent.split(' · ')[0])"
    )
    other = next((period for period in periods if period != active), None)
    if other:
        page.get_by_role("combobox", name="Test dönemi").click()
        page.get_by_role("option", name=other, exact=True).click()
        page.locator(".profile-heading span").filter(has_text=other).wait_for()
        verify_target(page)


def capture_explanation(page: Page, docs: Path, tx: int) -> None:
    selector = page.get_by_role("combobox", name="İşlem kimliği")
    selector.fill(str(tx))
    page.get_by_role("option").filter(has_text=str(tx)).click()
    page.locator(".txid b").filter(has_text=str(tx)).wait_for()
    page.get_by_text("Skoru açıkla", exact=True).click()
    page.get_by_text("Açıklamayı indir", exact=True).wait_for(timeout=150000)
    assert not page.locator('[data-testid="stException"]').count()
    with page.expect_download() as download:
        page.get_by_text("Açıklamayı indir", exact=True).click()
    data = json.loads(download.value.path().read_text(encoding="utf8"))
    assert data["transaction_id"] == tx and data["method"] == "GNNExplainer"
    assert len(data["features"]) == page.locator(".xai-table.features tbody tr").count()
    assert len(data["links"]) == page.locator(".xai-table.edges tbody tr").count()
    print("Explanation", tx, "features", len(data["features"]), "links", len(data["links"]))
    page.mouse.move(1, 1)
    page.evaluate("document.fonts.ready")
    page.locator(".workspace").evaluate("el => el.scrollIntoView({block: 'start'})")
    page.screenshot(path=docs / "network-explanation.png", animations="disabled")
    page.set_viewport_size({"width": 390, "height": 1250})
    section = page.locator(".st-key-explanation")
    section.scroll_into_view_if_needed()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    section.screenshot(path=docs / "network-explanation-mobile.png", animations="disabled")


def capture(url: str, explain: int | None = None) -> None:
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(
            viewport={"width": 1500, "height": 1520 if explain else 1400}, device_scale_factor=1
        )
        page.set_default_timeout(90000)
        page.goto(url, wait_until="domcontentloaded")
        page.locator(".canvas .node").first.wait_for(state="visible")
        page.locator(".st-key-report .heading").wait_for()
        check_map(page)
        verify_target(page)
        if explain is not None:
            capture_explanation(page, docs, explain)
            page.close()
            browser.close()
            return
        page.get_by_role("button", name="Taslak oluştur").click()
        page.get_by_text("Taslağı indir", exact=True).wait_for()
        assert not page.locator('[data-testid="stException"]').count()
        print("Network points", page.locator(".canvas .node").count())
        print("KPI", page.locator(".metrics").inner_text())
        page.mouse.move(1, 1)
        page.evaluate("document.fonts.ready")
        page.screenshot(path=docs / "network-review.png", animations="disabled")
        page.locator('[data-act="flow"]').click()
        page.mouse.move(1, 1)
        page.locator(".workspace").screenshot(path=docs / "network-flow.png", animations="disabled")
        check_period(page)
        page.set_viewport_size({"width": 390, "height": 1140})
        page.reload(wait_until="domcontentloaded")
        page.locator(".canvas .node").first.wait_for(state="visible")
        assert not page.locator('[data-testid="stException"]').count()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=docs / "network-mobile.png", animations="disabled")
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--explain", type=int, help="Capture an explanation for this flagged transaction")
    args = parser.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
        ],
        cwd=ROOT,
        env={**os.environ, "GEMINI_API_KEY": "", "OMP_NUM_THREADS": "2"},
    ) as server:
        try:
            for _ in range(120):
                try:
                    with urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.25)
            else:
                raise TimeoutError("Streamlit failed to start")
            capture(url, args.explain)
        finally:
            server.terminate()
            try:
                server.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()

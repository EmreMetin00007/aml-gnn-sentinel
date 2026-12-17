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


def capture_explanation(page: Page, docs: Path, tx: int) -> None:
    selector = page.get_by_role("combobox", name="İşlem kimliği")
    selector.fill(str(tx))
    page.get_by_role("option").filter(has_text=str(tx)).click()
    page.get_by_text(f"TX {tx}", exact=True).wait_for()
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
    page.screenshot(path=docs / "gnnexplainer.png", animations="disabled")
    page.set_viewport_size({"width": 390, "height": 1250})
    section = page.locator(".st-key-explanation")
    section.scroll_into_view_if_needed()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    section.screenshot(path=docs / "gnnexplainer-mobile.png", animations="disabled")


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
        page.locator(".js-plotly-plot .scatterlayer .point").first.wait_for(state="visible")
        if explain is not None:
            capture_explanation(page, docs, explain)
            page.close()
            browser.close()
            return
        page.get_by_role("button", name="AI Uyumluluk Raporu Oluştur").click()
        page.get_by_text("Taslağı indir", exact=True).wait_for()
        assert not page.locator('[data-testid="stException"]').count()
        print("Network points", page.locator(".js-plotly-plot .scatterlayer .point").count())
        print("KPI", page.locator(".metrics").inner_text())
        page.mouse.move(1, 1)
        page.evaluate("document.fonts.ready")
        page.screenshot(path=docs / "sentinel.png", animations="disabled")
        page.set_viewport_size({"width": 390, "height": 844})
        page.reload(wait_until="domcontentloaded")
        page.locator(".js-plotly-plot .scatterlayer .point").first.wait_for(state="visible")
        assert not page.locator('[data-testid="stException"]').count()
        print("Mobile page width", page.evaluate("document.documentElement.scrollWidth"))
        page.screenshot(path=docs / "mobile.png", animations="disabled")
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

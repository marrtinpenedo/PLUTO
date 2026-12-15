"""Capture real screenshots (and a short video) of the synthetic demo.

Starts `python main.py --demo`, drives it with Playwright and writes into docs/assets/.
Requires `pip install playwright` plus a Chromium build; set PLUTO_BROWSER_EXECUTABLE to
use an already installed one. Ollama is not started, so the assistant shows its
"unavailable" state. Run from the repository root.
"""

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
URL = "http://127.0.0.1:7860"


def wait_for_server(timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(URL, timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise TimeoutError("The demo did not start in time.")


def predict(page, example_index):
    page.click(f"#example_{example_index}")
    page.click("#btn_predict")
    page.wait_for_selector("text=Predicción del modelo", timeout=60000)
    page.wait_for_timeout(1500)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen([sys.executable, "main.py", "--demo"], cwd=ROOT)
    try:
        wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ.get("PLUTO_BROWSER_EXECUTABLE"))
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                record_video_dir=str(ASSETS / "_video"), record_video_size={"width": 1280, "height": 800},
            )
            page = context.new_page()
            page.goto(URL)
            page.wait_for_selector("#example_0", timeout=60000)
            page.wait_for_timeout(1000)

            predict(page, 0)
            page.screenshot(path=str(ASSETS / "demo-ok.png"))

            predict(page, 1)
            page.screenshot(path=str(ASSETS / "demo-nok.png"))

            page.fill("#chat_input textarea", "¿Qué contribuciones elevaron la puntuación NOK?")
            page.click("#btn_send")
            page.wait_for_selector("text=Ollama está desactivado", timeout=20000)
            page.locator("#chatbot").scroll_into_view_if_needed()
            page.wait_for_timeout(500)
            page.screenshot(path=str(ASSETS / "demo-assistant-unavailable.png"))

            video = page.video
            context.close()  # finalises the recording
            video.save_as(str(ASSETS / "demo-walkthrough.webm"))
            browser.close()
        for leftover in (ASSETS / "_video").glob("*"):
            leftover.unlink()
        (ASSETS / "_video").rmdir()
    finally:
        server.terminate()
        server.wait(timeout=20)


if __name__ == "__main__":
    main()

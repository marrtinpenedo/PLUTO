"""Record the synthetic PLUTO interface on loopback with Gradio's native dark theme."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
URL = "http://127.0.0.1:7860/"
OLLAMA_GENERATE = "http://127.0.0.1:11434/api/generate"
GRADIO_IFRAME_HELPER = (
    "https://cdnjs.cloudflare.com/ajax/libs/iframe-resizer/4.3.1/iframeResizer.contentWindow.min.js"
)
QUESTION = (
    "¿Qué variables han contribuido más a que el modelo clasifique esta pieza como NOK? "
    "Explica también qué significan los valores SHAP"
)

# Observe Gradio's completion events without changing the fetch result or the chat reply.
OBSERVE_QUEUE = """
window.plutoFinished = {};
const originalFetch = window.fetch;
window.fetch = async (...args) => {
    const response = await originalFetch(...args);
    if (new URL(response.url, location.href).pathname.endsWith("/queue/data")) {
        const reader = response.clone().body.getReader();
        const decoder = new TextDecoder();
        (async function observe() {
            let buffer = "";
            for (;;) {
                const {value, done} = await reader.read();
                if (done) return;
                buffer += decoder.decode(value, {stream: true});
                const lines = buffer.split("\\n");
                buffer = lines.pop();
                for (const line of lines) {
                    if (!line.startsWith("data:")) continue;
                    const event = JSON.parse(line.slice(5));
                    if (event.msg === "process_completed") {
                        window.plutoFinished[event.event_id] = event.success;
                    }
                }
            }
        })().catch(console.error);
    }
    return response;
};
"""


def wait_for_server(server):
    deadline = time.monotonic() + 120
    with requests.Session() as session:
        session.trust_env = False
        while time.monotonic() < deadline and server.poll() is None:
            try:
                response = session.get(URL, timeout=1, allow_redirects=False)
                if response.ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
    raise RuntimeError(f"PLUTO did not start on {URL}. Check the server output above.")


def warm_local_model(model):
    """Load the selected model before starting the screen recording."""
    print(f"Preloading local Ollama model {model}…", flush=True)
    if model.endswith(":cloud"):
        raise ValueError("Choose an installed local model.")
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            OLLAMA_GENERATE,
            json={"model": model, "stream": False, "keep_alive": "15m"},
            timeout=(3, None), allow_redirects=False,
        )
        if response.status_code != 200 or not response.json().get("done"):
            raise RuntimeError("Ollama did not confirm preloading the local model.")


def capture_prediction(page, stage, index, label, hold):
    page.locator(f"#example_{index}").click()
    page.wait_for_timeout(1200 if hold else 150)
    page.locator("#btn_predict").click()
    banner = page.get_by_role("heading", name=f"PIEZA {label}", exact=True)
    expect(banner).to_be_visible(timeout=60000)
    expect(page.locator("#shap-table")).to_contain_text("SHAP Neto")
    page.wait_for_timeout(5000 if hold else 400)
    page.screenshot(path=str(stage / f"demo-{label.lower()}.png"), animations="disabled")
    print(page.locator(f".{label.lower()}-banner").inner_text(), flush=True)


def capture_chat(page, stage):
    page.locator("#assistant-heading").evaluate("el => el.scrollIntoView({block:'start', behavior:'smooth'})")
    page.wait_for_timeout(2200)
    page.locator("#chat_input textarea").fill(QUESTION)
    page.wait_for_timeout(2300)
    print("Waiting for Ollama to finish the real answer…", flush=True)
    with page.expect_response(
        lambda response: urlsplit(response.url).path.endswith("/queue/join"),
    ) as join:
        page.locator("#btn_send").click()
    event_id = join.value.json()["event_id"]
    result = page.wait_for_function(
        "id => id in window.plutoFinished ? {ok: window.plutoFinished[id]} : null",
        arg=event_id, timeout=0,
    ).json_value()
    if not result["ok"]:
        raise RuntimeError("The Gradio chat request failed.")

    assistant = page.locator('#chatbot [data-testid="bot"]').last
    expect(assistant).not_to_be_empty()
    reply = assistant.inner_text().strip()
    if not reply or any(message in reply for message in (
        "Ollama no", "Ollama está desactivado", "no está instalado", "quedó incompleta",
        "Ollama superó", "No hay una predicción activa",
    )):
        raise RuntimeError(f"Ollama did not complete local inference: {reply}")
    expect(page.locator("#assistant-heading")).to_contain_text("demo sintética")
    page.wait_for_timeout(13500)
    page.locator("#assistant-panel").screenshot(
        path=str(stage / "demo-assistant.png"), animations="disabled",
    )
    print(f"\n{QUESTION}\n\n{reply}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ollama-model", help="Installed local model for the full recording.")
    mode.add_argument("--predictions-only", action="store_true", help="Capture only the real OK and NOK screens.")
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    command = [sys.executable, "-u", str(ROOT / "main.py"), "--demo"]
    server_env = os.environ.copy()
    if args.ollama_model:
        command.extend(["--ollama-model", args.ollama_model])
        server_env["PLUTO_OLLAMA_CAPTURE"] = "1"
        warm_local_model(args.ollama_model)

    with tempfile.TemporaryDirectory(prefix="pluto-capture-", dir=args.output_dir) as work:
        stage = Path(work)
        server = subprocess.Popen(command, cwd=ROOT, env=server_env)
        try:
            wait_for_server(server)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    executable_path=os.environ.get("PLUTO_BROWSER_EXECUTABLE"),
                    args=[
                        "--no-proxy-server",
                        "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                    ],
                )
                video_options = {}
                if args.ollama_model:
                    video_options = {
                        "record_video_dir": str(stage / "video"),
                        "record_video_size": {"width": 1920, "height": 1080},
                    }
                context = browser.new_context(
                    viewport={"width": 1920, "height": 1080},
                    color_scheme="dark", device_scale_factor=1, **video_options,
                )
                try:
                    context.add_init_script(OBSERVE_QUEUE)
                    # Gradio includes this script for embedded apps. PLUTO runs at the top level.
                    context.route(GRADIO_IFRAME_HELPER, lambda route: route.abort())
                    page = context.new_page()
                    external_requests = []

                    def check_request(request):
                        address = urlsplit(request.url)
                        if (
                            address.scheme in {"http", "https"}
                            and address.netloc != "127.0.0.1:7860"
                            and request.url != GRADIO_IFRAME_HELPER
                        ):
                            external_requests.append(request.url)

                    page.on("request", check_request)
                    page.on("pageerror", lambda error: print(f"Browser: {error}", file=sys.stderr))
                    page.goto(f"{URL}?__theme=dark", wait_until="commit", timeout=90000)
                    expect(page.locator("#example_0")).to_be_visible(timeout=90000)
                    page.wait_for_function("document.querySelector('.dark') !== null")
                    if args.ollama_model:
                        expect(page.locator("#pluto-header")).to_contain_text("Disponible")
                        expect(page.locator("#pluto-header")).to_contain_text(args.ollama_model)
                        page.wait_for_timeout(2500)

                    capture_prediction(page, stage, 0, "OK", args.ollama_model)
                    capture_prediction(page, stage, 1, "NOK", args.ollama_model)
                    if external_requests:
                        raise RuntimeError(f"Unexpected browser requests: {sorted(set(external_requests))}")
                    for label in ("ok", "nok"):
                        name = f"demo-{label}.png"
                        (stage / name).replace(args.output_dir / name)
                    if args.ollama_model:
                        capture_chat(page, stage)
                    if external_requests:
                        raise RuntimeError(f"Unexpected browser requests: {sorted(set(external_requests))}")
                    video = page.video
                finally:
                    context.close()
                if video:
                    video.save_as(str(stage / "demo-walkthrough.webm"))
                browser.close()

            for asset in stage.iterdir():
                if asset.is_file():
                    asset.replace(args.output_dir / asset.name)
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()

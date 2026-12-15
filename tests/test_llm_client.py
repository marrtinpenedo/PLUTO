"""Ollama integration: prompt context, graceful degradation and streaming (mock server)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from utils import llm_client
from utils.llm_client import OllamaStatus, build_prompt, check_ollama, stream_response


def test_prompt_carries_the_classifier_threshold():
    top_k = [("signal_a", 1.2, 0.31), ("signal_b", -0.4, -0.12)]
    prompt = json.loads(build_prompt("NOK", 0.52, 0.4606, top_k, "¿Por qué?", demo=True))
    assert prompt["umbral_nok_inclusivo"] == pytest.approx(0.4606)
    assert prompt["probabilidad_nok"] == pytest.approx(0.52)
    assert prompt["prediccion"] == "NOK"
    assert "sintéticos" in prompt["modo"]
    assert [c["variable"] for c in prompt["contribuciones_shap_seleccionadas"]] == ["signal_a", "signal_b"]


def test_system_prompt_does_not_claim_physical_causes():
    assert "no mide causalidad física" in llm_client.SYSTEM_PROMPT
    assert "No inventes" in llm_client.SYSTEM_PROMPT


def _serve(handler_cls):
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def unused_port_url(monkeypatch):
    """Point the client at a closed local port: Ollama 'not installed'."""
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = server.server_address[1]
    server.server_close()
    monkeypatch.setattr(llm_client, "OLLAMA_BASE_URL", f"http://127.0.0.1:{port}")


def test_missing_ollama_is_reported_without_exceptions(unused_port_url):
    status, message = check_ollama("any-model")
    assert status == OllamaStatus.SERVER_DOWN
    assert "Puedes seguir usando las predicciones y SHAP" in message
    chunks = list(stream_response("{}", "any-model"))
    assert chunks and "no está disponible" in chunks[-1]


class FakeOllama(BaseHTTPRequestHandler):
    """Local test double; its text is NOT produced by a language model."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"models": [{"name": "fake:latest"}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        for piece, done in (("Hola ", False), ("mundo", False), ("", True)):
            self.wfile.write(json.dumps({"response": piece, "done": done}).encode() + b"\n")


def test_streaming_against_mock_server(monkeypatch):
    server = _serve(FakeOllama)
    monkeypatch.setattr(llm_client, "OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    try:
        assert check_ollama("fake")[0] == OllamaStatus.SERVER_UP
        assert check_ollama("other")[0] == OllamaStatus.MODEL_MISSING
        assert list(stream_response("{}", "fake"))[-1] == "Hola mundo"
    finally:
        server.shutdown()


def test_cloud_models_are_refused():
    assert check_ollama("something:cloud")[0] == OllamaStatus.MODEL_MISSING

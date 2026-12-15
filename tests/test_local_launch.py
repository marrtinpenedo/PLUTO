"""Local-only launch: loopback, no Gradio share link, no non-loopback network activity."""

import socket

import main
from app.ui import build_app
from utils.demo import pick_examples


def test_launch_defaults_are_local(monkeypatch):
    captured = {}

    class FakeApp:
        def launch(self, **kwargs):
            captured.update(kwargs)

    main.launch_local(FakeApp())
    assert captured["server_name"] == "127.0.0.1"
    assert captured["share"] is False


def test_app_serves_locally_without_external_connections(demo_engine, monkeypatch):
    from gradio_client import Client

    attempts = []
    real_connect, real_getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def is_local(host):
        return host in ("127.0.0.1", "::1", "localhost") or host is None

    def connect(self, address):
        if isinstance(address, tuple) and not is_local(address[0]):
            attempts.append(("connect", address[0]))
        return real_connect(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if not is_local(host):
            attempts.append(("dns", host))
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)

    app = build_app(demo_engine, demo=True, examples=pick_examples(demo_engine))
    _, url, share_url = app.launch(
        server_name="127.0.0.1", server_port=None, share=False,
        prevent_thread_lock=True, quiet=True,
    )
    try:
        assert share_url is None
        assert url.startswith("http://127.0.0.1:")
        # Sending the fictional example through the real HTTP API exercises the whole stack.
        client = Client(url, verbose=False)
        result = client.predict(0.0, 0.0, 0.0, 0.0, "group_a", api_name="/predict_sample")
        assert "PIEZA" in result[1]
        assert "Variable" in result[3]["headers"]
    finally:
        app.close()
    assert attempts == [], attempts

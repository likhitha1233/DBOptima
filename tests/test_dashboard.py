"""Dashboard AppTest: runs the Streamlit script against a local API server."""

import socket
import threading
import time
from pathlib import Path

import pytest
import requests
import uvicorn
from streamlit.testing.v1 import AppTest

from app.main import app

from .conftest import TEST_KEY

APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "dashboard" / "app.py"


@pytest.fixture(scope="module")
def api_url():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started and time.time() < deadline:
        time.sleep(0.1)
    assert server.started, "local API server did not start"
    try:
        yield f"http://127.0.0.1:{port}/api/v1"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_dashboard_runs_against_api_and_sends_key(api_url, monkeypatch):
    calls = []
    real_get = requests.get

    def recording_get(url, headers=None, **kwargs):
        calls.append((url, dict(headers or {})))
        return real_get(url, headers=headers, **kwargs)

    monkeypatch.setattr(requests, "get", recording_get)
    monkeypatch.setenv("DBOPTIMA_API_URL", api_url)
    monkeypatch.setenv("DBOPTIMA_API_KEY", TEST_KEY)

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("SYNTHETIC DEMO DATA" in text for text in warnings)
    successes = [s.value for s in at.success]
    assert any("API online" in text for text in successes)

    metrics_labels = [m.label for m in at.metric]
    assert "Queries/sec" in metrics_labels
    assert "Predicted CPU" in metrics_labels

    key_inputs = [item.value for item in at.sidebar.text_input]
    assert TEST_KEY in key_inputs

    auth_headers = [headers.get("Authorization") for _, headers in calls]
    assert f"Bearer {TEST_KEY}" in auth_headers
    metrics_calls = [headers for url, headers in calls if url.endswith("/metrics")]
    assert metrics_calls and metrics_calls[0].get("Authorization") == f"Bearer {TEST_KEY}"


def test_dashboard_shows_error_with_wrong_key(api_url, monkeypatch):
    monkeypatch.setenv("DBOPTIMA_API_URL", api_url)
    monkeypatch.setenv("DBOPTIMA_API_KEY", "wrong-key")

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("No data from backend API" in text for text in errors)


def test_dashboard_handles_unreachable_api(monkeypatch):
    monkeypatch.setenv("DBOPTIMA_API_URL", "http://127.0.0.1:1/api/v1")
    monkeypatch.setenv("DBOPTIMA_API_KEY", TEST_KEY)

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("not reachable" in text for text in errors)

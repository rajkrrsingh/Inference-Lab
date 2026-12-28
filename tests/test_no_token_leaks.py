"""The headline security guarantee: Modal credentials never reach logs, stdout or bodies."""

import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from inference_lab.app import create_app
from inference_lab.config import Settings
from inference_lab.gpu.engines import BASE_MODEL
from inference_lab.gpu.manager import GpuManager
from inference_lab.logging import configure_logging
from tests.fakes import FakeLauncher
from tests.sse_helpers import text_response, tool_call_response

TOKEN_ID = "ak-LEAKHUNT1234567"
TOKEN_SECRET = "as-LEAKHUNTSECRET9876"
HEADERS = {"X-Modal-Token-Id": TOKEN_ID, "X-Modal-Token-Secret": TOKEN_SECRET}
TUNNEL = "https://leak-hunt--8000.modal.host"
SRC = Path(__file__).parent.parent / "src"


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:], root.level = handlers, level


def test_full_session_never_exposes_modal_credentials(
    capsys: pytest.CaptureFixture[str],
    respx_mock: respx.MockRouter,
    restore_logging: None,
) -> None:
    configure_logging("DEBUG")  # worst case: verbose logs from every library
    launcher = FakeLauncher()
    launcher.tunnel_url = TUNNEL
    manager = GpuManager(launcher, httpx.AsyncClient(), start_grace=0.05)
    respx_mock.get(f"{TUNNEL}/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": BASE_MODEL}]})
    )
    chat_route = respx_mock.post(f"{TUNNEL}/v1/chat/completions")
    chat_route.side_effect = [
        tool_call_response("lookup_order", ['{"order_id": "ORD-1001"}']),
        text_response("Shipped."),
    ]

    seen: list[Any] = []
    with TestClient(create_app(Settings(), gpu_manager=manager)) as client:
        config = {"engine": "vllm", "model": BASE_MODEL, "gpu": "T4"}
        start = client.post("/api/gpu/start", json=config, headers=HEADERS)
        seen.append(start)
        # a rejected launch config must not echo credentials either
        seen.append(
            client.post("/api/gpu/start", json={**config, "gpu": TOKEN_SECRET}, headers=HEADERS)
        )
        key = start.json()["sandbox_key"]
        full = {**HEADERS, "X-Sandbox-Key": key}
        seen.append(
            client.get("/api/gpu/status?launch_id=" + start.json()["launch_id"], headers=full)
        )
        body: dict[str, Any] = {
            "model": BASE_MODEL,
            "sandbox_id": start.json()["sandbox_id"],
            "messages": [{"role": "user", "content": "Where is ORD-1001?"}],
        }
        seen.append(client.post("/api/chat", json=body, headers=full))
        # failure paths
        seen.append(client.post("/api/chat", json={**body, "model": "x"}, headers=full))
        seen.append(client.post("/api/chat", json=body, headers={"X-Modal-Token-Id": "short"}))
        seen.append(client.get(f"/api/gpu/status?token={TOKEN_SECRET}", headers=full))
        seen.append(
            client.post(
                "/api/gpu/stop", json={"launch_id": start.json()["launch_id"]}, headers=HEADERS
            )
        )

    assert [r.status_code for r in seen[:4]] == [200, 422, 200, 200]
    output = capsys.readouterr()
    # The TestClient's own httpx2 logger prints the URLs *it* requests (including the
    # deliberately bad ?token=... one). That is client-side noise, not server output.
    server_lines = [
        line
        for line in (output.out + output.err).splitlines()
        if "HTTP Request: " not in line or "testserver" not in line
    ]
    haystack = "\n".join(server_lines)
    assert "/api/chat" in haystack  # sanity: the access log really was captured
    for secret in (TOKEN_ID, TOKEN_SECRET, key):
        assert secret not in haystack, "credential reached stdout/stderr"
        for response in seen:
            if secret == key and response is seen[0]:
                continue  # the sandbox key is handed to its owner exactly once, by design
            assert secret not in response.text
            assert secret not in str(response.headers)


def test_secrets_in_unexpected_exception_text_stay_out_of_logs_and_responses(
    caplog: pytest.LogCaptureFixture,
) -> None:
    launcher = FakeLauncher()
    launcher.create_error = RuntimeError(f"SDK blew up with {TOKEN_SECRET}")
    manager = GpuManager(launcher, httpx.AsyncClient(), start_grace=0.5)
    with (
        caplog.at_level(logging.DEBUG),
        TestClient(create_app(Settings(), gpu_manager=manager)) as c,
    ):
        response = c.post("/api/gpu/start", headers=HEADERS)
    assert TOKEN_SECRET not in caplog.text
    assert TOKEN_SECRET not in response.text
    assert "RuntimeError" in caplog.text


def test_source_tree_has_no_hardcoded_or_env_based_modal_tokens() -> None:
    pattern = re.compile(r"\b(ak|as)-[A-Za-z0-9]{16,}")
    for path in SRC.rglob("*"):
        if path.suffix in {".py", ".js", ".html", ".css"}:
            text = path.read_text()
            assert "MODAL_TOKEN" not in text, path
            assert not pattern.search(text), path
    for name in ("Procfile", ".gitignore"):
        assert "MODAL_TOKEN" not in (SRC.parent / name).read_text()

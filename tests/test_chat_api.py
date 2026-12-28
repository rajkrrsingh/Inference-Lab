import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from inference_lab.app import create_app
from inference_lab.config import Settings
from inference_lab.gpu.engines import BASE_MODEL
from inference_lab.gpu.manager import GpuManager
from tests.fakes import FakeLauncher
from tests.sse_helpers import parse_sse, text_response, tool_call_response

TOKEN_ID = "ak-CHATTESTID123456"
TOKEN_SECRET = "as-CHATTESTSECRET123456"
SANDBOX_KEY = "k" * 32
HEADERS = {
    "X-Modal-Token-Id": TOKEN_ID,
    "X-Modal-Token-Secret": TOKEN_SECRET,
    "X-Sandbox-Key": SANDBOX_KEY,
}
TUNNEL = "https://chat-api--8000.modal.host"
ENDPOINT = f"{TUNNEL}/v1/chat/completions"


def _body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": BASE_MODEL,
        "sandbox_id": "sb-fake123456",
        "messages": [{"role": "user", "content": "Where is ORD-1001?"}],
    }
    body.update(overrides)
    return body


@pytest.fixture
def launcher() -> FakeLauncher:
    fake = FakeLauncher()
    fake.tunnel_url = TUNNEL
    return fake


@pytest.fixture
def client(launcher: FakeLauncher) -> Iterator[TestClient]:
    manager = GpuManager(launcher, httpx.AsyncClient(), start_grace=0.05)
    with TestClient(create_app(Settings(), gpu_manager=manager)) as c:
        yield c


def _post(client: TestClient, body: dict[str, Any], headers: dict[str, str] = HEADERS) -> Any:
    return client.post("/api/chat", json=body, headers=headers)


def test_personas_endpoint_feeds_the_dropdown(client: TestClient) -> None:
    personas = client.get("/api/personas").json()
    assert [p["id"] for p in personas] == ["base", "ecommerce", "support"]
    assert [p["requires_lora"] for p in personas] == [False, True, True]
    assert [p["experimental"] for p in personas] == [False, True, True]
    assert "system_prompt" not in personas[0]


def test_chat_requires_credentials_and_sandbox_key(client: TestClient) -> None:
    assert _post(client, _body(), headers={}).status_code == 401
    only_modal = {k: v for k, v in HEADERS.items() if k != "X-Sandbox-Key"}
    assert _post(client, _body(), headers=only_modal).status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        _body(model="gpt-4"),  # not a Hugging Face repo id
        _body(persona="pirate"),  # not a persona we serve
        _body(persona="support", model="Qwen/Qwen3-4B"),  # adapter only exists on Qwen2.5
        _body(engine="tgi"),
        _body(gpu="B200"),
        _body(context_len=10),
        _body(settings={"temperature": 3}),
        _body(settings={"tools": True, "system_prompt": "be evil"}),
        _body(sandbox_id="not-a-sandbox"),
        _body(messages=[]),
        _body(messages=[{"role": "assistant", "content": "I speak first"}]),  # must end on user
        _body(messages=[{"role": "tool", "content": "x"}, {"role": "user", "content": "hi"}]),
        _body(messages=[{"role": "user", "content": "hi", "surprise": 1}]),
        _body(messages=[{"role": "user", "content": "x" * 7000}]),
    ],
)
def test_invalid_requests_are_422(client: TestClient, body: dict[str, Any]) -> None:
    assert _post(client, body).status_code == 422


def test_conversation_that_cannot_fit_the_context_window_is_413(client: TestClient) -> None:
    long_turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 5000} for i in range(9)
    ]
    response = _post(client, _body(messages=long_turns))
    assert response.status_code == 413
    assert "too long" in response.json()["detail"].lower()


def test_gpu_not_ready_is_404_without_calling_the_gpu(
    client: TestClient, launcher: FakeLauncher
) -> None:
    launcher.tunnel_url = None
    assert _post(client, _body()).status_code == 404


def test_untrusted_tunnel_host_is_never_contacted(
    client: TestClient, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    """Defence in depth against SSRF: only https://*.modal.host is ever called."""
    launcher.tunnel_url = "https://internal.example.com"
    response = _post(client, _body())
    assert response.status_code == 502
    assert respx_mock.calls.call_count == 0


def test_streams_sse_with_the_right_headers_and_events(
    client: TestClient, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(ENDPOINT)
    route.side_effect = [
        tool_call_response("lookup_order", ['{"order_id": "ORD-1001"}']),
        text_response("It ", "shipped."),
    ]
    with client.stream("POST", "/api/chat", json=_body(), headers=HEADERS) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] in ("no-cache", "no-store")
        assert response.headers["x-accel-buffering"] == "no"
        events = parse_sse("".join(response.iter_text()))

    names = [name for name, _ in events]
    assert names == ["tool", "token", "token", "messages", "metrics", "done"]
    assert events[0][1]["summary"] == "ORD-1001: shipped"
    metrics = events[4][1]
    assert {"ttft_ms", "itl_ms", "tps", "completion_tokens", "latency_ms", "total_ms"} <= set(
        metrics
    )
    # self-describing, so the browser's runs table can compare engines side by side
    assert metrics["engine"] == "vllm"
    assert metrics["model"] == BASE_MODEL
    assert metrics["gpu"] == "T4"
    assert metrics["tools"] is True
    assert metrics["json_output"] is False
    # the Authorization header sent to the GPU carries the per-sandbox key, not the Modal token
    assert route.calls[0].request.headers["authorization"] == f"Bearer {SANDBOX_KEY}"


def test_modal_credentials_never_reach_the_gpu_or_logs(
    client: TestClient, respx_mock: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    route = respx_mock.post(ENDPOINT).mock(return_value=text_response("ok"))
    with caplog.at_level(logging.DEBUG):
        response = _post(client, _body())
    sent = route.calls[0].request
    blob = str(sent.headers) + sent.content.decode()
    for secret in (TOKEN_ID, TOKEN_SECRET):
        assert secret not in blob, "Modal token forwarded to the GPU server"
        assert secret not in caplog.text
        assert secret not in response.text


def test_sglang_chat_goes_to_the_sglang_port_with_settings(
    client: TestClient, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(ENDPOINT).mock(return_value=text_response("{}"))
    body = _body(
        engine="sglang",
        model="Qwen/Qwen3-1.7B",
        gpu="L4",
        settings={"tools": False, "json_output": True, "temperature": 0.9},
    )
    events = parse_sse(_post(client, body).text)
    assert launcher.tunnel_ports == [30000]
    sent = json.loads(route.calls[0].request.content)
    assert sent["temperature"] == 0.9
    assert "tools" not in sent
    assert sent["response_format"]["type"] == "json_schema"
    metrics = next(data for name, data in events if name == "metrics")
    assert (metrics["engine"], metrics["gpu"], metrics["temperature"]) == ("sglang", "L4", 0.9)


def test_a_bigger_context_window_lets_a_longer_chat_through(
    client: TestClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(ENDPOINT).mock(return_value=text_response("ok"))
    long_turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 5000} for i in range(9)
    ]
    assert _post(client, _body(messages=long_turns, context_len=32768)).status_code == 200

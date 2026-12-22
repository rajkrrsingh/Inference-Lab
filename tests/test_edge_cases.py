"""Edge cases that earlier stages left uncovered: busy server, purge, SSRF, bad probes."""

import json
from collections.abc import AsyncIterator
from typing import Any, cast

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from pydantic import ValidationError

from inference_lab.app import create_app
from inference_lab.chat.personas import PERSONAS
from inference_lab.chat.schemas import ChatMessage
from inference_lab.chat.stream import run_chat
from inference_lab.config import Settings
from inference_lab.gpu import manager as manager_module
from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.errors import GpuBusyError, GpuError, GpuNotFound
from inference_lab.gpu.manager import GpuManager, LaunchState, validate_tunnel_url
from inference_lab.gpu.vllm_cmd import BASE_MODEL
from inference_lab.tools.builtin import default_registry
from tests.fakes import FakeLauncher
from tests.sse_helpers import sse_response, text_response, tool_call_response

CREDS = ModalCredentials("ak-EDGECASEID123", "as-EDGECASESECRET1")
TUNNEL = "https://edge--8000.modal.host"
HEADERS = {"X-Modal-Token-Id": CREDS.token_id, "X-Modal-Token-Secret": CREDS.token_secret}


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


# -- SSRF guard -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://abc--8000.modal.host",  # not https
        "https://evil.example.com",
        "https://modal.host.evil.com",  # suffix trick
        "https://evilmodal.host",  # missing dot boundary
        "https://abc.modal.host@evil.com",  # userinfo trick: real host is evil.com
        "ftp://abc.modal.host",
        "",
    ],
)
def test_untrusted_tunnel_urls_are_rejected(url: str) -> None:
    with pytest.raises(GpuError):
        validate_tunnel_url(url)


def test_modal_tunnel_urls_are_accepted() -> None:
    validate_tunnel_url("https://someone-inference-lab--8000.modal.host")


async def test_status_rejects_a_bad_tunnel_url_from_the_sdk(http: httpx.AsyncClient) -> None:
    launcher = FakeLauncher()
    launcher.tunnel_url = "https://169.254.169.254"
    manager = GpuManager(launcher, http, start_grace=0.05)
    started = await manager.start(CREDS)
    with pytest.raises(GpuError):
        await manager.status(CREDS, "k" * 32, started.launch_id, None)


async def test_tunnel_url_for_unready_sandbox_is_not_found(http: httpx.AsyncClient) -> None:
    manager = GpuManager(FakeLauncher(), http, start_grace=0.05)
    with pytest.raises(GpuNotFound):
        await manager.tunnel_url(CREDS, "sb-nothing1234")


# -- manager housekeeping --------------------------------------------------------------------


async def test_server_busy_when_too_many_launches(http: httpx.AsyncClient) -> None:
    manager = GpuManager(FakeLauncher(), http, start_grace=0.05, max_launches=1)
    await manager.start(CREDS)
    with pytest.raises(GpuBusyError):
        await manager.start(CREDS)


async def test_stale_launch_records_are_purged(
    http: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = GpuManager(FakeLauncher(), http, start_grace=0.05)
    first = await manager.start(CREDS)
    monkeypatch.setattr(manager_module, "RECORD_TTL_SECONDS", -1)  # everything is "old"
    await manager.start(CREDS)  # triggers the purge
    with pytest.raises(GpuNotFound):
        await manager.status(CREDS, "k" * 32, first.launch_id, None)


async def test_status_reports_a_failed_launch(http: httpx.AsyncClient) -> None:
    launcher = FakeLauncher()
    launcher.create_error = GpuError("Modal is having a bad day.")
    manager = GpuManager(launcher, http, start_grace=0.2)
    started = await manager.start(CREDS)
    status = await manager.status(CREDS, "k" * 32, started.launch_id, None)
    assert status.state is LaunchState.FAILED
    assert status.error == "Modal is having a bad day."


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"unexpected": True}),
    ],
)
async def test_unusable_models_responses_mean_still_starting(
    http: httpx.AsyncClient, respx_mock: respx.MockRouter, response: httpx.Response
) -> None:
    launcher = FakeLauncher()
    launcher.tunnel_url = TUNNEL
    manager = GpuManager(launcher, http, start_grace=0.05)
    respx_mock.get(f"{TUNNEL}/v1/models").mock(return_value=response)
    started = await manager.start(CREDS)
    status = await manager.status(CREDS, started.sandbox_key, started.launch_id, None)
    assert status.state is LaunchState.STARTING


def test_api_maps_busy_server_to_503() -> None:
    manager = GpuManager(FakeLauncher(), httpx.AsyncClient(), start_grace=0.05, max_launches=1)
    with TestClient(create_app(Settings(), gpu_manager=manager)) as client:
        assert client.post("/api/gpu/start", headers=HEADERS).status_code == 200
        assert client.post("/api/gpu/start", headers=HEADERS).status_code == 503


# -- message validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user"},  # no content
        {"role": "assistant"},  # neither content nor tool_calls
        {"role": "tool", "content": "x"},  # no tool_call_id
        {"role": "tool", "tool_call_id": "c1"},  # no content
        {
            "role": "user",
            "content": "hi",
            "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}],
        },
    ],
)
def test_malformed_messages_are_rejected(message: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ChatMessage.model_validate(message)


def test_assistant_message_with_only_tool_calls_is_valid() -> None:
    msg = ChatMessage.model_validate(
        {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "function": {"name": "lookup_order", "arguments": "{}"}}],
        }
    )
    assert msg.tool_calls is not None


# -- stream error paths ----------------------------------------------------------------------


@pytest.fixture
def chat_url() -> str:
    return "https://stream-edge--8000.modal.host"


@pytest.fixture
def sdk_client(chat_url: str) -> AsyncOpenAI:
    http = httpx.AsyncClient()
    return AsyncOpenAI(
        base_url=f"{chat_url}/v1", api_key="k" * 32, http_client=cast(Any, http), max_retries=0
    )


async def _collect(client: AsyncOpenAI) -> list[Any]:
    return [
        e
        async for e in run_chat(
            client=client,
            persona=PERSONAS[BASE_MODEL],
            history=[{"role": "user", "content": "hi"}],
            registry=default_registry(),
        )
    ]


async def test_upstream_400_means_conversation_too_long(
    sdk_client: AsyncOpenAI, chat_url: str, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{chat_url}/v1/chat/completions").mock(
        return_value=httpx.Response(400, json={"error": {"message": "SENSITIVE context detail"}})
    )
    events = await _collect(sdk_client)
    assert events[0].data["code"] == "bad_request"
    assert "SENSITIVE" not in json.dumps(events[0].data)


async def test_error_frame_inside_a_stream_is_reported_generically(
    sdk_client: AsyncOpenAI, chat_url: str, respx_mock: respx.MockRouter
) -> None:
    frame = {"error": {"message": "SENSITIVE mid-stream detail", "type": "server_error"}}
    respx_mock.post(f"{chat_url}/v1/chat/completions").mock(return_value=sse_response([frame]))
    events = await _collect(sdk_client)
    assert [e.event for e in events] == ["error", "done"]
    assert events[0].data["code"] == "gpu_error"
    assert "SENSITIVE" not in json.dumps(events[0].data)


async def test_unexpected_exception_is_internal_error_without_its_text() -> None:
    class Boom:
        class chat:
            class completions:
                @staticmethod
                async def create(**_: Any) -> None:
                    raise RuntimeError("SENSITIVE internal detail")

    events = await _collect(cast(AsyncOpenAI, Boom()))
    assert events[0].data["code"] == "internal_error"
    assert "SENSITIVE" not in json.dumps(events[0].data)
    assert events[-1].event == "done"


async def test_missing_tool_call_id_is_generated_and_threaded_through(
    sdk_client: AsyncOpenAI, chat_url: str, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(f"{chat_url}/v1/chat/completions")
    route.side_effect = [
        tool_call_response("lookup_order", ['{"order_id": "ORD-1001"}'], call_id=""),
        text_response("ok"),
    ]
    await _collect(sdk_client)
    second = json.loads(route.calls[1].request.content)["messages"]
    generated = second[-2]["tool_calls"][0]["id"]
    assert generated.startswith("call_")
    assert second[-1]["tool_call_id"] == generated

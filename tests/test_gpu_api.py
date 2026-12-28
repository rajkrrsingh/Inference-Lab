import logging
from collections.abc import Iterator

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from inference_lab.app import create_app
from inference_lab.config import Settings
from inference_lab.gpu.errors import GpuAuthError
from inference_lab.gpu.manager import GpuManager
from tests.fakes import FakeLauncher

TOKEN_ID = "ak-APITESTID123456"
TOKEN_SECRET = "as-APITESTSECRET123456"
CREDS = {"X-Modal-Token-Id": TOKEN_ID, "X-Modal-Token-Secret": TOKEN_SECRET}
TUNNEL = "https://api-test--8000.modal.host"


@pytest.fixture
def launcher() -> FakeLauncher:
    return FakeLauncher()


@pytest.fixture
def client(launcher: FakeLauncher) -> Iterator[TestClient]:
    manager = GpuManager(launcher, httpx.AsyncClient(), start_grace=0.05)
    with TestClient(create_app(Settings(), gpu_manager=manager)) as c:
        yield c


def _start(client: TestClient) -> dict[str, str]:
    response = client.post("/api/gpu/start", headers=CREDS)
    assert response.status_code == 200, response.text
    body: dict[str, str] = response.json()
    return body


def test_start_requires_credential_headers(client: TestClient) -> None:
    response = client.post("/api/gpu/start")
    assert response.status_code == 401
    assert client.post("/api/gpu/start", headers={"X-Modal-Token-Id": TOKEN_ID}).status_code == 401


def test_start_rejects_malformed_credentials_without_echoing_them(client: TestClient) -> None:
    bad = {"X-Modal-Token-Id": "ak-has space", "X-Modal-Token-Secret": TOKEN_SECRET}
    response = client.post("/api/gpu/start", headers=bad)
    assert response.status_code == 401
    assert "has space" not in response.text


def test_start_returns_ids_and_sandbox_key(client: TestClient) -> None:
    body = _start(client)
    assert body["state"] == "starting"
    assert body["sandbox_id"] == "sb-fake123456"
    assert body["launch_id"]
    assert len(body["sandbox_key"]) >= 32


def test_start_with_wrong_credentials_is_401(client: TestClient, launcher: FakeLauncher) -> None:
    launcher.create_error = GpuAuthError("Modal rejected these credentials.")
    response = client.post("/api/gpu/start", headers=CREDS)
    assert response.status_code == 401


def test_status_ready(
    client: TestClient, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    launcher.tunnel_url = TUNNEL
    respx_mock.get(f"{TUNNEL}/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "ecommerce"}]})
    )
    started = _start(client)
    response = client.get(
        "/api/gpu/status",
        params={"launch_id": started["launch_id"]},
        headers={**CREDS, "X-Sandbox-Key": started["sandbox_key"]},
    )
    assert response.status_code == 200
    assert response.json()["state"] == "ready"
    assert response.json()["models"] == ["ecommerce"]


def test_status_needs_the_sandbox_key_header(client: TestClient) -> None:
    started = _start(client)
    response = client.get(
        "/api/gpu/status", params={"launch_id": started["launch_id"]}, headers=CREDS
    )
    assert response.status_code == 401


def test_status_unknown_launch_is_404(client: TestClient) -> None:
    response = client.get(
        "/api/gpu/status",
        params={"launch_id": "does-not-exist-123"},
        headers={**CREDS, "X-Sandbox-Key": "k" * 32},
    )
    assert response.status_code == 404


def test_stop_terminates(client: TestClient, launcher: FakeLauncher) -> None:
    started = _start(client)
    response = client.post("/api/gpu/stop", json={"launch_id": started["launch_id"]}, headers=CREDS)
    assert response.status_code == 200
    assert response.json() == {"state": "stopped"}
    assert launcher.terminated == ["sb-fake123456"]


def test_stop_requires_some_identifier(client: TestClient) -> None:
    assert client.post("/api/gpu/stop", json={}, headers=CREDS).status_code == 422


def test_credentials_never_reach_responses_or_logs(
    client: TestClient, launcher: FakeLauncher, caplog: pytest.LogCaptureFixture
) -> None:
    """The headline security invariant, exercised across every endpoint, incl. failures."""
    with caplog.at_level(logging.DEBUG):
        started = _start(client)
        responses = [
            client.get(
                "/api/gpu/status",
                params={"launch_id": started["launch_id"]},
                headers={**CREDS, "X-Sandbox-Key": started["sandbox_key"]},
            ),
            client.post("/api/gpu/stop", json={"launch_id": started["launch_id"]}, headers=CREDS),
            client.post("/api/gpu/stop", json={"launch_id": "unknown-launch-xyz"}, headers=CREDS),
        ]
        launcher.create_error = GpuAuthError("Modal rejected these credentials.")
        responses.append(client.post("/api/gpu/start", headers=CREDS))

    for secret in (TOKEN_ID, TOKEN_SECRET):
        assert secret not in caplog.text
        assert all(secret not in r.text for r in responses)


# --- launch configuration ----------------------------------------------------------------


def test_start_without_a_body_uses_the_defaults(client: TestClient, launcher: FakeLauncher) -> None:
    body = _start(client)
    assert body["config"]["engine"] == "vllm"  # type: ignore[index]
    assert body["config"]["gpu"] == "T4"  # type: ignore[index]
    assert launcher.created_with_configs[0].model == "Qwen/Qwen2.5-1.5B-Instruct"


def test_start_with_a_config_body(client: TestClient, launcher: FakeLauncher) -> None:
    config = {
        "engine": "sglang",
        "model": "Qwen/Qwen3-4B",
        "gpu": "A10G",
        "sglang": {"mem_fraction_static": 0.7, "radix_cache": False},
    }
    response = client.post("/api/gpu/start", headers=CREDS, json=config)
    assert response.status_code == 200, response.text
    cfg = launcher.created_with_configs[0]
    assert (cfg.engine, cfg.model, cfg.gpu) == ("sglang", "Qwen/Qwen3-4B", "A10G")
    assert cfg.sglang.mem_fraction_static == 0.7
    assert response.json()["config"]["sglang"]["radix_cache"] is False


@pytest.mark.parametrize(
    "config",
    [
        {"engine": "tgi"},
        {"gpu": "B200"},
        {"model": "--trust-remote-code"},
        {"vllm": {"gpu_memory_utilization": 2}},
        {"vllm": {"dtype": "bfloat16"}},  # T4
        {"extra_args": ["--foo"]},
    ],
)
def test_start_rejects_a_bad_config_before_touching_modal(
    client: TestClient, launcher: FakeLauncher, config: dict[str, object]
) -> None:
    response = client.post("/api/gpu/start", headers=CREDS, json=config)
    assert response.status_code == 422
    assert launcher.created_with_keys == []


def test_status_reports_phase_and_config(client: TestClient) -> None:
    started = _start(client)
    headers = {**CREDS, "X-Sandbox-Key": started["sandbox_key"]}
    status = client.get(f"/api/gpu/status?launch_id={started['launch_id']}", headers=headers)
    assert status.json()["phase"] == "creating"
    assert status.json()["config"]["engine"] == "vllm"


def test_status_rejects_an_unknown_engine(client: TestClient) -> None:
    headers = {**CREDS, "X-Sandbox-Key": "k" * 32}
    response = client.get("/api/gpu/status?sandbox_id=sb-abc123&engine=tgi", headers=headers)
    assert response.status_code == 422


def test_options_endpoint_is_public_and_includes_the_idle_timeout(client: TestClient) -> None:
    data = client.get("/api/options").json()
    assert data["idle_timeout_seconds"] == 1800
    assert data["default_engine"] == "vllm"
    assert {g["id"] for g in data["gpus"]} == {"T4", "L4", "A10G", "A100-40GB", "A100-80GB", "H100"}

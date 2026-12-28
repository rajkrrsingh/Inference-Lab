import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.engines import LaunchConfig
from inference_lab.gpu.errors import GpuAuthError, GpuError, GpuNotFound
from inference_lab.gpu.manager import GpuManager, LaunchPhase, LaunchState
from tests.fakes import FakeLauncher

TUNNEL = "https://fake--8000.modal.host"
CREDS = ModalCredentials("ak-TESTTOKENID1", "as-TESTTOKENSECRET1")


@pytest.fixture
def launcher() -> FakeLauncher:
    return FakeLauncher()


@pytest.fixture
async def manager(launcher: FakeLauncher) -> AsyncIterator[GpuManager]:
    async with httpx.AsyncClient() as http:
        yield GpuManager(launcher, http, start_grace=0.05)


def test_credentials_repr_is_masked() -> None:
    assert "TESTTOKEN" not in repr(CREDS)
    assert "TESTTOKEN" not in str(CREDS)
    assert CREDS.redact("boom ak-TESTTOKENID1 and as-TESTTOKENSECRET1") == "boom *** and ***"


# --- start -------------------------------------------------------------------------------


async def test_start_returns_sandbox_id_when_create_is_fast(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    result = await manager.start(CREDS)
    assert result.sandbox_id == "sb-fake123456"
    assert result.state is LaunchState.STARTING
    assert launcher.created_with_keys == [result.sandbox_key]
    assert len(result.sandbox_key) >= 32


async def test_start_returns_early_when_create_is_slow(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    launcher.gate = asyncio.Event()  # image build in progress...
    result = await manager.start(CREDS)
    assert result.sandbox_id is None
    assert result.state is LaunchState.STARTING

    launcher.gate.set()
    await asyncio.sleep(0.01)
    status = await manager.status(CREDS, result.sandbox_key, result.launch_id, None)
    assert status.sandbox_id == "sb-fake123456"


async def test_start_with_bad_credentials_raises_auth_error(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    launcher.create_error = GpuAuthError("Modal rejected these credentials.")
    with pytest.raises(GpuAuthError):
        await manager.start(CREDS)


async def test_start_reports_other_failures_in_state(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    launcher.create_error = GpuError("No T4 capacity")
    result = await manager.start(CREDS)
    assert result.state is LaunchState.FAILED
    assert result.error == "No T4 capacity"


async def test_start_survives_unexpected_exceptions_without_leaking(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    launcher.create_error = RuntimeError("SENSITIVE internals")
    result = await manager.start(CREDS)
    assert result.state is LaunchState.FAILED
    assert result.error is not None
    assert "SENSITIVE" not in result.error


# --- status ------------------------------------------------------------------------------


async def test_status_ready_when_models_endpoint_answers(
    manager: GpuManager, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    launcher.tunnel_url = TUNNEL
    route = respx_mock.get(f"{TUNNEL}/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "Qwen/Qwen2.5-1.5B-Instruct"}]})
    )
    started = await manager.start(CREDS)
    status = await manager.status(CREDS, started.sandbox_key, started.launch_id, None)
    assert status.state is LaunchState.READY
    assert status.models == ["Qwen/Qwen2.5-1.5B-Instruct"]
    assert route.calls.last.request.headers["authorization"] == f"Bearer {started.sandbox_key}"


async def test_status_starting_while_server_boots(
    manager: GpuManager, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    launcher.tunnel_url = TUNNEL
    respx_mock.get(f"{TUNNEL}/v1/models").mock(side_effect=httpx.ConnectError("not yet"))
    started = await manager.start(CREDS)
    status = await manager.status(CREDS, started.sandbox_key, started.launch_id, None)
    assert status.state is LaunchState.STARTING


async def test_status_starting_before_tunnel_exists(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    started = await manager.start(CREDS)  # tunnel_url is None
    status = await manager.status(CREDS, started.sandbox_key, started.launch_id, None)
    assert status.state is LaunchState.STARTING


async def test_status_failed_when_sandbox_rejects_key(
    manager: GpuManager, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    launcher.tunnel_url = TUNNEL
    respx_mock.get(f"{TUNNEL}/v1/models").mock(return_value=httpx.Response(401))
    started = await manager.start(CREDS)
    status = await manager.status(CREDS, started.sandbox_key, started.launch_id, None)
    assert status.state is LaunchState.FAILED


async def test_status_terminated_when_sandbox_is_gone(
    manager: GpuManager, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    launcher.tunnel_url = TUNNEL
    launcher.finished = True
    respx_mock.get(f"{TUNNEL}/v1/models").mock(side_effect=httpx.ConnectError("gone"))
    started = await manager.start(CREDS)
    status = await manager.status(CREDS, started.sandbox_key, started.launch_id, None)
    assert status.state is LaunchState.TERMINATED


async def test_tunnel_url_is_cached_between_polls(
    manager: GpuManager, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    launcher.tunnel_url = TUNNEL
    respx_mock.get(f"{TUNNEL}/v1/models").mock(return_value=httpx.Response(200, json={"data": []}))
    started = await manager.start(CREDS)
    for _ in range(3):
        await manager.status(CREDS, started.sandbox_key, started.launch_id, None)
    assert launcher.tunnel_calls == 1


async def test_status_unknown_launch_is_not_found(manager: GpuManager) -> None:
    with pytest.raises(GpuNotFound):
        await manager.status(CREDS, "k" * 32, "no-such-launch", None)


async def test_status_works_statelessly_with_only_a_sandbox_id(
    manager: GpuManager, launcher: FakeLauncher, respx_mock: respx.MockRouter
) -> None:
    """After a server redeploy the launch record is gone; the browser still has sandbox_id."""
    launcher.tunnel_url = TUNNEL
    respx_mock.get(f"{TUNNEL}/v1/models").mock(return_value=httpx.Response(200, json={"data": []}))
    status = await manager.status(CREDS, "k" * 32, None, "sb-fake123456")
    assert status.state is LaunchState.READY


# --- stop --------------------------------------------------------------------------------


async def test_stop_terminates_and_wipes_state(manager: GpuManager, launcher: FakeLauncher) -> None:
    started = await manager.start(CREDS)
    await manager.stop(CREDS, started.launch_id, None)
    assert launcher.terminated == ["sb-fake123456"]
    with pytest.raises(GpuNotFound):
        await manager.status(CREDS, started.sandbox_key, started.launch_id, None)


async def test_stop_while_still_creating_terminates_once_created(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    launcher.gate = asyncio.Event()
    started = await manager.start(CREDS)
    assert started.sandbox_id is None

    await manager.stop(CREDS, started.launch_id, None)
    assert launcher.terminated == []  # nothing to kill yet

    launcher.gate.set()
    await asyncio.sleep(0.01)
    assert launcher.terminated == ["sb-fake123456"]  # no orphaned GPU


async def test_stop_by_sandbox_id_only(manager: GpuManager, launcher: FakeLauncher) -> None:
    await manager.stop(CREDS, None, "sb-fake123456")
    assert launcher.terminated == ["sb-fake123456"]


async def test_stop_with_nothing_to_stop_is_not_found(manager: GpuManager) -> None:
    with pytest.raises(GpuNotFound):
        await manager.stop(CREDS, "no-such-launch", None)


# --- engines and phases ------------------------------------------------------------------


async def test_start_passes_the_launch_config_and_status_returns_it(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    cfg = LaunchConfig(engine="sglang", gpu="L4")
    result = await manager.start(CREDS, cfg)
    assert launcher.created_with_configs == [cfg]
    status = await manager.status(CREDS, result.sandbox_key, result.launch_id, None)
    assert status.config == cfg
    assert launcher.tunnel_ports == [30000]  # SGLang's port, from the launch record


async def test_status_phases_follow_progress(manager: GpuManager, launcher: FakeLauncher) -> None:
    launcher.gate = asyncio.Event()
    result = await manager.start(CREDS)
    status = await manager.status(CREDS, result.sandbox_key, result.launch_id, None)
    assert status.phase is LaunchPhase.CREATING

    launcher.gate.set()
    await asyncio.sleep(0.01)
    status = await manager.status(CREDS, result.sandbox_key, result.launch_id, None)
    assert status.phase is LaunchPhase.CREATING  # sandbox exists, no tunnel yet

    launcher.tunnel_url = TUNNEL
    with respx.mock:
        respx.get(f"{TUNNEL}/v1/models").mock(side_effect=httpx.ConnectError("not yet"))
        status = await manager.status(CREDS, result.sandbox_key, result.launch_id, None)
    assert status.phase is LaunchPhase.LOADING

    with respx.mock:
        respx.get(f"{TUNNEL}/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "m"}]})
        )
        status = await manager.status(CREDS, result.sandbox_key, result.launch_id, None)
    assert status.phase is LaunchPhase.READY


async def test_stateless_status_uses_the_engine_the_browser_names(
    manager: GpuManager, launcher: FakeLauncher
) -> None:
    await manager.status(CREDS, "k" * 32, None, "sb-other123", "sglang")
    await manager.status(CREDS, "k" * 32, None, "sb-other456")
    assert launcher.tunnel_ports == [30000, 8000]


async def test_tunnel_urls_are_cached_per_port(manager: GpuManager, launcher: FakeLauncher) -> None:
    launcher.tunnel_url = TUNNEL
    assert await manager.tunnel_url(CREDS, "sb-x1234", 8000) == TUNNEL
    await manager.tunnel_url(CREDS, "sb-x1234", 8000)
    await manager.tunnel_url(CREDS, "sb-x1234", 30000)
    assert launcher.tunnel_ports == [8000, 30000]
    await manager.stop(CREDS, None, "sb-x1234")
    await manager.tunnel_url(CREDS, "sb-x1234", 30000)  # forgotten on stop
    assert launcher.tunnel_ports == [8000, 30000, 30000]

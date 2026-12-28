"""GPU lifecycle orchestration. Holds only ephemeral, non-secret, in-memory state.

What is kept per launch: an id, the sandbox id, a task handle, an error string. What is NOT
kept: Modal credentials (they arrive on every request) and the sandbox key (the browser
holds it and sends it back). `stop` removes the record and the cached tunnel URL.
"""

import asyncio
import contextlib
import logging
import secrets
import time
from dataclasses import dataclass, field
from enum import StrEnum
from urllib.parse import urlsplit

import httpx

from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.engines import ENGINE_PORT, LaunchConfig
from inference_lab.gpu.errors import GpuAuthError, GpuBusyError, GpuError, GpuNotFound
from inference_lab.gpu.launcher import GpuLauncher

logger = logging.getLogger(__name__)

RECORD_TTL_SECONDS = 2 * 3600
TUNNEL_HOST_SUFFIX = ".modal.host"


def validate_tunnel_url(url: str) -> None:
    """SSRF defence: only call https://<something>.modal.host, whatever the SDK returned."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme != "https" or not host.endswith(TUNNEL_HOST_SUFFIX):
        raise GpuError("The GPU tunnel address was not recognised.")


class LaunchPhase(StrEnum):
    """Finer-grained progress while STARTING, for the UI."""

    CREATING = "creating"  # sandbox / image being created
    LOADING = "loading"  # sandbox running, engine downloading or loading the model
    READY = "ready"


class LaunchState(StrEnum):
    STARTING = "starting"
    READY = "ready"
    FAILED = "failed"
    TERMINATED = "terminated"


@dataclass
class StartResult:
    launch_id: str
    sandbox_id: str | None
    sandbox_key: str
    state: LaunchState
    error: str | None = None


@dataclass
class StatusResult:
    state: LaunchState
    sandbox_id: str | None = None
    error: str | None = None
    models: list[str] = field(default_factory=list)
    phase: LaunchPhase | None = None
    config: LaunchConfig | None = None


@dataclass
class _Launch:
    config: LaunchConfig = field(default_factory=LaunchConfig)
    created_at: float = field(default_factory=time.monotonic)
    sandbox_id: str | None = None
    error: str | None = None
    auth_failed: bool = False
    stop_requested: bool = False
    task: asyncio.Task[None] | None = None


@dataclass
class _Probe:
    ready: bool = False
    unauthorized: bool = False
    models: list[str] = field(default_factory=list)


class GpuManager:
    def __init__(
        self,
        launcher: GpuLauncher,
        http: httpx.AsyncClient,
        *,
        start_grace: float = 15.0,
        max_launches: int = 100,
    ) -> None:
        self._launcher = launcher
        self._http = http
        self._start_grace = start_grace
        self._max_launches = max_launches
        self._launches: dict[str, _Launch] = {}
        # (sandbox_id, port) -> tunnel URL (public, non-secret)
        self._tunnels: dict[tuple[str, int], str] = {}

    # -- start ----------------------------------------------------------------------------

    async def start(
        self, creds: ModalCredentials, config: LaunchConfig | None = None
    ) -> StartResult:
        self._purge_stale()
        if len(self._launches) >= self._max_launches:
            raise GpuBusyError("The server is busy. Please try again shortly.")

        launch_id = secrets.token_urlsafe(16)
        sandbox_key = secrets.token_urlsafe(32)
        launch = _Launch(config=config or LaunchConfig())
        self._launches[launch_id] = launch
        # The task is stored on the record so it is not garbage-collected mid-flight.
        launch.task = asyncio.create_task(self._create(launch, creds, sandbox_key))

        # Answer within the web host's request budget (Railway ~30 s) even if the image is
        # still building; the browser then learns the sandbox_id from /status.
        await asyncio.wait({launch.task}, timeout=self._start_grace)

        if launch.auth_failed:  # bad token: fail fast with a 401, keep no record
            self._launches.pop(launch_id, None)
            raise GpuAuthError(launch.error or "Modal rejected these credentials.")
        state = LaunchState.FAILED if launch.error else LaunchState.STARTING
        return StartResult(launch_id, launch.sandbox_id, sandbox_key, state, launch.error)

    async def _create(self, launch: _Launch, creds: ModalCredentials, sandbox_key: str) -> None:
        try:
            sandbox_id = await self._launcher.create_sandbox(creds, sandbox_key, launch.config)
        except GpuAuthError as exc:
            launch.error = exc.message
            launch.auth_failed = True
            return
        except GpuError as exc:
            launch.error = exc.message
            return
        except Exception as exc:
            # Type name only: never format the exception, which could carry sensitive text.
            logger.error("Unexpected error creating sandbox: %s", type(exc).__name__)
            launch.error = "Unexpected error while starting the GPU."
            return

        if launch.stop_requested:
            # The visitor pressed Stop while the image was still building.
            with contextlib.suppress(GpuError):
                await self._launcher.terminate(creds, sandbox_id)
            return
        launch.sandbox_id = sandbox_id

    # -- status ---------------------------------------------------------------------------

    async def status(
        self,
        creds: ModalCredentials,
        sandbox_key: str,
        launch_id: str | None,
        sandbox_id: str | None,
        engine: str = "vllm",
    ) -> StatusResult:
        launch = self._launches.get(launch_id) if launch_id else None
        if launch is None and sandbox_id is None:
            raise GpuNotFound("Unknown GPU session. Start a new one.")
        config = launch.config if launch else None
        if launch is not None and launch.error:
            return StatusResult(LaunchState.FAILED, launch.sandbox_id, launch.error, config=config)

        sid = (launch.sandbox_id if launch else None) or sandbox_id
        if sid is None:  # sandbox still being created
            return StatusResult(LaunchState.STARTING, phase=LaunchPhase.CREATING, config=config)
        # The launch record knows the engine; after a server restart the browser tells us.
        port = config.port if config else ENGINE_PORT.get(engine, ENGINE_PORT["vllm"])

        url = self._tunnels.get((sid, port))
        if url is None:
            url = await self._launcher.get_tunnel_url(creds, sid, port)
            if url:
                validate_tunnel_url(url)
                self._tunnels[(sid, port)] = url
        if url:
            probe = await self._probe(url, sandbox_key)
            if probe.ready:
                return StatusResult(
                    LaunchState.READY,
                    sid,
                    models=probe.models,
                    phase=LaunchPhase.READY,
                    config=config,
                )
            if probe.unauthorized:
                return StatusResult(
                    LaunchState.FAILED, sid, "The GPU server rejected the key.", config=config
                )

        if await self._launcher.is_finished(creds, sid):
            self._forget_tunnels(sid)
            return StatusResult(LaunchState.TERMINATED, sid, config=config)
        phase = LaunchPhase.LOADING if url else LaunchPhase.CREATING
        return StatusResult(LaunchState.STARTING, sid, phase=phase, config=config)

    async def tunnel_url(
        self, creds: ModalCredentials, sandbox_id: str, port: int = ENGINE_PORT["vllm"]
    ) -> str:
        """The validated tunnel URL for a sandbox. The browser never supplies a URL."""
        url = self._tunnels.get((sandbox_id, port))
        if url is None:
            url = await self._launcher.get_tunnel_url(creds, sandbox_id, port)
            if url is None:
                raise GpuNotFound("The GPU is not ready. Start it and wait for Ready.")
            validate_tunnel_url(url)
            self._tunnels[(sandbox_id, port)] = url
        return url

    def _forget_tunnels(self, sandbox_id: str) -> None:
        for key in [k for k in self._tunnels if k[0] == sandbox_id]:
            del self._tunnels[key]

    async def _probe(self, tunnel_url: str, sandbox_key: str) -> _Probe:
        try:
            response = await self._http.get(
                f"{tunnel_url}/v1/models",
                headers={"Authorization": f"Bearer {sandbox_key}"},
            )
        except httpx.HTTPError:
            return _Probe()  # not listening yet
        if response.status_code in (401, 403):
            return _Probe(unauthorized=True)
        if response.status_code != 200:
            return _Probe()
        try:
            models = [str(m["id"]) for m in response.json()["data"]]
        except (ValueError, KeyError, TypeError):
            return _Probe()
        return _Probe(ready=True, models=models)

    # -- stop -----------------------------------------------------------------------------

    async def stop(
        self, creds: ModalCredentials, launch_id: str | None, sandbox_id: str | None
    ) -> None:
        launch = self._launches.pop(launch_id, None) if launch_id else None
        if launch is not None:
            launch.stop_requested = True  # honoured by _create if it is still running
        sid = (launch.sandbox_id if launch else None) or sandbox_id
        if sid is not None:
            self._forget_tunnels(sid)
            await self._launcher.terminate(creds, sid)
        elif launch is None:
            raise GpuNotFound("Unknown GPU session. Nothing to stop.")

    # -- housekeeping ---------------------------------------------------------------------

    def _purge_stale(self) -> None:
        cutoff = time.monotonic() - RECORD_TTL_SECONDS
        stale = [
            lid
            for lid, rec in self._launches.items()
            if rec.created_at < cutoff and (rec.task is None or rec.task.done())
        ]
        for lid in stale:
            del self._launches[lid]

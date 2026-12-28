"""The only module that imports `modal`. Thin on purpose: all logic lives in the manager.

Every call builds a short-lived client from the visitor's token and closes it afterwards.
Excluded from unit-test coverage: it needs a real Modal account (see scripts/smoke_modal.py).
"""

import logging
import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import modal
import modal.exception

from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.engines import LaunchConfig, build_argv, build_env
from inference_lab.gpu.errors import GpuAuthError, GpuError, GpuNotFound

logger = logging.getLogger(__name__)

# SECURITY: Modal's server can attach warnings to any response, and the SDK prints them via
# `warnings.warn`. One of them is "Your Modal token ak-... expires in 3h", which would put
# a visitor's token ID into our stderr/Railway logs. Found in the first real smoke run.
warnings.filterwarnings("ignore", category=modal.exception.ServerWarning)

APP_NAME = "inference-lab"
CACHE_VOLUME = "inference-lab-hf-cache"
# Our own top-level path: Modal refuses to mount a volume over a non-empty directory, and the
# SGLang image ships files in /root/.cache/huggingface. HF_HOME points here for both engines.
HF_CACHE_DIR = "/hf-cache"
IDLE_TIMEOUT_SECONDS = 1800
MAX_LIFETIME_SECONDS = 4 * 3600


class ModalLauncher:
    def __init__(
        self,
        vllm_version: str,
        sglang_version: str = "1.0.1",
        *,
        idle_timeout: int = IDLE_TIMEOUT_SECONDS,
        max_lifetime: int = MAX_LIFETIME_SECONDS,
    ) -> None:
        self._vllm_version = vllm_version
        self._sglang_version = sglang_version
        self._idle_timeout = idle_timeout
        self._max_lifetime = max_lifetime

    def _image(self, cfg: LaunchConfig) -> modal.Image:
        # The engines' official images ship CUDA, nvcc and ninja, which FlashInfer needs to
        # JIT-compile its kernels. Pulled once into the visitor's account, then cached.
        if cfg.engine == "vllm":
            ref = f"vllm/vllm-openai:v{self._vllm_version}"
        else:
            ref = f"lmsysorg/sglang:v{self._sglang_version}"
        return modal.Image.from_registry(ref).entrypoint([]).env({"HF_HOME": HF_CACHE_DIR})

    @asynccontextmanager
    async def _session(self, creds: ModalCredentials) -> AsyncIterator[modal.Client]:
        """Open a client for this visitor, translate Modal errors, always close."""
        client: modal.Client | None = None
        try:
            client = await modal.Client.from_credentials.aio(creds.token_id, creds.token_secret)
            yield client
        except modal.exception.AuthError:
            raise GpuAuthError("Modal rejected these credentials.") from None
        except modal.exception.NotFoundError:
            raise GpuNotFound("Sandbox not found.") from None
        except modal.exception.Error as exc:
            # Modal's own message is useful ("insufficient quota"...). Redact defensively.
            raise GpuError(creds.redact(str(exc))[:300] or "Modal request failed.") from None
        finally:
            if client is not None:
                await client.close.aio()

    async def create_sandbox(self, creds: ModalCredentials, api_key: str, cfg: LaunchConfig) -> str:
        async with self._session(creds) as client:
            app = await modal.App.lookup.aio(APP_NAME, create_if_missing=True, client=client)
            volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, client=client)
            sandbox = await modal.Sandbox.create.aio(
                *build_argv(cfg, api_key),
                app=app,
                image=self._image(cfg),
                gpu=cfg.gpu,
                encrypted_ports=[cfg.port],
                idle_timeout=self._idle_timeout,
                timeout=self._max_lifetime,
                env=dict[str, str | None](build_env(cfg, api_key)),
                volumes={HF_CACHE_DIR: volume},
                client=client,
            )
            return str(sandbox.object_id)

    async def get_tunnel_url(
        self, creds: ModalCredentials, sandbox_id: str, port: int
    ) -> str | None:
        async with self._session(creds) as client:
            sandbox = modal.Sandbox.from_id(sandbox_id, client=client)
            try:
                # Short timeout: a status poll must never hold a web request for long.
                tunnels = await sandbox.tunnels.aio(timeout=5)
            except (modal.exception.TimeoutError, modal.exception.SandboxTerminatedError):
                return None
            tunnel = tunnels.get(port)
            return str(tunnel.url) if tunnel else None

    async def is_finished(self, creds: ModalCredentials, sandbox_id: str) -> bool:
        try:
            async with self._session(creds) as client:
                sandbox = modal.Sandbox.from_id(sandbox_id, client=client)
                return (await sandbox.poll.aio()) is not None
        except GpuNotFound:
            return True

    async def terminate(self, creds: ModalCredentials, sandbox_id: str) -> None:
        try:
            async with self._session(creds) as client:
                sandbox = modal.Sandbox.from_id(sandbox_id, client=client)
                await sandbox.terminate.aio()
        except GpuNotFound:
            return  # already gone: stopping twice is fine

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
from inference_lab.gpu.errors import GpuAuthError, GpuError, GpuNotFound
from inference_lab.gpu.vllm_cmd import PORT, build_vllm_argv

logger = logging.getLogger(__name__)

# SECURITY: Modal's server can attach warnings to any response, and the SDK prints them via
# `warnings.warn`. One of them is "Your Modal token ak-... expires in 3h", which would put
# a visitor's token ID into our stderr/Railway logs. Found in the first real smoke run.
warnings.filterwarnings("ignore", category=modal.exception.ServerWarning)

APP_NAME = "inference-lab"
CACHE_VOLUME = "inference-lab-hf-cache"
HF_CACHE_DIR = "/root/.cache/huggingface"
GPU_TYPE = "T4"
IDLE_TIMEOUT_SECONDS = 300
MAX_LIFETIME_SECONDS = 3600


class ModalLauncher:
    def __init__(self, vllm_version: str) -> None:
        self._vllm_version = vllm_version

    def _image(self) -> modal.Image:
        # Built once in the visitor's account, then cached by Modal (first start is slow).
        return (
            modal.Image.debian_slim(python_version="3.12")
            .uv_pip_install(f"vllm=={self._vllm_version}")
            .env({"HF_HOME": HF_CACHE_DIR})
        )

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

    async def create_sandbox(self, creds: ModalCredentials, api_key: str) -> str:
        async with self._session(creds) as client:
            app = await modal.App.lookup.aio(APP_NAME, create_if_missing=True, client=client)
            volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, client=client)
            sandbox = await modal.Sandbox.create.aio(
                *build_vllm_argv(),
                app=app,
                image=self._image(),
                gpu=GPU_TYPE,
                encrypted_ports=[PORT],
                idle_timeout=IDLE_TIMEOUT_SECONDS,
                timeout=MAX_LIFETIME_SECONDS,
                env={"VLLM_API_KEY": api_key},
                volumes={HF_CACHE_DIR: volume},
                client=client,
            )
            return str(sandbox.object_id)

    async def get_tunnel_url(self, creds: ModalCredentials, sandbox_id: str) -> str | None:
        async with self._session(creds) as client:
            sandbox = modal.Sandbox.from_id(sandbox_id, client=client)
            try:
                # Short timeout: a status poll must never hold a web request for long.
                tunnels = await sandbox.tunnels.aio(timeout=5)
            except (modal.exception.TimeoutError, modal.exception.SandboxTerminatedError):
                return None
            tunnel = tunnels.get(PORT)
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

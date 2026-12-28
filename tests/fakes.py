"""Test doubles for the GPU layer: a scriptable launcher that never touches Modal."""

import asyncio

from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.engines import LaunchConfig


class FakeLauncher:
    def __init__(self) -> None:
        self.created_with_keys: list[str] = []
        self.created_with_configs: list[LaunchConfig] = []
        self.terminated: list[str] = []
        self.tunnel_calls = 0
        self.tunnel_ports: list[int] = []
        self.tunnel_url: str | None = None
        self.finished = False
        self.create_error: Exception | None = None
        self.gate: asyncio.Event | None = None  # hold create_sandbox open until set()
        self.sandbox_id = "sb-fake123456"

    async def create_sandbox(self, creds: ModalCredentials, api_key: str, cfg: LaunchConfig) -> str:
        self.created_with_keys.append(api_key)
        self.created_with_configs.append(cfg)
        if self.gate is not None:
            await self.gate.wait()
        if self.create_error is not None:
            raise self.create_error
        return self.sandbox_id

    async def get_tunnel_url(
        self, creds: ModalCredentials, sandbox_id: str, port: int
    ) -> str | None:
        self.tunnel_calls += 1
        self.tunnel_ports.append(port)
        return self.tunnel_url

    async def is_finished(self, creds: ModalCredentials, sandbox_id: str) -> bool:
        return self.finished

    async def terminate(self, creds: ModalCredentials, sandbox_id: str) -> None:
        self.terminated.append(sandbox_id)

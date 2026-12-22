"""Test doubles for the GPU layer: a scriptable launcher that never touches Modal."""

import asyncio

from inference_lab.gpu.credentials import ModalCredentials


class FakeLauncher:
    def __init__(self) -> None:
        self.created_with_keys: list[str] = []
        self.terminated: list[str] = []
        self.tunnel_calls = 0
        self.tunnel_url: str | None = None
        self.finished = False
        self.create_error: Exception | None = None
        self.gate: asyncio.Event | None = None  # hold create_sandbox open until set()
        self.sandbox_id = "sb-fake123456"

    async def create_sandbox(self, creds: ModalCredentials, api_key: str) -> str:
        self.created_with_keys.append(api_key)
        if self.gate is not None:
            await self.gate.wait()
        if self.create_error is not None:
            raise self.create_error
        return self.sandbox_id

    async def get_tunnel_url(self, creds: ModalCredentials, sandbox_id: str) -> str | None:
        self.tunnel_calls += 1
        return self.tunnel_url

    async def is_finished(self, creds: ModalCredentials, sandbox_id: str) -> bool:
        return self.finished

    async def terminate(self, creds: ModalCredentials, sandbox_id: str) -> None:
        self.terminated.append(sandbox_id)

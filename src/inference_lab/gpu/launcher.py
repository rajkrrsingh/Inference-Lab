from typing import Protocol

from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.engines import LaunchConfig


class GpuLauncher(Protocol):
    """The seam between our logic and Modal. Tests use a fake; production uses ModalLauncher.

    Implementations must raise only GpuAuthError / GpuNotFound / GpuError, with messages
    that are safe to show the visitor (no credentials).
    """

    async def create_sandbox(self, creds: ModalCredentials, api_key: str, cfg: LaunchConfig) -> str:
        """Create the sandbox and return its id. May take minutes on a cold image build."""
        ...

    async def get_tunnel_url(
        self, creds: ModalCredentials, sandbox_id: str, port: int
    ) -> str | None:
        """HTTPS URL of the engine's port, or None if the tunnel is not available (yet)."""
        ...

    async def is_finished(self, creds: ModalCredentials, sandbox_id: str) -> bool: ...

    async def terminate(self, creds: ModalCredentials, sandbox_id: str) -> None:
        """Idempotent: terminating an already-gone sandbox is not an error."""
        ...

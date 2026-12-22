"""Domain errors. `message` is always safe to show the visitor."""


class GpuError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class GpuAuthError(GpuError):
    """Modal rejected the supplied token."""


class GpuNotFound(GpuError):
    """No such launch / sandbox (never existed, already stopped, or server restarted)."""


class GpuBusyError(GpuError):
    """Too many concurrent launches held in memory."""

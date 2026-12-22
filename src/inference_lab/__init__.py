"""Inference Lab: a stateless orchestrator over a bring-your-own Modal GPU."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("inference-lab")
except PackageNotFoundError:  # run from a checkout whose project itself was never installed
    __version__ = "0.0.0+unknown"


def main() -> None:
    """Dev convenience (`uv run inference-lab`). Production uses the Procfile."""
    import uvicorn

    from inference_lab.config import get_settings
    from inference_lab.logging import configure_logging

    settings = get_settings()
    configure_logging(settings.log_level)
    uvicorn.run(
        "inference_lab.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        workers=1,
        access_log=False,
    )

"""ShopFlow AI: a stateless orchestrator over a bring-your-own Modal GPU."""

from importlib.metadata import version

__version__ = version("shopflow-ai")


def main() -> None:
    """Dev convenience (`uv run shopflow-ai`). Production uses the Procfile."""
    import uvicorn

    from shopflow_ai.config import get_settings
    from shopflow_ai.logging import configure_logging

    settings = get_settings()
    configure_logging(settings.log_level)
    uvicorn.run(
        "shopflow_ai.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        workers=1,
        access_log=False,
    )

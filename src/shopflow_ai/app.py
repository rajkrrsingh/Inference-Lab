from fastapi import FastAPI

from shopflow_ai import __version__
from shopflow_ai.api import health
from shopflow_ai.config import Settings, get_settings
from shopflow_ai.logging import AccessLogMiddleware


def create_app(settings: Settings | None = None) -> FastAPI:
    """App factory: no import-time side effects, so tests can build isolated apps."""
    settings = settings or get_settings()
    app = FastAPI(
        title="ShopFlow AI",
        version=__version__,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.add_middleware(AccessLogMiddleware)
    app.include_router(health.router)
    return app

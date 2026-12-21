from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from shopflow_ai import __version__
from shopflow_ai.api import chat, gpu, health
from shopflow_ai.config import Settings, get_settings
from shopflow_ai.gpu.manager import GpuManager
from shopflow_ai.logging import AccessLogMiddleware
from shopflow_ai.tools.builtin import default_registry

STATIC_DIR = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None, gpu_manager: GpuManager | None = None) -> FastAPI:
    """App factory: no import-time side effects, so tests can build isolated apps.

    `gpu_manager` is injectable so tests can use a fake launcher instead of real Modal.
    """
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.tools = default_registry()
        # One shared client for GPU streams: long read timeout (tokens trickle in).
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)
        ) as chat_http:
            app.state.chat_http = chat_http
            if gpu_manager is not None:
                app.state.gpu_manager = gpu_manager
                yield
                return
            from shopflow_ai.gpu.modal_launcher import ModalLauncher  # heavy import, prod only

            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as http:
                app.state.gpu_manager = GpuManager(
                    ModalLauncher(settings.vllm_version),
                    http,
                    start_grace=settings.gpu_start_grace_seconds,
                )
                yield

    app = FastAPI(
        title="ShopFlow AI",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.add_middleware(AccessLogMiddleware)
    app.include_router(health.router)
    app.include_router(gpu.router)
    app.include_router(chat.router)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app

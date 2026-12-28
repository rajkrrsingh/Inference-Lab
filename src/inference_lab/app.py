from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from inference_lab import __version__
from inference_lab.api import chat, gpu, health, options
from inference_lab.config import Settings, get_settings
from inference_lab.gpu.manager import GpuManager
from inference_lab.logging import AccessLogMiddleware
from inference_lab.middleware import (
    BodyLimitMiddleware,
    CredentialQueryGuard,
    ErrorShieldMiddleware,
    SecurityHeadersMiddleware,
)
from inference_lab.ratelimit import RateLimiter
from inference_lab.tools.builtin import default_registry

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    settings: Settings | None = None,
    gpu_manager: GpuManager | None = None,
    limiter: RateLimiter | None = None,
) -> FastAPI:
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
            from inference_lab.gpu.modal_launcher import ModalLauncher  # heavy import, prod only

            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as http:
                app.state.gpu_manager = GpuManager(
                    ModalLauncher(
                        settings.vllm_version,
                        settings.sglang_version,
                        idle_timeout=settings.gpu_idle_timeout_seconds,
                        max_lifetime=settings.gpu_max_lifetime_seconds,
                    ),
                    http,
                    start_grace=settings.gpu_start_grace_seconds,
                )
                yield

    app = FastAPI(
        title="Inference Lab",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.limiter = limiter or RateLimiter()
    app.state.trust_forwarded_for = settings.trust_forwarded_for
    app.state.idle_timeout_seconds = settings.gpu_idle_timeout_seconds

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default echoes each offending `input` back. We return only where and why,
        # and never report header problems at all.
        errors = [
            {"field": ".".join(str(part) for part in err["loc"][1:]), "message": err["msg"]}
            for err in exc.errors()
            if err["loc"] and err["loc"][0] != "header"
        ]
        return JSONResponse({"detail": "Invalid request.", "errors": errors}, status_code=422)

    # add_middleware wraps outward: the LAST one added is the outermost layer.
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(CredentialQueryGuard)
    app.add_middleware(ErrorShieldMiddleware)
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(SecurityHeadersMiddleware, hsts=settings.environment == "prod")
    app.include_router(health.router)
    app.include_router(gpu.router)
    app.include_router(chat.router)
    app.include_router(options.router)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app

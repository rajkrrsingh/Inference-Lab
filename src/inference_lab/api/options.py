from typing import Any

from fastapi import APIRouter, Request

from inference_lab.gpu.engines import options as engine_options

router = APIRouter(prefix="/api", tags=["options"])


@router.get("/options")
async def options(request: Request) -> dict[str, Any]:
    """Engines, models, GPUs and engine parameter defaults/ranges for the setup form.

    Public and credential-free: it is static data from gpu/engines.py, the single source of
    truth for what a visitor may launch.
    """
    return {**engine_options(), "idle_timeout_seconds": request.app.state.idle_timeout_seconds}

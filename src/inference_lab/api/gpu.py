from typing import Annotated, Self

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from inference_lab.gpu.errors import GpuAuthError, GpuBusyError, GpuError, GpuNotFound
from inference_lab.gpu.manager import LaunchState
from inference_lab.security import Credentials, Manager, SandboxKey, rate_limit

router = APIRouter(prefix="/api/gpu", tags=["gpu"])

LAUNCH_ID = r"^[A-Za-z0-9_-]{8,64}$"
SANDBOX_ID = r"^sb-[A-Za-z0-9]{4,64}$"


class StartResponse(BaseModel):
    launch_id: str
    sandbox_id: str | None
    sandbox_key: str = Field(description="Per-sandbox bearer key. Keep in memory only.")
    state: LaunchState
    error: str | None = None


class StatusResponse(BaseModel):
    state: LaunchState
    sandbox_id: str | None = None
    error: str | None = None
    models: list[str] = []


class StopRequest(BaseModel):
    launch_id: str | None = Field(default=None, pattern=LAUNCH_ID)
    sandbox_id: str | None = Field(default=None, pattern=SANDBOX_ID)

    @model_validator(mode="after")
    def _need_one(self) -> Self:
        if not (self.launch_id or self.sandbox_id):
            raise ValueError("launch_id or sandbox_id is required")
        return self


class StopResponse(BaseModel):
    state: str = "stopped"


def gpu_error_to_http(exc: GpuError) -> HTTPException:
    if isinstance(exc, GpuAuthError):
        code = 401
    elif isinstance(exc, GpuNotFound):
        code = 404
    elif isinstance(exc, GpuBusyError):
        code = 503
    else:
        code = 502
    return HTTPException(status_code=code, detail=exc.message)


@router.post("/start", dependencies=[Depends(rate_limit("gpu_start"))])
async def start(creds: Credentials, manager: Manager) -> StartResponse:
    """Kick off a sandbox. Returns fast: sandbox_id may be null while the image builds."""
    try:
        result = await manager.start(creds)
    except GpuError as exc:
        raise gpu_error_to_http(exc) from None
    return StartResponse(
        launch_id=result.launch_id,
        sandbox_id=result.sandbox_id,
        sandbox_key=result.sandbox_key,
        state=result.state,
        error=result.error,
    )


@router.get("/status", dependencies=[Depends(rate_limit("gpu_status"))])
async def status(
    creds: Credentials,
    sandbox_key: SandboxKey,
    manager: Manager,
    launch_id: Annotated[str | None, Query(pattern=LAUNCH_ID)] = None,
    sandbox_id: Annotated[str | None, Query(pattern=SANDBOX_ID)] = None,
) -> StatusResponse:
    try:
        result = await manager.status(creds, sandbox_key, launch_id, sandbox_id)
    except GpuError as exc:
        raise gpu_error_to_http(exc) from None
    return StatusResponse(
        state=result.state,
        sandbox_id=result.sandbox_id,
        error=result.error,
        models=result.models,
    )


@router.post("/stop", dependencies=[Depends(rate_limit("gpu_stop"))])
async def stop(body: StopRequest, creds: Credentials, manager: Manager) -> StopResponse:
    try:
        await manager.stop(creds, body.launch_id, body.sandbox_id)
    except GpuError as exc:
        raise gpu_error_to_http(exc) from None
    return StopResponse()

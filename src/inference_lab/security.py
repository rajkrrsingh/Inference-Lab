"""Request-level credential extraction. Credentials are accepted from HEADERS ONLY.

Failures raise a fixed message and never include the received value, so a malformed token
cannot be reflected into a response body or an error log.
"""

import math
import re
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request

from inference_lab.gpu.credentials import ModalCredentials
from inference_lab.gpu.manager import GpuManager

_TOKEN = re.compile(r"[A-Za-z0-9_-]{8,128}")
_KEY = re.compile(r"[A-Za-z0-9_-]{16,128}")


def get_modal_credentials(
    x_modal_token_id: Annotated[str | None, Header()] = None,
    x_modal_token_secret: Annotated[str | None, Header()] = None,
) -> ModalCredentials:
    if not x_modal_token_id or not x_modal_token_secret:
        raise HTTPException(
            status_code=401,
            detail="Modal credentials required in X-Modal-Token-Id / X-Modal-Token-Secret headers.",
        )
    if not (_TOKEN.fullmatch(x_modal_token_id) and _TOKEN.fullmatch(x_modal_token_secret)):
        raise HTTPException(status_code=401, detail="Malformed Modal credentials.")
    return ModalCredentials(x_modal_token_id, x_modal_token_secret)


def get_sandbox_key(x_sandbox_key: Annotated[str | None, Header()] = None) -> str:
    if not x_sandbox_key or not _KEY.fullmatch(x_sandbox_key):
        raise HTTPException(status_code=401, detail="Missing or malformed X-Sandbox-Key header.")
    return x_sandbox_key


def get_gpu_manager(request: Request) -> GpuManager:
    manager: GpuManager = request.app.state.gpu_manager
    return manager


def client_ip(request: Request) -> str:
    """Rate-limit identity. X-Forwarded-For is only believed when explicitly configured, and
    then only its LAST entry (the one our own proxy appended; earlier ones are client-supplied)."""
    if request.app.state.trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(bucket: str) -> Callable[[Request], None]:
    def dependency(request: Request) -> None:
        retry_after = request.app.state.limiter.hit(bucket, client_ip(request))
        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please slow down.",
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )

    return dependency


Credentials = Annotated[ModalCredentials, Depends(get_modal_credentials)]
SandboxKey = Annotated[str, Depends(get_sandbox_key)]
Manager = Annotated[GpuManager, Depends(get_gpu_manager)]

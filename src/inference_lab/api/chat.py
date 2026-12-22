import json
from collections.abc import AsyncIterator
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from openai import AsyncOpenAI
from pydantic import BaseModel
from sse_starlette import EventSourceResponse

from inference_lab.api.gpu import gpu_error_to_http
from inference_lab.chat.budget import ContextTooLongError, check_budget
from inference_lab.chat.personas import PERSONAS
from inference_lab.chat.schemas import ChatRequest
from inference_lab.chat.stream import run_chat
from inference_lab.gpu.errors import GpuError
from inference_lab.security import Credentials, Manager, SandboxKey, rate_limit

router = APIRouter(prefix="/api", tags=["chat"])


class PersonaInfo(BaseModel):
    id: str
    label: str
    description: str
    experimental: bool


@router.get("/personas")
async def personas() -> list[PersonaInfo]:
    """Dropdown contents. System prompts stay server-side."""
    return [
        PersonaInfo(id=p.id, label=p.label, description=p.description, experimental=p.experimental)
        for p in PERSONAS.values()
    ]


@router.post("/chat", dependencies=[Depends(rate_limit("chat"))])
async def chat(
    body: ChatRequest,
    creds: Credentials,
    sandbox_key: SandboxKey,
    manager: Manager,
    request: Request,
) -> EventSourceResponse:
    persona = PERSONAS[body.model]
    registry = request.app.state.tools
    history = [m.model_dump(exclude_none=True) for m in body.messages]

    # Everything that can fail is checked BEFORE streaming starts, so failures are real
    # HTTP statuses rather than errors buried in a 200 stream.
    try:
        check_budget(persona, history, registry.schemas())
    except ContextTooLongError:
        raise HTTPException(413, "Conversation too long. Start a new chat.") from None
    try:
        url = await manager.tunnel_url(creds, body.sandbox_id)
    except GpuError as exc:
        raise gpu_error_to_http(exc) from None

    # The wrapper shares the app-wide httpx client, so it is deliberately never closed here.
    client = AsyncOpenAI(
        base_url=f"{url}/v1",
        api_key=sandbox_key,
        # openai 3.x accepts a legacy httpx.AsyncClient at runtime but only types httpx2.
        http_client=cast(Any, request.app.state.chat_http),
        max_retries=0,
    )

    async def events() -> AsyncIterator[dict[str, str]]:
        async for ev in run_chat(
            client=client, persona=persona, history=history, registry=registry
        ):
            yield {"event": ev.event, "data": json.dumps(ev.data)}

    return EventSourceResponse(events(), ping=15)

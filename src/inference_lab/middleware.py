"""Pure-ASGI hardening middleware (never BaseHTTPMiddleware: it would buffer SSE streams).

Stack, outermost first:  SecurityHeaders -> AccessLog -> ErrorShield -> CredentialQueryGuard
-> BodyLimit -> app.  The error shield sits inside the access log so 500s are still logged,
and inside the headers layer so even error pages carry CSP.
"""

import logging
from urllib.parse import parse_qsl

from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("inference_lab.error")

MAX_BODY_BYTES = 512 * 1024

# Everything is same-origin and served by us: no CDNs, no inline code, no framing.
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'"
)
_STATIC_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
HSTS = "max-age=31536000; includeSubDomains"


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp, *, hsts: bool = False) -> None:
        self.app = app
        self._hsts = hsts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path: str = scope["path"]
        # Swagger UI (dev only) loads scripts from a CDN, which the strict CSP would break.
        is_docs = path in ("/docs", "/openapi.json") or path.startswith("/docs/")

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                headers = MutableHeaders(scope=message)
                for name, value in _STATIC_HEADERS.items():
                    headers.setdefault(name, value)
                if not is_docs:
                    headers.setdefault("Content-Security-Policy", CSP)
                if path.startswith("/api/"):
                    headers.setdefault("Cache-Control", "no-store")
                if self._hsts:
                    headers.setdefault("Strict-Transport-Security", HSTS)
            await send(message)

        await self.app(scope, receive, send_wrapper)


class ErrorShieldMiddleware:
    """Last line of defence: an unhandled exception becomes a fixed 500.

    Without it, uvicorn logs the full traceback and exception text, and exception text can
    contain whatever a library decided to put in it (including a credential).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            # Exception TYPE only: never format the exception or its traceback.
            logger.error(
                "Unhandled %s on %s %s", type(exc).__name__, scope["method"], scope["path"]
            )
            if not started:
                response = JSONResponse({"detail": "Internal server error."}, status_code=500)
                await response(scope, receive, send_wrapper)


_BLOCKED_QUERY_PARTS = ("token", "secret", "modal", "password", "api_key", "apikey", "authoriz")
_BLOCKED_QUERY_KEYS = {"key", "sandbox_key", "x-sandbox-key"}


class CredentialQueryGuard:
    """Reject any request that tries to pass credentials in the URL.

    URLs end up in browser history, proxy logs and Referer headers; headers do not.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["query_string"]:
            query = scope["query_string"].decode("latin-1")
            for key, _ in parse_qsl(query, keep_blank_values=True):
                lowered = key.lower()
                if lowered in _BLOCKED_QUERY_KEYS or any(
                    p in lowered for p in _BLOCKED_QUERY_PARTS
                ):
                    response = JSONResponse(
                        {"detail": "Credentials must be sent in headers, never in the URL."},
                        status_code=400,
                    )
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class _BodyTooLarge(BaseException):
    """BaseException on purpose: FastAPI turns any `Exception` raised while reading the
    body into a generic 400, which would hide our 413."""


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp, *, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self._max = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        too_large = JSONResponse({"detail": "Request body too large."}, status_code=413)
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self._max:
            await too_large(scope, receive, send)
            return

        received = 0
        started = False

        async def receive_wrapper() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self._max:  # chunked uploads have no Content-Length to check
                    raise _BodyTooLarge
            return message

        async def send_wrapper(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive_wrapper, send_wrapper)
        except _BodyTooLarge:
            if not started:
                await too_large(scope, receive, send)

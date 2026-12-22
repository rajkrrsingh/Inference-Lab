import logging
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from inference_lab.app import create_app
from inference_lab.config import Settings
from inference_lab.gpu.manager import GpuManager
from inference_lab.middleware import MAX_BODY_BYTES
from inference_lab.ratelimit import LIMITS, Limit, RateLimiter
from tests.fakes import FakeLauncher

MODAL = {
    "X-Modal-Token-Id": "ak-HARDENTEST12345",
    "X-Modal-Token-Secret": "as-HARDENTESTSECRET12",
    "X-Sandbox-Key": "k" * 32,
}


@pytest.fixture
def client() -> Iterator[TestClient]:
    manager = GpuManager(FakeLauncher(), httpx.AsyncClient(), start_grace=0.05)
    with TestClient(create_app(Settings(), gpu_manager=manager)) as c:
        yield c


# -- headers ------------------------------------------------------------------------------


def test_security_headers_on_pages_and_api(client: TestClient) -> None:
    for path in ("/", "/healthz", "/api/personas", "/static/js/main.js"):
        h = client.get(path).headers
        assert "script-src 'self'" in h["content-security-policy"], path
        assert "frame-ancestors 'none'" in h["content-security-policy"]
        assert "'unsafe-inline'" not in h["content-security-policy"]
        assert h["x-content-type-options"] == "nosniff"
        assert h["referrer-policy"] == "no-referrer"
        assert h["x-frame-options"] == "DENY"
    assert client.get("/api/personas").headers["cache-control"] == "no-store"


def test_hsts_only_in_prod() -> None:
    dev = TestClient(create_app(Settings(environment="dev"))).get("/healthz")
    prod = TestClient(create_app(Settings(environment="prod"))).get("/healthz")
    assert "strict-transport-security" not in dev.headers
    assert "max-age=" in prod.headers["strict-transport-security"]


def test_swagger_docs_are_exempt_from_csp_in_dev_and_absent_in_prod() -> None:
    dev = TestClient(create_app(Settings(environment="dev")))
    assert "content-security-policy" not in dev.get("/docs").headers
    prod = TestClient(create_app(Settings(environment="prod")))
    assert prod.get("/docs").status_code == 404
    assert prod.get("/openapi.json").status_code == 404


def test_no_cors_headers_are_ever_sent(client: TestClient) -> None:
    response = client.options(
        "/api/chat",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in response.headers
    cross = client.get("/api/personas", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in cross.headers


# -- credentials in URLs ------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "token=ak-LEAKYVALUE123",
        "x-modal-token-secret=as-LEAKYVALUE123",
        "modal_token_id=ak-LEAKYVALUE123",
        "sandbox_key=LEAKYVALUE123",
        "api_key=LEAKYVALUE123",
        "key=LEAKYVALUE123",
        "launch_id=abcdefgh12&Secret=LEAKYVALUE123",
    ],
)
def test_credentials_in_query_string_are_rejected_and_not_echoed(
    client: TestClient, query: str
) -> None:
    for path in ("/healthz", "/api/gpu/status", "/api/personas"):
        response = client.get(f"{path}?{query}", headers=MODAL)
        assert response.status_code == 400, path
        assert "LEAKYVALUE123" not in response.text


def test_harmless_query_parameters_still_work(client: TestClient) -> None:
    response = client.get("/api/gpu/status?launch_id=abcdefgh12", headers=MODAL)
    assert response.status_code != 400


# -- body size ----------------------------------------------------------------------------


def test_oversized_body_is_413_with_content_length(client: TestClient) -> None:
    response = client.post("/api/chat", content=b"x" * (MAX_BODY_BYTES + 1), headers=MODAL)
    assert response.status_code == 413


def test_oversized_chunked_body_is_413(client: TestClient) -> None:
    def chunks() -> Iterator[bytes]:
        for _ in range(MAX_BODY_BYTES // 1024 + 2):
            yield b"x" * 1024

    response = client.post("/api/chat", content=chunks(), headers=MODAL)
    assert response.status_code == 413


# -- error handling -----------------------------------------------------------------------


def test_unhandled_exception_is_a_generic_500_and_its_text_is_not_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "ak-SHOULD-NEVER-BE-LOGGED"
    app = create_app(Settings())

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError(f"library leaked {secret}")

    with caplog.at_level(logging.DEBUG), TestClient(app, raise_server_exceptions=False) as c:
        response = c.get("/boom")
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "content-security-policy" in response.headers
    assert "RuntimeError" in caplog.text
    assert secret not in caplog.text
    assert secret not in response.text


def test_validation_errors_do_not_echo_input(client: TestClient) -> None:
    marker = "ECHO-ME-IF-YOU-DARE"
    body = {
        "model": marker,
        "sandbox_id": "sb-fake123456",
        "messages": [{"role": "user", "content": "hi"}],
    }
    response = client.post("/api/chat", json=body, headers=MODAL)
    assert response.status_code == 422
    payload = response.json()
    assert payload["detail"] == "Invalid request."
    assert payload["errors"][0]["field"] == "model"
    assert marker not in response.text
    assert "input" not in response.text


# -- rate limiting ------------------------------------------------------------------------


def _limited_client(limit: Limit, *, trust_forwarded: bool = False) -> TestClient:
    limiter = RateLimiter({**LIMITS, "gpu_start": limit})
    return TestClient(create_app(Settings(trust_forwarded_for=trust_forwarded), limiter=limiter))


def test_rate_limit_applies_before_auth_so_bad_credentials_are_throttled() -> None:
    client = _limited_client(Limit(2, 60))
    codes = [client.post("/api/gpu/start").status_code for _ in range(3)]
    assert codes == [401, 401, 429]
    blocked = client.post("/api/gpu/start")
    assert int(blocked.headers["retry-after"]) >= 1
    assert blocked.json()["detail"].startswith("Too many requests")


def test_spoofed_forwarded_for_cannot_dodge_the_limit_by_default() -> None:
    client = _limited_client(Limit(1, 60))
    codes = [
        client.post("/api/gpu/start", headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code
        for i in range(3)
    ]
    assert codes == [401, 429, 429]


def test_forwarded_for_last_hop_is_used_when_trusted() -> None:
    client = _limited_client(Limit(1, 60), trust_forwarded=True)

    def call(xff: str) -> int:
        return client.post("/api/gpu/start", headers={"X-Forwarded-For": xff}).status_code

    assert call("1.1.1.1, 10.0.0.1") == 401
    assert call("spoofed, 10.0.0.1") == 429  # same proxy-appended hop => same client
    assert call("1.1.1.1, 10.0.0.2") == 401  # different real client

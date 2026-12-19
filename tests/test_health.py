from fastapi.testclient import TestClient

from shopflow_ai import __version__
from shopflow_ai.app import create_app
from shopflow_ai.config import Settings


def test_healthz_ok() -> None:
    client = TestClient(create_app(Settings()))
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_docs_hidden_in_prod() -> None:
    client = TestClient(create_app(Settings(environment="prod")))
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404

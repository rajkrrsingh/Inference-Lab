import logging

import pytest
from fastapi.testclient import TestClient

from inference_lab.app import create_app
from inference_lab.config import Settings


def test_access_log_has_no_query_string_or_headers(caplog: pytest.LogCaptureFixture) -> None:
    client = TestClient(create_app(Settings()))
    with caplog.at_level(logging.INFO, logger="inference_lab.access"):
        client.get(
            "/healthz?leak=QUERYSECRET",
            headers={"X-Modal-Token-Id": "HEADERSECRET", "X-Modal-Token-Secret": "HEADERSECRET2"},
        )
    assert "/healthz -> 200" in caplog.text
    assert "QUERYSECRET" not in caplog.text
    assert "HEADERSECRET" not in caplog.text

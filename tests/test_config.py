import pytest

from inference_lab.config import Settings


def test_no_credential_fields_exist() -> None:
    """Guard rail: the server must never be configurable with a Modal token."""
    for name in Settings.model_fields:
        assert "modal" not in name.lower()
        assert "token" not in name.lower()
        assert "secret" not in name.lower()


def test_port_comes_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORT", "9123")
    assert Settings().port == 9123

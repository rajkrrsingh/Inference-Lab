"""Static guarantees about the vanilla frontend (there is no JS test runner by design)."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from inference_lab.app import STATIC_DIR, create_app
from inference_lab.config import Settings
from inference_lab.tools.catalog import INVENTORY, ORDERS

JS_FILES = sorted((STATIC_DIR / "js").glob("*.js"))


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(Settings()))


def _js(name: str) -> str:
    return (STATIC_DIR / "js" / name).read_text()


def test_index_and_assets_are_served(client: TestClient) -> None:
    index = client.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")
    assert 'src="/static/js/main.js"' in index.text
    assert client.get("/static/app.css").status_code == 200
    js = client.get("/static/js/main.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]


def test_no_inline_script_style_or_handlers_so_a_strict_csp_is_possible() -> None:
    html = (STATIC_DIR / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)
    assert not re.search(r"\sstyle=", html)
    assert not re.search(r"\son[a-z]+=", html)
    assert "<style" not in html


def test_javascript_never_injects_html_or_evals() -> None:
    banned = [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
    ]
    for path in JS_FILES:
        text = path.read_text()
        for needle in banned:
            assert needle not in text, f"{needle} found in {path.name}"


def test_no_logging_cookies_or_session_storage_in_js() -> None:
    for path in JS_FILES:
        text = path.read_text()
        for needle in ("console.", "document.cookie", "sessionStorage", "indexedDB"):
            assert needle not in text, f"{needle} found in {path.name}"


def test_localstorage_and_credential_headers_are_confined_to_one_module_each() -> None:
    for path in JS_FILES:
        text = path.read_text()
        assert ("localStorage" in text) == (path.name == "storage.js")
        assert ("X-Modal-Token" in text) == (path.name == "api.js")


def test_credentials_are_never_placed_in_a_url() -> None:
    api = _js("api.js")
    urls = re.findall(r"fetch\(\s*([`\"'][^,)\n]+)", api)
    assert urls
    for url in urls:
        lowered = url.lower()
        for word in ("creds", "secret", "token"):
            assert word not in lowered


def test_secret_input_is_masked_and_not_autocompleted() -> None:
    html = (STATIC_DIR / "index.html").read_text()
    secret = re.search(r'<input[^>]*id="token-secret"[^>]*>', html)
    assert secret
    assert 'type="password"' in secret.group(0)
    assert 'autocomplete="off"' in secret.group(0)


def test_sample_ids_in_the_ui_match_the_real_catalog() -> None:
    html = (STATIC_DIR / "index.html").read_text()
    shown = set(re.findall(r"<code>([A-Z0-9-]+)</code>", html))
    assert shown == set(ORDERS) | set(INVENTORY)


def test_polling_interval_matches_the_requirement() -> None:
    assert "POLL_MS = 3000" in _js("gpu.js")
    main = _js("main.js")
    # the idle auto-stop comes from the server (one source of truth), and it really stops
    assert "IDLE_SECONDS = options.idle_timeout_seconds" in main
    assert "gpu.stop(" in main


def test_idle_timeout_is_thirty_minutes_and_exposed_to_the_ui(client: TestClient) -> None:
    body = client.get("/api/options").json()
    assert body["idle_timeout_seconds"] == 1800
    assert body["default_engine"] == "vllm"
    assert body["default_gpu"] == "T4"
    assert body["default_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert set(body["params"]) == {"vllm", "sglang"}


REQUIRED_IDS = [
    "token-id",
    "token-secret",
    "engine-vllm",
    "engine-sglang",
    "model",
    "custom-model",
    "gpu",
    "gpu-note",
    "params",
    "params-reset",
    "start",
    "stop",
    "gpu-badge",
    "idle",
    "settings-changed",
    "persona",
    "new-chat",
    "opt-tools",
    "opt-json",
    "opt-temp",
    "opt-temp-value",
    "log",
    "composer",
    "input",
    "send",
    "cancel",
    "runs",
    "runs-body",
    "runs-empty",
    "runs-csv",
    "runs-clear",
]


def test_every_element_the_scripts_look_up_exists() -> None:
    html = (STATIC_DIR / "index.html").read_text()
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    for needed in REQUIRED_IDS:
        assert needed in ids, needed
    looked_up = set()
    for path in JS_FILES:
        looked_up |= set(re.findall(r'(?:\$|getElementById)\("([^"]+)"\)', path.read_text()))
    assert looked_up <= ids, looked_up - ids


def test_static_dir_is_inside_the_package() -> None:
    assert Path(STATIC_DIR).is_relative_to(Path(__file__).parent.parent / "src" / "inference_lab")


def test_fonts_are_self_hosted_open_source_and_allowed_by_the_csp(client: TestClient) -> None:
    css = (STATIC_DIR / "app.css").read_text()
    urls = re.findall(r"url\(\"?([^)\"]+)", css)
    assert urls
    for url in urls:
        assert url.startswith("/static/fonts/"), url  # no third-party font hosts
        response = client.get(url)
        assert response.status_code == 200, url
        assert response.content[:4] == b"wOF2"
    assert "SIL OPEN FONT LICENSE" in (STATIC_DIR / "fonts" / "OFL.txt").read_text()
    assert "font-src 'self'" in client.get("/").headers["content-security-policy"]

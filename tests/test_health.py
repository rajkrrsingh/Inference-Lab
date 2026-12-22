from fastapi.testclient import TestClient

from inference_lab import __version__
from inference_lab.app import create_app
from inference_lab.config import Settings


def test_healthz_ok() -> None:
    client = TestClient(create_app(Settings()))
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_docs_hidden_in_prod() -> None:
    client = TestClient(create_app(Settings(environment="prod")))
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_importing_main_works_when_the_project_is_not_installed() -> None:
    """Simulates a PaaS build that installed only dependencies: no src on the path and no
    package metadata. `uvicorn main:app` must still import."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).parent.parent
    code = (
        "import sys, importlib.metadata as m\n"
        "orig = m.version\n"
        "def fake(name):\n"
        "    if name == 'inference-lab': raise m.PackageNotFoundError(name)\n"
        "    return orig(name)\n"
        "m.version = fake\n"
        "sys.path[:] = [p for p in sys.path if 'src' not in p.split('/')[-1:]]\n"
        "import main\n"
        "print(main.app.version)\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(root)!r}); {code}"],
        capture_output=True,
        text=True,
        cwd=root,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-500:]

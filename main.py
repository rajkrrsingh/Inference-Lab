"""Deployment entrypoint: ``uvicorn main:app`` (see Procfile).

All side effects (logging setup, settings from env, app construction) live here,
at the edge, so importing ``inference_lab`` stays side-effect free and testable.
"""

import sys
from pathlib import Path

# Some PaaS builders install only the DEPENDENCIES from uv.lock, not the project itself. Make
# `uvicorn main:app` work either way by putting the src/ layout on the import path.
_SRC = Path(__file__).parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from inference_lab.app import create_app  # noqa: E402
from inference_lab.config import get_settings  # noqa: E402
from inference_lab.logging import configure_logging  # noqa: E402

settings = get_settings()
configure_logging(settings.log_level)
app = create_app(settings)

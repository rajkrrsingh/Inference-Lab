"""Deployment entrypoint: ``uvicorn main:app`` (see Procfile).

All side effects (logging setup, settings from env, app construction) live here,
at the edge, so importing ``shopflow_ai`` stays side-effect free and testable.
"""

from shopflow_ai.app import create_app
from shopflow_ai.config import get_settings
from shopflow_ai.logging import configure_logging

settings = get_settings()
configure_logging(settings.log_level)
app = create_app(settings)

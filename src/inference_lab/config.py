"""12-factor configuration.

SECURITY INVARIANT: there are deliberately NO Modal credential fields here.
Visitors bring their own token per request; the server must never be able to
fall back to a developer token because no such setting exists.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: Literal["dev", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000  # Railway injects PORT; pydantic-settings maps it to `port`.

    # Pinned, overridable without a code change. Verify on a T4 with scripts/smoke_modal.py.
    vllm_version: str = "0.32.0"  # image tag vllm/vllm-openai:v<version>
    sglang_version: str = "0.6.4"  # image tag lmsysorg/sglang:v<version>
    # Modal stops a sandbox after this long with no activity, and always after the lifetime.
    gpu_idle_timeout_seconds: int = 1800
    gpu_max_lifetime_seconds: int = 4 * 3600
    # How long POST /api/gpu/start waits for sandbox creation before answering anyway.
    gpu_start_grace_seconds: float = 15.0

    # Set TRUST_FORWARDED_FOR=true only behind a proxy that appends to X-Forwarded-For
    # (Railway does). Otherwise a client could spoof it to dodge rate limits.
    trust_forwarded_for: bool = False

    @property
    def docs_enabled(self) -> bool:
        return self.environment != "prod"


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Tiny in-memory sliding-window rate limiter. Ephemeral by design (no Redis, no disk).

Single process only: with one uvicorn worker that is exactly right. With more workers each
would keep its own counts, so limits would silently multiply.
"""

import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Limit:
    max_requests: int
    window_seconds: float


LIMITS: dict[str, Limit] = {
    "gpu_start": Limit(5, 600),  # each start can launch a billable GPU on the visitor's account
    "gpu_status": Limit(40, 60),  # 3 s polling = 20/min, with headroom
    "gpu_stop": Limit(10, 60),
    "chat": Limit(30, 60),
}


class RateLimiter:
    def __init__(
        self,
        limits: Mapping[str, Limit] = LIMITS,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self._limits = limits
        self._clock = clock
        self._max_keys = max_keys
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def hit(self, bucket: str, client: str) -> float | None:
        """Record a request. Returns None if allowed, else seconds until it may retry."""
        limit = self._limits[bucket]  # unknown bucket = programmer error: fail loudly
        now = self._clock()
        key = (bucket, client)
        window = self._hits.get(key)
        if window is None:
            if len(self._hits) >= self._max_keys:
                self._evict(now)
            window = self._hits[key] = deque()
        while window and window[0] <= now - limit.window_seconds:
            window.popleft()
        if len(window) >= limit.max_requests:
            return window[0] + limit.window_seconds - now
        window.append(now)
        return None

    def _evict(self, now: float) -> None:
        expired = [
            k
            for k, w in self._hits.items()
            if not w or w[-1] <= now - self._limits[k[0]].window_seconds
        ]
        for k in expired:
            del self._hits[k]
        if len(self._hits) >= self._max_keys:  # still full: drop the oldest-inserted key
            del self._hits[next(iter(self._hits))]

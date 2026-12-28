"""Streaming latency metrics: TTFT, ITL, TPS and latency. Pure logic with an injectable clock.

The SAME code and clock measure every engine, at the edge of the GPU stream, using only what
the OpenAI streaming format gives (chunk arrival times and the `usage` block). Nothing
engine-specific is used, so vLLM and SGLang numbers for the same prompt are comparable.

Definitions (all measured on the server):
- TTFT: request start -> first VISIBLE chunk (content shown to the visitor, or a tool-call
        delta). Text that is generated but discarded (JSON + tools mode) does not count.
- Latency: request start -> last chunk of the last round (end to end, tool rounds included).
- ITL:  mean gap between consecutive chunks, summed over rounds. Gaps are only counted *inside*
        a round, so tool execution and the second request's latency are excluded.
- TPS:  tokens after the first token / generation time (last chunk - first chunk), per round.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Metrics:
    ttft_ms: float | None
    itl_ms: float | None
    tps: float | None
    completion_tokens: int
    total_ms: float
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, float | int | None]:
        def r(value: float | None, digits: int) -> float | None:
            return None if value is None else round(value, digits)

        return {
            "ttft_ms": r(self.ttft_ms, 1),
            "itl_ms": r(self.itl_ms, 1),
            "tps": r(self.tps, 2),
            "completion_tokens": self.completion_tokens,
            "latency_ms": r(self.latency_ms, 1),
            "total_ms": r(self.total_ms, 1),
        }


@dataclass(slots=True)
class _Round:
    first: float | None = None
    last: float | None = None
    chunks: int = 0
    tokens: int | None = None  # from the server's usage block when available


class StreamMetrics:
    """Construct right before sending the first request: that moment is t=0 for TTFT."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._t0 = clock()
        self._rounds: list[_Round] = []
        self._first_visible: float | None = None

    def begin_round(self) -> None:
        self._rounds.append(_Round())

    def on_chunk(self, visible: bool = True) -> None:
        now = self._clock()
        if visible and self._first_visible is None:
            self._first_visible = now
        current = self._rounds[-1]
        if current.first is None:
            current.first = now
        current.last = now
        current.chunks += 1

    def set_round_tokens(self, tokens: int) -> None:
        self._rounds[-1].tokens = tokens

    def snapshot(self) -> Metrics:
        active = [r for r in self._rounds if r.first is not None and r.last is not None]
        total_ms = (self._clock() - self._t0) * 1000
        if not active:
            return Metrics(None, None, None, 0, total_ms)

        first_chunk_at = self._first_visible
        if first_chunk_at is None:
            first_chunk_at = min(r.first for r in active if r.first is not None)
        last_chunk_at = max(r.last for r in active if r.last is not None)
        gen_seconds = sum((r.last or 0.0) - (r.first or 0.0) for r in active)
        gaps = sum(r.chunks - 1 for r in active)
        tokens = [r.tokens if r.tokens is not None else r.chunks for r in active]
        after_first = sum(max(t - 1, 0) for t in tokens)

        itl_ms = gen_seconds / gaps * 1000 if gaps > 0 else None
        tps = after_first / gen_seconds if gen_seconds > 0 and after_first > 0 else None
        return Metrics(
            ttft_ms=(first_chunk_at - self._t0) * 1000,
            itl_ms=itl_ms,
            tps=tps,
            completion_tokens=sum(tokens),
            total_ms=total_ms,
            latency_ms=(last_chunk_at - self._t0) * 1000,
        )

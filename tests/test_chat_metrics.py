import pytest

from inference_lab.chat.metrics import StreamMetrics


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_single_round_ttft_itl_tps() -> None:
    clock = FakeClock()
    m = StreamMetrics(clock)  # request sent at t=0
    m.begin_round()
    for t in (0.5, 0.6, 0.7, 0.8):  # 4 token chunks
        clock.now = t
        m.on_chunk()
    m.set_round_tokens(4)
    clock.now = 1.0

    snap = m.snapshot()
    assert snap.ttft_ms == pytest.approx(500)
    assert snap.itl_ms == pytest.approx(100)  # (0.8-0.5)/3 gaps
    assert snap.tps == pytest.approx(10)  # 3 tokens after the first / 0.3 s
    assert snap.completion_tokens == 4
    assert snap.latency_ms == pytest.approx(800)  # last chunk, not when we stopped
    assert snap.total_ms == pytest.approx(1000)


def test_tool_wait_is_excluded_from_itl_and_tps() -> None:
    clock = FakeClock()
    m = StreamMetrics(clock)

    m.begin_round()  # round 1: the model emits a tool call
    for t in (0.2, 0.3):
        clock.now = t
        m.on_chunk()
    m.set_round_tokens(2)

    clock.now = 5.3  # ...tool executes, second request is sent; not generation time
    m.begin_round()  # round 2: the final answer
    for t in (5.5, 5.6, 5.7):
        clock.now = t
        m.on_chunk()
    m.set_round_tokens(3)

    snap = m.snapshot()
    assert snap.ttft_ms == pytest.approx(200)  # first chunk of the FIRST round
    assert snap.itl_ms == pytest.approx(100)  # (0.1 + 0.2) s over 3 gaps
    assert snap.tps == pytest.approx(10)  # (1 + 2) tokens over 0.3 s
    assert snap.completion_tokens == 5


def test_falls_back_to_chunk_count_without_usage() -> None:
    clock = FakeClock()
    m = StreamMetrics(clock)
    m.begin_round()
    for t in (1.0, 1.1, 1.2):
        clock.now = t
        m.on_chunk()
    snap = m.snapshot()
    assert snap.completion_tokens == 3
    assert snap.tps == pytest.approx(10)  # 2 tokens / 0.2 s


def test_no_chunks_yields_none_not_a_crash() -> None:
    m = StreamMetrics(FakeClock())
    m.begin_round()
    snap = m.snapshot()
    assert (snap.ttft_ms, snap.itl_ms, snap.tps) == (None, None, None)
    assert snap.completion_tokens == 0


def test_single_chunk_has_ttft_but_no_rates() -> None:
    clock = FakeClock()
    m = StreamMetrics(clock)
    m.begin_round()
    clock.now = 0.4
    m.on_chunk()
    snap = m.snapshot()
    assert snap.ttft_ms == pytest.approx(400)
    assert snap.itl_ms is None
    assert snap.tps is None


def test_to_dict_is_json_friendly_and_rounded() -> None:
    clock = FakeClock()
    m = StreamMetrics(clock)
    m.begin_round()
    for t in (0.1234, 0.2345):
        clock.now = t
        m.on_chunk()
    data = m.snapshot().to_dict()
    assert set(data) == {
        "ttft_ms",
        "itl_ms",
        "tps",
        "completion_tokens",
        "latency_ms",
        "total_ms",
    }
    assert data["ttft_ms"] == 123.4
    assert data["latency_ms"] == 234.5


def test_ttft_counts_only_visible_chunks_and_latency_spans_all_rounds() -> None:
    """JSON + tools: a discarded draft is generated but never shown, so it is not TTFT."""
    clock = FakeClock()
    m = StreamMetrics(clock)
    m.begin_round()  # hidden draft
    for t in (0.2, 0.3):
        clock.now = t
        m.on_chunk(visible=False)
    m.begin_round()  # the schema answer the visitor sees
    for t in (1.0, 1.1, 1.2):
        clock.now = t
        m.on_chunk()
    snap = m.snapshot()
    assert snap.ttft_ms == pytest.approx(1000)
    assert snap.latency_ms == pytest.approx(1200)
    assert snap.completion_tokens == 5


def test_ttft_falls_back_to_first_chunk_when_nothing_was_visible() -> None:
    clock = FakeClock()
    m = StreamMetrics(clock)
    m.begin_round()
    clock.now = 0.3
    m.on_chunk(visible=False)
    assert m.snapshot().ttft_ms == pytest.approx(300)

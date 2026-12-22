import pytest

from inference_lab.ratelimit import Limit, RateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def test_blocks_after_limit_and_reports_retry_after(clock: Clock) -> None:
    rl = RateLimiter({"b": Limit(2, 60)}, clock)
    assert rl.hit("b", "1.1.1.1") is None
    clock.now += 10
    assert rl.hit("b", "1.1.1.1") is None
    clock.now += 10
    assert rl.hit("b", "1.1.1.1") == pytest.approx(40)  # oldest hit expires 60 s after t=1000


def test_window_slides_so_requests_are_allowed_again(clock: Clock) -> None:
    rl = RateLimiter({"b": Limit(1, 60)}, clock)
    assert rl.hit("b", "c") is None
    assert rl.hit("b", "c") is not None
    clock.now += 61
    assert rl.hit("b", "c") is None


def test_clients_and_buckets_are_independent(clock: Clock) -> None:
    rl = RateLimiter({"a": Limit(1, 60), "b": Limit(1, 60)}, clock)
    assert rl.hit("a", "x") is None
    assert rl.hit("a", "y") is None  # other client
    assert rl.hit("b", "x") is None  # other bucket
    assert rl.hit("a", "x") is not None


def test_unknown_bucket_fails_loudly(clock: Clock) -> None:
    with pytest.raises(KeyError):
        RateLimiter({}, clock).hit("nope", "x")


def test_memory_is_bounded(clock: Clock) -> None:
    rl = RateLimiter({"b": Limit(5, 60)}, clock, max_keys=3)
    for i in range(50):
        rl.hit("b", f"client-{i}")
    assert len(rl._hits) <= 3

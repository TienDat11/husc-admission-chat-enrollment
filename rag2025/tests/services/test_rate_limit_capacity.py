"""Capacity behaviour of FixedWindowLimiter: NAT traffic, eviction cost, session bucket."""

from __future__ import annotations

import importlib
import time

import pytest

from src.config import constants
from src.services.rate_limit import FixedWindowLimiter, RateLimited


class FakeClock:
    """Deterministic clock for window and throttle assertions."""

    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _per_ip_limit_from_env(monkeypatch: pytest.MonkeyPatch, value: str | None) -> int:
    """Reload constants with RATE_LIMIT_PER_MINUTE set to value (None = unset)."""
    try:
        if value is None:
            monkeypatch.delenv("RATE_LIMIT_PER_MINUTE", raising=False)
        else:
            monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", value)
        return importlib.reload(constants).RATE_LIMIT_PER_MINUTE
    finally:
        monkeypatch.undo()
        importlib.reload(constants)


def test_default_per_ip_limit_is_300_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _per_ip_limit_from_env(monkeypatch, None) == 300


def test_env_override_still_sets_per_ip_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _per_ip_limit_from_env(monkeypatch, "45") == 45


def test_school_nat_100_clients_two_requests_each_is_not_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = FixedWindowLimiter(limit=_per_ip_limit_from_env(monkeypatch, None))
    nat_ip = "203.0.113.7"  # 100 students share one public address
    for _client in range(100):
        for _request in range(2):
            limiter.check(nat_ip)  # must not raise RateLimited


def test_limit_zero_disables_limiting() -> None:
    limiter = FixedWindowLimiter(limit=0)
    for _ in range(1000):
        limiter.check("203.0.113.7")


def test_callable_limit_zero_disables_session_bucket_too() -> None:
    limiter = FixedWindowLimiter(limit=lambda: 0)
    for _ in range(100):
        limiter.check("203.0.113.7", session="sess-A")


def test_check_p99_stays_under_1ms_with_100k_keys() -> None:
    limiter = FixedWindowLimiter(limit=1000, window_s=60.0)
    now = time.monotonic()
    # Seed buckets directly: filling through check() is itself quadratic on the
    # old code and would hide the per-call cost this test measures.
    for i in range(100_000):
        limiter._buckets[f"key-{i}"].append(now)

    samples: list[float] = []
    for i in range(500):
        start = time.perf_counter()
        limiter.check(f"probe-{i % 50}")
        samples.append(time.perf_counter() - start)
    samples.sort()
    p99 = samples[int(len(samples) * 0.99) - 1]
    assert p99 < 0.001, f"p99 check() latency {p99 * 1000:.3f} ms with 100k keys"


def test_student_session_bucket_caps_one_session_at_20_per_minute() -> None:
    clock = FakeClock(1000.0)
    limiter = FixedWindowLimiter(limit=300, window_s=60.0, clock=clock)
    for i in range(20):
        limiter.check(f"198.51.100.{i}", session="sess-A")
    with pytest.raises(RateLimited):
        limiter.check("198.51.100.99", session="sess-A")
    # Another session from the same IP is still within its own budget.
    limiter.check("198.51.100.99", session="sess-B")


def test_eviction_is_throttled_and_still_drops_expired_keys() -> None:
    clock = FakeClock(1000.0)
    limiter = FixedWindowLimiter(limit=5, window_s=10.0, clock=clock)
    eviction_calls: list[float] = []
    real_evict = limiter._evict

    def counting_evict(window_start: float) -> None:
        eviction_calls.append(window_start)
        real_evict(window_start)

    limiter._evict = counting_evict  # type: ignore[method-assign]

    for i in range(500):
        limiter.check(f"old-{i}")
    assert len(eviction_calls) == 1

    clock.now += 1.0  # inside the 5 s throttle window: no further scans
    for i in range(500):
        limiter.check(f"mid-{i}")
    assert len(eviction_calls) == 1

    clock.now += 11.0  # past both the 10 s window and the 5 s throttle
    limiter.check("late")
    assert len(eviction_calls) == 2
    assert set(limiter._buckets) == {"late"}

"""Unit tests for the provider circuit breaker (fake clock, no I/O)."""
from __future__ import annotations

import pytest

from src.services.circuit_breaker import BreakerOpen, CircuitBreaker


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _breaker(clock: FakeClock) -> CircuitBreaker:
    return CircuitBreaker(fail_threshold=5, window_s=30, open_s=20, clock=clock)


def _trip(b: CircuitBreaker) -> None:
    for _ in range(5):
        b.allow()
        b.record(False)


def test_opens_after_five_failures_inside_window() -> None:
    clock = FakeClock()
    b = _breaker(clock)
    for _ in range(4):
        b.allow()
        b.record(False)
    assert b.state == "closed"
    b.allow()
    b.record(False)
    assert b.state == "open"
    with pytest.raises(BreakerOpen):
        b.allow()


def test_failures_outside_window_do_not_accumulate() -> None:
    clock = FakeClock()
    b = _breaker(clock)
    for _ in range(4):
        b.allow()
        b.record(False)
    clock.now += 31
    b.allow()
    b.record(False)
    assert b.state == "closed"


def test_successes_never_open_the_breaker() -> None:
    clock = FakeClock()
    b = _breaker(clock)
    for _ in range(20):
        b.allow()
        b.record(True)
    assert b.state == "closed"


def test_half_open_lets_exactly_one_probe_through() -> None:
    clock = FakeClock()
    b = _breaker(clock)
    _trip(b)
    clock.now += 19.9
    with pytest.raises(BreakerOpen):
        b.allow()
    clock.now += 0.2
    assert b.state == "half_open"
    b.allow()  # the probe
    with pytest.raises(BreakerOpen):
        b.allow()  # a second caller while the probe is in flight


def test_successful_probe_closes_breaker() -> None:
    clock = FakeClock()
    b = _breaker(clock)
    _trip(b)
    clock.now += 20
    b.allow()
    b.record(True)
    assert b.state == "closed"
    b.allow()  # no longer refused


def test_failed_probe_reopens_for_a_full_open_interval() -> None:
    clock = FakeClock()
    b = _breaker(clock)
    _trip(b)
    clock.now += 20
    b.allow()
    b.record(False)
    assert b.state == "open"
    clock.now += 19
    with pytest.raises(BreakerOpen):
        b.allow()
    clock.now += 1
    assert b.state == "half_open"


def test_abandoned_probe_frees_the_half_open_slot() -> None:
    clock = FakeClock()
    b = _breaker(clock)
    _trip(b)
    clock.now += 20
    b.allow()
    b.abandon()
    assert b.state == "half_open"
    b.allow()  # the slot is free again

"""Small thread-safe circuit breaker for outbound provider calls.

closed    -> calls pass; failures inside a sliding window are counted.
open      -> calls are refused with BreakerOpen until open_s has elapsed.
half_open -> exactly one probe call is admitted; its outcome closes or reopens.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Deque


class BreakerOpen(Exception):
    """Raised by CircuitBreaker.allow() while calls are refused."""


class CircuitBreaker:
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(
        self,
        fail_threshold: int = 5,
        window_s: float = 30.0,
        open_s: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.fail_threshold = fail_threshold
        self.window_s = window_s
        self.open_s = open_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: Deque[float] = deque()
        self._state = self.CLOSED
        self._opened_at = 0.0
        self._probe_in_flight = False

    @property
    def state(self) -> str:
        with self._lock:
            self._advance_locked()
            return self._state

    def allow(self) -> None:
        """Admit one call or raise BreakerOpen."""
        with self._lock:
            self._advance_locked()
            if self._state == self.CLOSED:
                return
            if self._state == self.HALF_OPEN and not self._probe_in_flight:
                self._probe_in_flight = True
                return
            raise BreakerOpen(f"circuit {self._state}")

    def record(self, ok: bool) -> None:
        """Report the outcome of a call that was admitted by allow()."""
        with self._lock:
            now = self._clock()
            if self._state == self.HALF_OPEN:
                self._probe_in_flight = False
                if ok:
                    self._state = self.CLOSED
                    self._failures.clear()
                else:
                    self._trip_locked(now)
                return
            if self._state == self.OPEN or ok:
                return
            self._failures.append(now)
            cutoff = now - self.window_s
            while self._failures and self._failures[0] < cutoff:
                self._failures.popleft()
            if len(self._failures) >= self.fail_threshold:
                self._trip_locked(now)

    def abandon(self) -> None:
        """Release an admitted call that was cancelled before it reported an outcome."""
        with self._lock:
            if self._state == self.HALF_OPEN:
                self._probe_in_flight = False

    def _advance_locked(self) -> None:
        if self._state == self.OPEN and self._clock() - self._opened_at >= self.open_s:
            self._state = self.HALF_OPEN
            self._probe_in_flight = False

    def _trip_locked(self, now: float) -> None:
        self._state = self.OPEN
        self._opened_at = now
        self._probe_in_flight = False
        self._failures.clear()

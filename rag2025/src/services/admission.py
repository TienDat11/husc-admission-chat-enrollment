"""Bounded admission for CPU-heavy work: a small in-flight limit plus a short FIFO queue.

Requests beyond `max_inflight` wait in a queue of at most `max_queue` entries for at most
`queue_timeout_s` seconds. Anything else raises `Overloaded` so the API can answer 503
with a Retry-After header instead of piling up on a 2 vCPU origin.
"""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from typing import AsyncIterator


class Overloaded(Exception):
    """The gate is saturated. Carries a Retry-After hint in seconds."""

    def __init__(self, retry_after_s: float) -> None:
        self.retry_after_s = float(retry_after_s)
        super().__init__(f"service overloaded, retry after {self.retry_after_s:g}s")


class AdmissionGate:
    """Limits concurrent work to `max_inflight`, queueing up to `max_queue` callers."""

    def __init__(self, max_inflight: int, max_queue: int, queue_timeout_s: float) -> None:
        if max_inflight < 1:
            raise ValueError("max_inflight must be >= 1")
        if max_queue < 0:
            raise ValueError("max_queue must be >= 0")
        self._max_inflight = max_inflight
        self._max_queue = max_queue
        self._queue_timeout_s = queue_timeout_s
        self._inflight = 0
        self._waiters: deque[asyncio.Future[None]] = deque()

    def try_enter(self) -> bool:
        """Take a slot without waiting. Returns False when none is free or callers are queued.

        Every True return must be paired with `leave()`.
        """
        if self._inflight >= self._max_inflight or self._waiters:
            return False
        self._inflight += 1
        return True

    def leave(self) -> None:
        """Release a slot, handing it straight to the oldest live waiter if there is one."""
        while self._waiters:
            fut = self._waiters.popleft()
            if not fut.done():
                fut.set_result(None)  # slot transfers; in-flight count is unchanged
                return
        self._inflight -= 1

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        if not self.try_enter():
            await self._wait_for_slot()
        try:
            yield
        finally:
            self.leave()

    async def _wait_for_slot(self) -> None:
        if len(self._waiters) >= self._max_queue:
            raise Overloaded(self._queue_timeout_s)
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append(fut)
        try:
            await asyncio.wait_for(fut, self._queue_timeout_s)
        except asyncio.TimeoutError:
            self._abandon(fut)
            raise Overloaded(self._queue_timeout_s) from None
        except asyncio.CancelledError:
            self._abandon(fut)
            raise

    def _abandon(self, fut: asyncio.Future[None]) -> None:
        """Clean up a waiter that gave up; pass on a slot granted in the same instant."""
        if fut.done() and not fut.cancelled():
            self.leave()
            return
        try:
            self._waiters.remove(fut)
        except ValueError:
            pass

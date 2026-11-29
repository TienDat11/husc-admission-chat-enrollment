"""Single-flight: concurrent identical calls share one detached task.

The task runs independently of any single waiter. It is cancelled only when
its last waiter goes away. Exceptions reach every waiter and are never cached.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict


@dataclass
class _Flight:
    task: "asyncio.Future[Any]"
    waiters: int = 0


class SingleFlight:
    def __init__(self) -> None:
        self._flights: Dict[Any, _Flight] = {}

    async def do(self, key: Any, factory: Callable[[], Awaitable[Any]]) -> Any:
        flight = self._flights.get(key)
        if flight is None:
            task = asyncio.ensure_future(factory())
            flight = _Flight(task=task)
            self._flights[key] = flight
            task.add_done_callback(lambda t, k=key, f=flight: self._on_done(k, f, t))
        flight.waiters += 1
        try:
            return await asyncio.shield(flight.task)
        finally:
            flight.waiters -= 1
            if flight.waiters == 0 and not flight.task.done():
                flight.task.cancel()
                self._forget(key, flight)

    def _on_done(self, key: Any, flight: _Flight, task: "asyncio.Future[Any]") -> None:
        if not task.cancelled():
            task.exception()  # mark retrieved even when every waiter left
        self._forget(key, flight)

    def _forget(self, key: Any, flight: _Flight) -> None:
        if self._flights.get(key) is flight:
            del self._flights[key]

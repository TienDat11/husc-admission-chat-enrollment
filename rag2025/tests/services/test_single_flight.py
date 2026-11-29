"""tests/services/test_single_flight.py

SingleFlight collapses concurrent identical work into one factory call.
"""
from __future__ import annotations

import asyncio

import pytest

from src.services.single_flight import SingleFlight


def test_fifty_identical_concurrent_calls_run_factory_once():
    async def main():
        flight = SingleFlight()
        calls = 0
        gate = asyncio.Event()

        async def factory():
            nonlocal calls
            calls += 1
            await gate.wait()
            return "value"

        tasks = [asyncio.create_task(flight.do("k", factory)) for _ in range(50)]
        await asyncio.sleep(0)
        gate.set()
        results = await asyncio.gather(*tasks)
        assert calls == 1
        assert results == ["value"] * 50

    asyncio.run(main())


def test_cancelling_leader_does_not_fail_followers():
    async def main():
        flight = SingleFlight()
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def factory():
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return "ok"

        leader = asyncio.create_task(flight.do("k", factory))
        await started.wait()
        follower = asyncio.create_task(flight.do("k", factory))
        await asyncio.sleep(0)
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        release.set()
        assert await follower == "ok"
        assert calls == 1

    asyncio.run(main())


def test_last_waiter_cancelled_cancels_the_detached_task():
    async def main():
        flight = SingleFlight()
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def factory():
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        waiter = asyncio.create_task(flight.do("k", factory))
        await started.wait()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        await asyncio.wait_for(cancelled.wait(), timeout=2)

    asyncio.run(main())


def test_exception_reaches_all_waiters_and_is_never_cached():
    async def main():
        flight = SingleFlight()
        gate = asyncio.Event()
        calls = 0
        fail = True

        async def factory():
            nonlocal calls
            calls += 1
            await gate.wait()
            if fail:
                raise RuntimeError("boom")
            return "recovered"

        tasks = [asyncio.create_task(flight.do("k", factory)) for _ in range(5)]
        await asyncio.sleep(0)
        gate.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(isinstance(r, RuntimeError) for r in results)
        assert calls == 1

        fail = False
        assert await flight.do("k", factory) == "recovered"
        assert calls == 2

    asyncio.run(main())

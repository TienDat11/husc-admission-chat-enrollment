"""Admission gate and bounded query cache for EmbeddingService.aencode_query.

The real SentenceTransformer is never loaded: the sync encode_query is replaced
by a counting stub that sleeps, so concurrency and cache behaviour are observable.
"""
import asyncio
import time
import threading

import numpy as np
import pytest

from config.settings import RAGSettings
from services.admission import AdmissionGate, Overloaded
from services.embedding import EmbeddingService


def _service_with_stub(delay_s: float = 0.3, **gate_kwargs):
    svc = EmbeddingService(RAGSettings())
    dim = svc.expected_dim
    state = {"calls": 0, "running": 0, "max_running": 0}
    lock = threading.Lock()

    def stub_encode(query: str, *args, **kwargs):
        with lock:
            state["calls"] += 1
            state["running"] += 1
            state["max_running"] = max(state["max_running"], state["running"])
        try:
            time.sleep(delay_s)
            return np.full(dim, 0.5, dtype=np.float32)
        finally:
            with lock:
                state["running"] -= 1

    svc.encode_query = stub_encode  # instance attribute shadows the real method
    if gate_kwargs:
        svc._gate = AdmissionGate(**gate_kwargs)
    return svc, state


def test_twenty_simultaneous_queries_run_one_at_a_time_and_overflow_is_overloaded():
    svc, state = _service_with_stub(delay_s=0.3, max_inflight=1, max_queue=2, queue_timeout_s=2.0)
    queries = [f"câu hỏi số {i}" for i in range(20)]

    async def run():
        return await asyncio.gather(
            *(svc.aencode_query(q) for q in queries), return_exceptions=True
        )

    results = asyncio.run(run())
    overloaded = [r for r in results if isinstance(r, Overloaded)]
    succeeded = [r for r in results if isinstance(r, np.ndarray)]

    assert state["max_running"] == 1, "encoder must never run more than max_inflight at once"
    assert len(overloaded) == 17, "1 running + 2 queued admitted, the other 17 rejected"
    assert len(succeeded) == 3
    assert len(overloaded) + len(succeeded) == 20
    assert all(e.retry_after_s > 0 for e in overloaded)


def test_identical_query_is_served_from_cache_without_encoder_call():
    svc, state = _service_with_stub(delay_s=0.0)

    async def run():
        first = await svc.aencode_query("học phí đại học")
        second = await svc.aencode_query("học phí đại học")
        return first, second

    first, second = asyncio.run(run())

    assert state["calls"] == 1
    np.testing.assert_array_equal(first, second)


def test_cache_key_normalises_case_whitespace_and_unicode_form():
    svc, state = _service_with_stub(delay_s=0.0)

    async def run():
        await svc.aencode_query("Học phí")
        await svc.aencode_query("  HỌC   PHÍ ")

    asyncio.run(run())

    assert state["calls"] == 1


def test_different_generation_misses_the_cache():
    svc, state = _service_with_stub(delay_s=0.0)

    async def run():
        await svc.aencode_query("điểm chuẩn", generation=0)
        await svc.aencode_query("điểm chuẩn", generation=1)

    asyncio.run(run())

    assert state["calls"] == 2


def test_overloaded_carries_retry_after_seconds():
    gate = AdmissionGate(max_inflight=1, max_queue=0, queue_timeout_s=2.0)

    async def run():
        async with gate.slot():
            with pytest.raises(Overloaded) as info:
                async with gate.slot():
                    pass
            return info.value

    err = asyncio.run(run())

    assert isinstance(err.retry_after_s, float)
    assert err.retry_after_s > 0


def test_queued_request_times_out_with_overloaded():
    gate = AdmissionGate(max_inflight=1, max_queue=1, queue_timeout_s=0.05)

    async def holder():
        async with gate.slot():
            await asyncio.sleep(0.5)

    async def waiter():
        await asyncio.sleep(0.01)
        async with gate.slot():
            pass

    async def run():
        task = asyncio.create_task(holder())
        with pytest.raises(Overloaded):
            await waiter()
        await task

    asyncio.run(run())


def test_try_enter_is_non_blocking_and_reports_saturation():
    gate = AdmissionGate(max_inflight=1, max_queue=0, queue_timeout_s=1.0)

    assert gate.try_enter() is True
    assert gate.try_enter() is False
    gate.leave()
    assert gate.try_enter() is True
    gate.leave()


def test_warm_encodes_one_sample_after_loading(monkeypatch):
    svc, state = _service_with_stub(delay_s=0.0)
    monkeypatch.setattr(svc, "_ensure_loaded", lambda: None)

    svc.warm()

    assert state["calls"] == 1

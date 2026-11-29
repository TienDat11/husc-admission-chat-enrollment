"""tests/services/test_query_cache_bounded.py

QueryCache must be a bounded, TTL-limited LRU that never stores a failed,
partial or guard-rail payload, and keeps empty-retrieval answers for a
short negative TTL only.
"""
from __future__ import annotations

import threading

import pytest

from src.services.query_cache import QueryCache


class _Clock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class TestNonStorablePayloads:
    @pytest.mark.parametrize(
        "payload",
        [
            {"status_code": "GENERATION_FAILED", "answer": "x"},
            {"status_reason": "generation_failed", "answer": "x"},
            {"provider": "Fallback(Error)", "answer": "x"},
            {"provider": "Fallback(NoProvider) + season-fallback", "answer": "x"},
            {"partial": True, "answer": "x"},
        ],
    )
    def test_failed_or_partial_payload_never_stored(self, payload):
        cache = QueryCache(ttl_seconds=60)
        cache.set("k", payload)
        assert cache.get("k") is None
        assert len(cache) == 0

    def test_clean_payload_still_stored(self):
        cache = QueryCache(ttl_seconds=60)
        cache.set("k", {"status_code": "SUCCESS", "provider": "gemini", "answer": "x"})
        assert cache.get("k")["answer"] == "x"


class TestBoundedLRU:
    def test_evicts_least_recently_used_at_max(self):
        cache = QueryCache(ttl_seconds=60, max_entries=2)
        cache.set("a", {"answer": "1"})
        cache.set("b", {"answer": "2"})
        assert cache.get("a") == {"answer": "1"}  # refresh a
        cache.set("c", {"answer": "3"})
        assert cache.get("b") is None
        assert cache.get("a") == {"answer": "1"}
        assert cache.get("c") == {"answer": "3"}
        assert len(cache) == 2

    def test_default_max_is_2000(self, monkeypatch):
        monkeypatch.delenv("QUERY_CACHE_MAX", raising=False)
        cache = QueryCache()
        for i in range(2001):
            cache.set(f"k{i}", {"answer": str(i)})
        assert len(cache) == 2000
        assert cache.get("k0") is None
        assert cache.get("k2000") == {"answer": "2000"}

    def test_max_read_from_env(self, monkeypatch):
        monkeypatch.setenv("QUERY_CACHE_MAX", "7")
        cache = QueryCache()
        for i in range(10):
            cache.set(f"k{i}", {"answer": str(i)})
        assert len(cache) == 7

    def test_concurrent_writes_respect_bound(self):
        cache = QueryCache(ttl_seconds=60, max_entries=50)

        def worker(n: int) -> None:
            for i in range(200):
                cache.set(f"{n}-{i}", {"answer": "x"})
                cache.get(f"{n}-{i}")

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(cache) <= 50


class TestTTLAndNegativeCache:
    def test_default_ttl_is_900_seconds(self):
        clock = _Clock()
        cache = QueryCache(clock=clock)
        cache.set("k", {"status_code": "SUCCESS", "answer": "x"})
        clock.now += 899
        assert cache.get("k") is not None
        clock.now += 2
        assert cache.get("k") is None

    @pytest.mark.parametrize("status", ["NO_ACTIVE_RELEASE", "EMPTY_RETRIEVAL"])
    def test_empty_retrieval_negative_ttl_is_60_seconds(self, status):
        clock = _Clock()
        cache = QueryCache(clock=clock)
        cache.set("k", {"status_code": status, "answer": "x"})
        clock.now += 59
        assert cache.get("k") is not None
        clock.now += 2
        assert cache.get("k") is None

    def test_negative_ttl_does_not_apply_to_normal_answers(self):
        clock = _Clock()
        cache = QueryCache(clock=clock)
        cache.set("k", {"status_code": "SUCCESS", "answer": "x"})
        clock.now += 61
        assert cache.get("k") is not None

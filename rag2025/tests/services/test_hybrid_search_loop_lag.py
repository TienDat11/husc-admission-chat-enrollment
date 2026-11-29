"""HybridSearchService.retrieve must not block the event loop.

The sparse arm (BM25 scoring, filter, RRF) is CPU work. Run inline in the
async retrieve(), it stalls every other coroutine on the loop for the whole
query. This test runs a loop-lag probe alongside 20 concurrent retrieve calls
whose BM25 scoring busy-waits 60 ms, and asserts the probe never waits long.
"""
import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from services.hybrid_search import HybridSearchService  # noqa: E402
from services.lancedb_retrieval import RetrievalResult, RetrievedDocument  # noqa: E402


class _StubRetriever:
    """Dense arm stub: records the thread it ran on, returns no dense hits."""

    def __init__(self) -> None:
        self.threads: list = []

    def retrieve(self, query_vector, top_k, metadata_filter):
        self.threads.append(threading.current_thread().name)
        return RetrievalResult(documents=[], confidence=0.0)

    def apply_post_fetch_filters(self, rows, metadata_filter):
        return rows


class _BusyBM25:
    """BM25 stub whose get_scores holds the CPU for 60 ms."""

    def __init__(self, n: int) -> None:
        self._n = n

    def get_scores(self, tokens):
        end = time.perf_counter() + 0.060
        while time.perf_counter() < end:
            pass
        return [1.0] * self._n


def _make_service():
    retriever = _StubRetriever()
    settings = SimpleNamespace(HYBRID_FUSION_DENSE_WEIGHT=1.0, HYBRID_FUSION_SPARSE_WEIGHT=1.0)
    svc = HybridSearchService(retriever, settings=settings)
    docs = [
        RetrievedDocument(
            text=f"hoc phi chunk {i}",
            source="s",
            chunk_id=f"c{i}",
            metadata={},
            score=0.0,
            point_id=None,
        )
        for i in range(3)
    ]
    svc._corpus_docs = docs
    svc._bm25 = _BusyBM25(len(docs))
    return svc, retriever


def test_retrieve_does_not_block_event_loop_under_concurrency():
    svc, _ = _make_service()

    async def probe(lags, stop):
        while not stop.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(0.005)
            lags.append(time.perf_counter() - t0 - 0.005)

    async def main():
        lags: list = []
        stop = asyncio.Event()
        probe_task = asyncio.create_task(probe(lags, stop))
        await asyncio.sleep(0)
        results = await asyncio.gather(
            *(svc.retrieve("hoc phi", [0.0], top_k=5) for _ in range(20))
        )
        stop.set()
        await probe_task
        return max(lags), results

    max_lag, results = asyncio.run(main())
    assert all(r.documents for r in results), "retrieve must still return fused docs"
    assert max_lag < 0.100, f"event loop stalled for {max_lag * 1000:.1f} ms"


def test_retrieve_runs_sync_work_on_cpu_executor():
    svc, retriever = _make_service()

    async def main():
        return await svc.retrieve("hoc phi", [0.0], top_k=5)

    asyncio.run(main())
    assert retriever.threads, "dense arm was never called"
    assert all(name.startswith("cpu-retr") for name in retriever.threads), retriever.threads
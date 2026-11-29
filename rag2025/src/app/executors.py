"""Dedicated executors so CPU-bound work cannot starve the shared thread pools."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

_EMBED_WORKERS = max(1, int(os.getenv("EMBED_WORKERS", "2")))

# Embedding, BM25 scoring, dense search: bounded CPU work.
CPU_EXECUTOR = ThreadPoolExecutor(max_workers=_EMBED_WORKERS, thread_name_prefix="cpu")
# Admin, upload parsing and audit work: must never compete with chat.
IO_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="io")
# Hybrid sparse arm (BM25 + RRF): pure-Python CPU work holds the GIL, so more
# than one worker only adds GIL convoy stalls on the event loop. One is enough.
RETRIEVAL_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cpu-retr")


def shutdown_executors() -> None:
    CPU_EXECUTOR.shutdown(wait=False, cancel_futures=True)
    IO_EXECUTOR.shutdown(wait=False, cancel_futures=True)
    RETRIEVAL_EXECUTOR.shutdown(wait=False, cancel_futures=True)
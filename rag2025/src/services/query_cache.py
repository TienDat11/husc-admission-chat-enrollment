"""Bounded, TTL-limited LRU for /query and /v2 answers.

Only complete, grounded payloads are stored. Failed, partial and guard-rail
payloads are never stored, and empty-retrieval answers get a short negative TTL.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import unicodedata
from collections import OrderedDict
from typing import Any, Callable

_NEGATIVE_TTL_SECONDS = 60
_MAX_QUERY_CHARS = 500
_DEFAULT_MAX_ENTRIES = 2000


class QueryCache:
    # Status payloads that must NEVER be cached: they are guard-rail
    # responses (out-of-scope / PII) that have already been emitted to
    # the user — re-serving from cache would bypass the original
    # rejection and cause cache poisoning.
    _POISONED_STATUSES = frozenset({"NOT_IN_HUSC_SCOPE", "SENSITIVE_PII_DETECTED"})
    # Answers with no retrieved evidence: cached only briefly.
    EMPTY_RETRIEVAL_STATUSES = frozenset({"NO_ACTIVE_RELEASE", "EMPTY_RETRIEVAL"})

    def __init__(
        self,
        ttl_seconds: int = 900,
        max_entries: int | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self._ttl = max(1, ttl_seconds)
        if max_entries is None:
            max_entries = int(os.getenv("QUERY_CACHE_MAX", str(_DEFAULT_MAX_ENTRIES)))
        self._max = max(1, max_entries)
        self._clock = clock
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at < self._clock():
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        if not _is_storable(value, self._POISONED_STATUSES):
            return
        ttl = self._ttl
        if isinstance(value, dict) and value.get("status_code") in self.EMPTY_RETRIEVAL_STATUSES:
            ttl = min(ttl, _NEGATIVE_TTL_SECONDS)
        with self._lock:
            self._store[key] = (self._clock() + ttl, value)
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


def _is_storable(value: Any, poisoned: frozenset[str]) -> bool:
    if not isinstance(value, dict):
        return True
    if value.get("status_code") in poisoned or value.get("status_code") == "GENERATION_FAILED":
        return False
    if value.get("status_reason") == "generation_failed":
        return False
    if value.get("pii_detected") is True or value.get("partial") is True:
        return False
    provider = value.get("provider")
    if isinstance(provider, str) and provider.startswith("Fallback"):
        return False
    return True


def _strip_tail(text: str) -> str:
    end = len(text)
    while end > 0 and (text[end - 1].isspace() or unicodedata.category(text[end - 1]).startswith("P")):
        end -= 1
    return text[:end]


def _normalise_once(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())
    text = _strip_tail(text)[:_MAX_QUERY_CHARS]
    return _strip_tail(text)


def normalise_query(query: str) -> str:
    """NFC + casefold + whitespace collapse + trailing punctuation strip, capped at 500 chars.

    Diacritics are kept. Iterated to a fixed point so the result is idempotent.
    """
    text = query
    for _ in range(8):
        nxt = _normalise_once(text)
        if nxt == text:
            break
        text = nxt
    return text


def make_cache_key(runtime_generation: str, model_id: str, query: str) -> str:
    """sha256 over (runtime generation, model id, normalised query)."""
    payload = json.dumps(
        [str(runtime_generation), str(model_id), normalise_query(query)],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

"""tests/services/test_query_cache_key.py

Cache keys combine runtime generation, model id and a normalised query.
Normalisation folds case and whitespace but must keep diacritics.
"""
from __future__ import annotations

import random
import unicodedata

from src.services.query_cache import QueryCache, make_cache_key, normalise_query


def test_different_runtime_generation_is_a_miss():
    cache = QueryCache(ttl_seconds=60)
    cache.set(make_cache_key("gen-1", "model-a", "Học phí?"), {"answer": "x"})
    assert cache.get(make_cache_key("gen-2", "model-a", "Học phí?")) is None


def test_different_model_id_is_a_miss():
    cache = QueryCache(ttl_seconds=60)
    cache.set(make_cache_key("gen-1", "model-a", "Học phí?"), {"answer": "x"})
    assert cache.get(make_cache_key("gen-1", "model-b", "Học phí?")) is None


def test_case_whitespace_and_trailing_punctuation_share_a_key():
    a = make_cache_key("g", "m", "  Điểm   chuẩn  ngành CNTT?? ")
    b = make_cache_key("g", "m", "điểm chuẩn ngành cntt")
    assert a == b


def test_diacritics_are_not_folded():
    assert make_cache_key("g", "m", "điểm chuẩn") != make_cache_key("g", "m", "diem chuan")
    assert normalise_query("Điểm chuẩn") == unicodedata.normalize("NFC", "điểm chuẩn")


def test_nfc_and_nfd_spellings_share_a_key():
    nfd = unicodedata.normalize("NFD", "Điểm chuẩn")
    assert make_cache_key("g", "m", nfd) == make_cache_key("g", "m", "Điểm chuẩn")


def test_query_is_capped_at_500_characters():
    base = "a" * 500
    assert make_cache_key("g", "m", base) == make_cache_key("g", "m", base + "tail")
    assert len(normalise_query(base + "tail")) <= 500


def test_normalise_is_idempotent_property():
    rng = random.Random(20261130)
    alphabet = list("aAbBđĐéÉệẹ  \t\n.,;:!?()") + ["\u0301", "\u0323", "ß", "İ", "ǅ", "\u00a0"]
    for _ in range(2000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 700)))
        once = normalise_query(s)
        assert normalise_query(once) == once
        assert len(once) <= 500

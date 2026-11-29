"""PrecomputedBM25 must rank exactly like rank_bm25 and be much faster on a big corpus.

rank_bm25's get_scores is a pure-Python loop that holds the GIL. The serving
path precomputes per-term posting arrays once at index build; these tests pin
(a) identical top-10 ordering against rank_bm25 as the reference, ties broken
by ascending document position, and (b) a >= 5x speedup on a 20k-document corpus.
"""
import random
import sys
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from services.bm25_precomputed import PrecomputedBM25  # noqa: E402


def _synthetic_corpus(rng, n_docs, vocab_size, doc_len):
    vocab = [f"tu{i}" for i in range(vocab_size)] + ["a00", "a01", "7480201"]
    weights = [1.0 / (rank + 1) for rank in range(len(vocab))]
    corpus = []
    for _ in range(n_docs):
        length = rng.randint(doc_len // 2, doc_len * 3 // 2)
        corpus.append(rng.choices(vocab, weights=weights, k=length))
    return corpus, vocab


def _top10(scores):
    return np.argsort(-np.asarray(scores), kind="stable")[:10].tolist()


def test_top10_ordering_matches_rank_bm25_on_200_random_queries():
    rng = random.Random(20260)
    corpus, vocab = _synthetic_corpus(rng, n_docs=400, vocab_size=800, doc_len=40)
    reference = BM25Okapi(corpus)
    fast = PrecomputedBM25(reference)

    mismatches = []
    for q in range(200):
        query = rng.choices(vocab + ["oov-token"], k=rng.randint(1, 6))
        ref_scores = reference.get_scores(query)
        fast_scores = fast.get_scores(query)
        assert np.allclose(fast_scores, ref_scores, rtol=0, atol=1e-12)
        if _top10(fast_scores) != _top10(ref_scores):
            mismatches.append((q, query))
    assert not mismatches, mismatches[:3]


def test_precomputed_scoring_is_at_least_5x_faster_on_20k_documents():
    rng = random.Random(7)
    corpus, vocab = _synthetic_corpus(rng, n_docs=20_000, vocab_size=5_000, doc_len=30)
    reference = BM25Okapi(corpus)
    fast = PrecomputedBM25(reference)
    queries = [rng.choices(vocab, k=rng.randint(3, 6)) for _ in range(50)]

    def best_of_three(scorer):
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            for query in queries:
                scorer(query)
            best = min(best, time.perf_counter() - start)
        return best

    ref_time = best_of_three(reference.get_scores)
    fast_time = best_of_three(fast.get_scores)
    assert _top10(fast.get_scores(queries[0])) == _top10(reference.get_scores(queries[0]))
    assert ref_time >= 5 * fast_time, (
        "rank_bm25 %.4fs vs precomputed %.4fs (%.1fx)" % (ref_time, fast_time, ref_time / fast_time)
    )

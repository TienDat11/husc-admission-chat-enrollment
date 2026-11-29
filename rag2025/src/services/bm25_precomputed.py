"""Precomputed BM25 scoring for the sparse arm.

rank_bm25's get_scores() loops over query terms in pure Python and builds a
per-term array from every document's dict. That loop holds the GIL, so on the
serving path it stalls the event loop. PrecomputedBM25 precomputes, once at
index build, each term's posting list as (document positions, BM25
contributions). A query is then a few numpy scatter-adds. The arithmetic and
the accumulation order mirror rank_bm25, so the scores are the same numbers.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi


class PrecomputedBM25:
    def __init__(self, bm25: BM25Okapi) -> None:
        self._corpus_size = int(bm25.corpus_size)
        doc_len = np.array(bm25.doc_len)
        norm = bm25.k1 * (1 - bm25.b + bm25.b * doc_len / bm25.avgdl)

        positions: Dict[str, List[int]] = {}
        freqs: Dict[str, List[float]] = {}
        for pos, doc in enumerate(bm25.doc_freqs):
            for term, tf in doc.items():
                positions.setdefault(term, []).append(pos)
                freqs.setdefault(term, []).append(tf)

        self._postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for term, pos_list in positions.items():
            idf = bm25.idf.get(term) or 0
            if not idf:
                continue
            idx = np.asarray(pos_list, dtype=np.intp)
            q_freq = np.asarray(freqs[term], dtype=np.float64)
            vals = idf * (q_freq * (bm25.k1 + 1) / (q_freq + norm[idx]))
            self._postings[term] = (idx, vals)

    def get_scores(self, query) -> np.ndarray:
        scores = np.zeros(self._corpus_size)
        for term in query:
            posting = self._postings.get(term)
            if posting is not None:
                idx, vals = posting
                scores[idx] += vals
        return scores

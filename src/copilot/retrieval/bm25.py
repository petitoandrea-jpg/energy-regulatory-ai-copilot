"""Pure-Python BM25Okapi lexical retriever for hybrid search and statistical benchmarking."""

from __future__ import annotations

import math
from collections import Counter

from copilot.retrieval.embeddings import tokenize_text


class BM25Index:
    """In-memory BM25Okapi index supporting fast incremental rebuilds."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_ids: list[str] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    def build(self, items: list[tuple[str, str]]) -> None:
        """Build BM25 statistics from a list of (chunk_id, text) pairs."""
        self._doc_ids = []
        self._doc_freqs = []
        self._doc_lengths = []
        df: Counter[str] = Counter()

        for chunk_id, text in items:
            tokens = tokenize_text(text)
            tf = Counter(tokens)
            self._doc_ids.append(chunk_id)
            self._doc_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(self._doc_ids)
        self._avgdl = sum(self._doc_lengths) / n_docs if n_docs else 0.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query: str, allowed_ids: set[str] | None = None) -> dict[str, float]:
        """Score indexed chunks against query tokens using BM25Okapi."""
        if not self._doc_ids or self._avgdl <= 0:
            return {}

        q_tokens = tokenize_text(query)
        if not q_tokens:
            return {}

        scores: dict[str, float] = {}
        for idx, chunk_id in enumerate(self._doc_ids):
            if allowed_ids is not None and chunk_id not in allowed_ids:
                continue
            tf_map = self._doc_freqs[idx]
            dl = self._doc_lengths[idx]
            total = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                total += idf * ((tf * (self.k1 + 1.0)) / denom)
            if total > 0.0:
                scores[chunk_id] = total
        return scores

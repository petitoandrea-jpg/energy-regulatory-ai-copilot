"""Information Retrieval, RAG Faithfulness, and Statistical Significance Metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Compute Recall@K over unique document IDs in the top-K retrieved chunks."""
    if not expected_doc_ids:
        return 1.0
    top_docs = set(retrieved_doc_ids[:k])
    hits = len(top_docs & set(expected_doc_ids))
    return hits / len(set(expected_doc_ids))


def precision_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Compute Precision@K over top-K retrieved chunks."""
    if k <= 0:
        return 0.0
    top_k = retrieved_doc_ids[:k]
    if not top_k:
        return 0.0
    expected = set(expected_doc_ids)
    hits = sum(1 for d in top_k if d in expected)
    return hits / len(top_k)


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    """Compute Reciprocal Rank (RR) of the first relevant document."""
    expected = set(expected_doc_ids)
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Compute binary Normalized Discounted Cumulative Gain (NDCG@K) on deduplicated docs."""
    expected = set(expected_doc_ids)
    if not expected:
        return 1.0

    seen: set[str] = set()
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected and doc_id not in seen:
            dcg += 1.0 / math.log2(idx + 1)
            seen.add(doc_id)

    ideal_hits = min(k, len(expected))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def keyword_fact_coverage(answer: str, required_keywords: list[str]) -> float:
    """Fraction of required ground-truth factual terms present in the generated answer."""
    if not required_keywords:
        return 1.0
    lowered = answer.lower()
    hits = sum(1 for kw in required_keywords if kw.lower() in lowered)
    return hits / len(required_keywords)


def paired_bootstrap_delta(
    scores_a: list[float],
    scores_b: list[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute mean delta (A - B) and 95% paired bootstrap confidence interval."""
    arr_a = np.asarray(scores_a, dtype=float)
    arr_b = np.asarray(scores_b, dtype=float)
    diffs = arr_a - arr_b
    n = len(diffs)
    if n == 0:
        return {
            "mean_delta": 0.0,
            "ci_95_low": 0.0,
            "ci_95_high": 0.0,
            "p_value_one_sided": 1.0,
        }

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[indices].mean(axis=1)

    mean_delta = float(diffs.mean())
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    p_val = float(np.mean(boot_means <= 0.0)) if mean_delta > 0 else 1.0

    return {
        "mean_delta": round(mean_delta, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "p_value_one_sided": round(p_val, 4),
    }

"""Reciprocal Rank Fusion (RRF) for combining dense vector and lexical search rankings."""

from __future__ import annotations


def reciprocal_rank_fusion(
    dense_ranking: list[tuple[str, float]],
    lexical_ranking: list[tuple[str, float]],
    rrf_k: int = 60,
    dense_weight: float = 0.55,
    lexical_weight: float = 0.45,
) -> list[tuple[str, float, float, float]]:
    """Combine dense and lexical rankings using weighted Reciprocal Rank Fusion."""
    dense_scores = {cid: score for cid, score in dense_ranking}
    lexical_scores = {cid: score for cid, score in lexical_ranking}
    fused: dict[str, float] = {}

    for rank, (cid, _) in enumerate(dense_ranking, start=1):
        fused[cid] = fused.get(cid, 0.0) + dense_weight / (rrf_k + rank)

    for rank, (cid, _) in enumerate(lexical_ranking, start=1):
        fused[cid] = fused.get(cid, 0.0) + lexical_weight / (rrf_k + rank)

    max_possible = (dense_weight + lexical_weight) / (rrf_k + 1)
    results = [
        (
            cid,
            round(score / max_possible, 6) if max_possible > 0 else 0.0,
            round(dense_scores.get(cid, 0.0), 6),
            round(lexical_scores.get(cid, 0.0), 6),
        )
        for cid, score in fused.items()
    ]
    results.sort(key=lambda item: (-item[1], -item[2], -item[3], item[0]))
    return results

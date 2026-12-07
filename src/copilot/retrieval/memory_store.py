"""Zero-dependency In-Memory Hybrid Store (Cosine Vector + BM25 + RRF)."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import numpy as np

from copilot.retrieval.bm25 import BM25Index
from copilot.retrieval.fusion import reciprocal_rank_fusion
from copilot.schemas import (
    DocumentChunk,
    DocumentInput,
    IngestResponse,
    RetrievedChunk,
    TelemetryRecord,
)


@dataclass
class _StoredChunk:
    chunk: DocumentChunk
    doc: DocumentInput
    vector: np.ndarray


class InMemoryHybridStore:
    """Thread-safe in-memory hybrid vector + BM25 store for testing and zero-DB mode."""

    def __init__(self) -> None:
        self._docs: dict[str, tuple[DocumentInput, str]] = {}
        self._chunks: dict[str, _StoredChunk] = {}
        self._bm25 = BM25Index()
        self._lock = Lock()

    @property
    def backend_name(self) -> str:
        return "in-memory-hybrid"

    def _rebuild_bm25(self) -> None:
        items = [
            (cid, f"{sc.doc.title} {sc.chunk.content}")
            for cid, sc in self._chunks.items()
        ]
        self._bm25.build(items)

    def upsert_document(
        self,
        doc: DocumentInput,
        content_hash: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> IngestResponse:
        with self._lock:
            existing = self._docs.get(doc.doc_id)
            if existing is not None and existing[1] == content_hash:
                existing_count = sum(
                    1 for sc in self._chunks.values() if sc.doc.doc_id == doc.doc_id
                )
                return IngestResponse(
                    doc_id=doc.doc_id,
                    chunks_indexed=existing_count,
                    content_hash=content_hash,
                    status="unchanged",
                )

            stale_ids = [
                cid for cid, sc in self._chunks.items() if sc.doc.doc_id == doc.doc_id
            ]
            for cid in stale_ids:
                del self._chunks[cid]

            self._docs[doc.doc_id] = (doc, content_hash)
            for chunk, emb in zip(chunks, embeddings, strict=True):
                vec = np.asarray(emb, dtype=np.float32)
                self._chunks[chunk.chunk_id] = _StoredChunk(chunk=chunk, doc=doc, vector=vec)

            self._rebuild_bm25()
            return IngestResponse(
                doc_id=doc.doc_id,
                chunks_indexed=len(chunks),
                content_hash=content_hash,
                status="indexed",
            )

    def _filtered_ids(self, category_filter: str | None) -> set[str]:
        if not category_filter:
            return set(self._chunks.keys())
        target = category_filter.lower()
        return {
            cid
            for cid, sc in self._chunks.items()
            if sc.doc.category.lower() == target
        }

    def _dense_ranking(
        self, query_embedding: list[float], allowed_ids: set[str]
    ) -> list[tuple[str, float]]:
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm <= 1e-12:
            return []

        scored: list[tuple[str, float]] = []
        for cid in allowed_ids:
            sc = self._chunks[cid]
            v_norm = float(np.linalg.norm(sc.vector))
            if v_norm <= 1e-12:
                continue
            sim = float(np.dot(q_vec, sc.vector) / (q_norm * v_norm))
            if sim > 0.0:
                scored.append((cid, sim))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def _lexical_ranking(
        self, query: str, allowed_ids: set[str]
    ) -> list[tuple[str, float]]:
        scores = self._bm25.score(query, allowed_ids=allowed_ids)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))

    def _to_retrieved(
        self,
        cid: str,
        score: float,
        dense_score: float,
        lexical_score: float,
        rank: int,
    ) -> RetrievedChunk:
        sc = self._chunks[cid]
        return RetrievedChunk(
            chunk_id=cid,
            doc_id=sc.doc.doc_id,
            title=sc.doc.title,
            category=sc.doc.category,
            source_authority=sc.doc.source_authority,
            content=sc.chunk.content,
            score=round(score, 6),
            dense_score=round(dense_score, 6),
            lexical_score=round(lexical_score, 6),
            rank=rank,
        )

    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        with self._lock:
            allowed = self._filtered_ids(category_filter)
            ranked = self._dense_ranking(query_embedding, allowed)[:top_k]
            return [
                self._to_retrieved(cid, sim, sim, 0.0, rank)
                for rank, (cid, sim) in enumerate(ranked, start=1)
            ]

    def search_lexical(
        self,
        query: str,
        top_k: int = 5,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        with self._lock:
            allowed = self._filtered_ids(category_filter)
            ranked = self._lexical_ranking(query, allowed)[:top_k]
            return [
                self._to_retrieved(cid, score, 0.0, score, rank)
                for rank, (cid, score) in enumerate(ranked, start=1)
            ]

    def search_hybrid(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        with self._lock:
            allowed = self._filtered_ids(category_filter)
            candidate_k = max(top_k * 4, 20)
            dense_ranked = self._dense_ranking(query_embedding, allowed)[:candidate_k]
            lex_ranked = self._lexical_ranking(query, allowed)[:candidate_k]
            fused = reciprocal_rank_fusion(dense_ranked, lex_ranked, rrf_k=rrf_k)[:top_k]
            return [
                self._to_retrieved(cid, f_score, d_score, l_score, rank)
                for rank, (cid, f_score, d_score, l_score) in enumerate(fused, start=1)
            ]

    def record_telemetry(self, entry: TelemetryRecord) -> None:
        _ = entry

    def stats(self) -> tuple[int, int]:
        with self._lock:
            return len(self._docs), len(self._chunks)

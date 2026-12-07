"""Abstract VectorStore protocol supporting both PostgreSQL+pgvector and InMemory backends."""

from __future__ import annotations

from typing import Protocol

from copilot.schemas import (
    DocumentChunk,
    DocumentInput,
    IngestResponse,
    RetrievedChunk,
    TelemetryRecord,
)


class VectorStoreProtocol(Protocol):
    """Repository interface for document chunk storage and hybrid search."""

    @property
    def backend_name(self) -> str:
        ...

    def upsert_document(
        self,
        doc: DocumentInput,
        content_hash: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> IngestResponse:
        ...

    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        ...

    def search_lexical(
        self,
        query: str,
        top_k: int = 5,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        ...

    def search_hybrid(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        ...

    def record_telemetry(self, entry: TelemetryRecord) -> None:
        ...

    def stats(self) -> tuple[int, int]:
        """Return (document_count, chunk_count)."""
        ...

"""High-level retrieval service coordinating ingestion, embedding, and search modes."""

from __future__ import annotations

from pathlib import Path

from copilot.ingestion.chunker import chunk_document, compute_sha256
from copilot.ingestion.loader import load_corpus_directory
from copilot.retrieval.embeddings import EmbeddingProvider
from copilot.retrieval.store_base import VectorStoreProtocol
from copilot.schemas import DocumentInput, IngestResponse, RetrievalMode, RetrievedChunk


class RetrievalService:
    """Coordinates document chunking, embedding, idempotent storage, and search."""

    def __init__(
        self,
        store: VectorStoreProtocol,
        embedder: EmbeddingProvider,
        chunk_size_chars: int = 650,
        chunk_overlap_chars: int = 120,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.chunk_size_chars = chunk_size_chars
        self.chunk_overlap_chars = chunk_overlap_chars
        self.rrf_k = rrf_k

    def ingest_document(self, doc: DocumentInput) -> IngestResponse:
        """Chunk, embed, and idempotently upsert a single document."""
        content_hash = compute_sha256(f"{doc.title}\n{doc.content}")
        chunks = chunk_document(
            doc,
            chunk_size_chars=self.chunk_size_chars,
            chunk_overlap_chars=self.chunk_overlap_chars,
        )
        embeddings = self.embedder.embed_texts([f"{doc.title}\n{c.content}" for c in chunks])
        return self.store.upsert_document(doc, content_hash, chunks, embeddings)

    def ingest_corpus_directory(self, corpus_dir: Path) -> list[IngestResponse]:
        """Bootstrap the store from all Markdown documents inside corpus_dir."""
        docs = load_corpus_directory(corpus_dir)
        return [self.ingest_document(doc) for doc in docs]

    def search(
        self,
        query: str,
        top_k: int = 4,
        mode: RetrievalMode = "hybrid",
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks using hybrid RRF, dense cosine, or lexical BM25/FTS."""
        if mode == "lexical":
            return self.store.search_lexical(
                query=query, top_k=top_k, category_filter=category_filter
            )
        query_emb = self.embedder.embed_query(query)
        if mode == "dense":
            return self.store.search_dense(
                query_embedding=query_emb, top_k=top_k, category_filter=category_filter
            )
        return self.store.search_hybrid(
            query=query,
            query_embedding=query_emb,
            top_k=top_k,
            rrf_k=self.rrf_k,
            category_filter=category_filter,
        )

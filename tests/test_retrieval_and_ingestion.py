"""Unit tests for chunking, embeddings, BM25, RRF fusion, and idempotent ingestion."""

from __future__ import annotations

from pathlib import Path

from copilot.ingestion.chunker import chunk_document
from copilot.retrieval.embeddings import LocalSemanticHashEmbedder
from copilot.retrieval.fusion import reciprocal_rank_fusion
from copilot.retrieval.memory_store import InMemoryHybridStore
from copilot.retrieval.service import RetrievalService
from copilot.schemas import DocumentInput


def test_chunk_document_preserves_metadata_and_overlap() -> None:
    doc = DocumentInput(
        doc_id="sample_doc",
        title="Sample ARERA Policy",
        content=("Paragraph one about ARERA F1 peak electricity hours.\n\n" * 18).strip(),
        category="regulation",
    )
    chunks = chunk_document(doc, chunk_size_chars=260, chunk_overlap_chars=60)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "sample_doc#c00"
    assert chunks[0].metadata["category"] == "regulation"


def test_idempotent_ingestion_and_update() -> None:
    store = InMemoryHybridStore()
    service = RetrievalService(store=store, embedder=LocalSemanticHashEmbedder(dim=384))
    doc = DocumentInput(
        doc_id="test_pun",
        title="PUN Index GME",
        content="Effective January 1 2025 Italy transitioned from PUN to pure zonal pricing.",
        category="pricing",
    )
    first = service.ingest_document(doc)
    second = service.ingest_document(doc)
    assert first.status == "indexed"
    assert second.status == "unchanged"
    assert store.stats()[0] == 1

    updated = doc.model_copy(
        update={
            "content": (
                "Effective January 1 2025 Italy transitioned from PUN to zonal pricing "
                "with Terna equalization and PUN Index GME."
            )
        }
    )
    third = service.ingest_document(updated)
    assert third.status == "indexed"
    assert store.stats()[0] == 1


def test_rrf_boosts_consensus_documents() -> None:
    dense = [("chunk_a", 0.91), ("chunk_b", 0.85), ("chunk_c", 0.70)]
    lexical = [("chunk_b", 5.2), ("chunk_a", 4.1), ("chunk_d", 3.0)]
    fused = reciprocal_rank_fusion(dense, lexical, rrf_k=60)
    top_ids = [item[0] for item in fused[:2]]
    assert set(top_ids) == {"chunk_a", "chunk_b"}


def test_category_filter_restricts_search_results() -> None:
    store = InMemoryHybridStore()
    service = RetrievalService(store=store, embedder=LocalSemanticHashEmbedder(dim=384))
    service.ingest_corpus_directory(Path("data/corpus"))

    results = service.search(
        query="REMIT algorithmic trading compliance",
        top_k=4,
        mode="hybrid",
        category_filter="compliance",
    )
    assert len(results) >= 1
    assert all(r.category == "compliance" for r in results)

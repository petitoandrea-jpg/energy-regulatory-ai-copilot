"""Live PostgreSQL 16 + pgvector integration tests (auto-skipped if DATABASE_URL is unset)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from copilot.config import Settings
from copilot.generation.llm import ExtractiveGroundedLLM
from copilot.generation.rag_pipeline import RAGPipeline
from copilot.observability.telemetry import TelemetryTracker
from copilot.retrieval.embeddings import LocalSemanticHashEmbedder
from copilot.retrieval.pgvector_store import PgVectorStore
from copilot.retrieval.service import RetrievalService
from copilot.schemas import QueryRequest


@pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="Requires live PostgreSQL 16 + pgvector DATABASE_URL",
)
def test_pgvector_idempotent_ingest_and_hybrid_search() -> None:
    dsn = os.environ["DATABASE_URL"]
    store = PgVectorStore(dsn)
    store.ensure_schema(Path("sql/001_init_pgvector.sql"))

    service = RetrievalService(store=store, embedder=LocalSemanticHashEmbedder(dim=384))
    first_pass = service.ingest_corpus_directory(Path("data/corpus"))
    second_pass = service.ingest_corpus_directory(Path("data/corpus"))

    assert len(first_pass) == 10
    assert all(r.status == "unchanged" for r in second_pass)

    doc_count, chunk_count = store.stats()
    assert doc_count == 10
    assert chunk_count >= 15

    rag = RAGPipeline(
        retrieval=service,
        llm=ExtractiveGroundedLLM(),
        telemetry=TelemetryTracker(),
        min_confidence_threshold=Settings.from_env().min_confidence_threshold,
    )
    resp = rag.run(
        QueryRequest(
            question="When does the GME MGP day-ahead gate close and what are SDAC price limits?",
            top_k=4,
            retrieval_mode="hybrid",
        )
    )
    assert resp.guardrail.grounded is True
    assert any(c.doc_id == "gme_spot_markets" for c in resp.citations)

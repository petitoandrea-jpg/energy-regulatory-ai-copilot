"""Application service container wiring config, storage, embeddings, RAG, and agent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from copilot.agent.workflow import EnergyCopilotAgent
from copilot.config import Settings
from copilot.generation.llm import ExtractiveGroundedLLM, LLMProvider, OpenAICompatibleLLM
from copilot.generation.rag_pipeline import RAGPipeline
from copilot.observability.logging import get_logger
from copilot.observability.telemetry import TelemetryTracker
from copilot.retrieval.embeddings import (
    EmbeddingProvider,
    HashedLexicalEmbedder,
    OpenAIEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from copilot.retrieval.memory_store import InMemoryHybridStore
from copilot.retrieval.pgvector_store import PgVectorStore
from copilot.retrieval.service import RetrievalService
from copilot.retrieval.store_base import VectorStoreProtocol

logger = get_logger("copilot.dependencies")


@dataclass
class ServiceContainer:
    """Holds initialized singleton services for the FastAPI application."""

    settings: Settings
    store: VectorStoreProtocol
    embedder: EmbeddingProvider
    retrieval: RetrievalService
    llm: LLMProvider
    telemetry: TelemetryTracker
    rag_pipeline: RAGPipeline
    agent: EnergyCopilotAgent


def create_service_container(
    settings: Settings | None = None,
    bootstrap_corpus: bool = True,
) -> ServiceContainer:
    """Build and wire all runtime dependencies with graceful fallback to in-memory mode."""
    cfg = settings or Settings.from_env()

    embedder: EmbeddingProvider
    if cfg.embedding_provider == "openai" and cfg.openai_api_key:
        embedder = OpenAIEmbeddingProvider(
            api_key=cfg.openai_api_key,
            model=cfg.openai_embedding_model,
            base_url=cfg.openai_base_url,
            dim=cfg.vector_dim,
        )
    elif cfg.embedding_provider == "sentence-transformers":
        embedder = SentenceTransformerEmbeddingProvider(
            model_name=cfg.st_model, dim=cfg.vector_dim
        )
    else:
        embedder = HashedLexicalEmbedder(dim=cfg.vector_dim)

    store: VectorStoreProtocol
    if cfg.database_url:
        pg_store = PgVectorStore(cfg.database_url)
        sql_path = Path("sql/001_init_pgvector.sql")
        if sql_path.exists():
            pg_store.ensure_schema(sql_path)
        store = pg_store
    else:
        store = InMemoryHybridStore()

    llm: LLMProvider
    if cfg.llm_provider == "openai" and cfg.openai_api_key:
        llm = OpenAICompatibleLLM(
            api_key=cfg.openai_api_key,
            model=cfg.llm_model,
            base_url=cfg.openai_base_url,
        )
    else:
        llm = ExtractiveGroundedLLM()

    telemetry = TelemetryTracker()
    retrieval = RetrievalService(
        store=store,
        embedder=embedder,
        chunk_size_chars=cfg.chunk_size_chars,
        chunk_overlap_chars=cfg.chunk_overlap_chars,
        rrf_k=cfg.rrf_k,
    )

    if bootstrap_corpus and cfg.corpus_dir.exists():
        results = retrieval.ingest_corpus_directory(cfg.corpus_dir)
        logger.info(
            "Corpus bootstrap completed",
            extra={
                "extra_fields": {
                    "backend": store.backend_name,
                    "documents_processed": len(results),
                }
            },
        )

    rag_pipeline = RAGPipeline(
        retrieval=retrieval,
        llm=llm,
        telemetry=telemetry,
        min_confidence_threshold=cfg.min_confidence_threshold,
    )
    agent = EnergyCopilotAgent(rag_pipeline=rag_pipeline)

    return ServiceContainer(
        settings=cfg,
        store=store,
        embedder=embedder,
        retrieval=retrieval,
        llm=llm,
        telemetry=telemetry,
        rag_pipeline=rag_pipeline,
        agent=agent,
    )

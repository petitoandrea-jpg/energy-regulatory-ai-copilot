"""FastAPI microservice for the Energy & Regulatory AI Copilot."""

from __future__ import annotations

import os
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from copilot.api.dependencies import ServiceContainer, create_service_container
from copilot.config import Settings
from copilot.observability.logging import get_logger
from copilot.schemas import (
    AgentRequest,
    AgentResponse,
    DocumentInput,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    TelemetrySummary,
)

logger = get_logger("copilot.api")


def require_ingest_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Protect the ingestion endpoint when INGEST_API_KEY is set (open otherwise: demo only)."""
    expected = os.getenv("INGEST_API_KEY")
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ALLOW_ORIGINS", "*")
    return [origin.strip() for origin in raw.split(",") if origin.strip()] or ["*"]


def create_app(
    settings: Settings | None = None,
    bootstrap_corpus: bool = True,
) -> FastAPI:
    """Application factory creating a fully wired FastAPI instance."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = create_service_container(
            settings=settings,
            bootstrap_corpus=bootstrap_corpus,
        )
        yield

    app = FastAPI(
        title="Energy & Regulatory AI Copilot API",
        description=(
            "RAG & Agentic AI portfolio project for the Italian Electricity Market "
            "(ARERA, GME, Terna, REMIT) powered by FastAPI, PostgreSQL 16 + pgvector Hybrid "
            "Search (HNSW + Full-Text RRF), deterministic financial tools, hallucination "
            "guardrails, and statistical CI evaluation."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_tracing_middleware(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    def _get_container(request: Request) -> ServiceContainer:
        return request.app.state.container

    @app.get("/health", tags=["System"])
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok", "service": "energy-regulatory-ai-copilot", "version": "1.0.0"}

    @app.get("/ready", tags=["System"])
    async def ready(request: Request) -> dict[str, Any]:
        """Readiness probe reporting vector backend health and indexed corpus counts."""
        container = _get_container(request)
        doc_count, chunk_count = container.store.stats()
        return {
            "status": "ready",
            "storage_backend": container.store.backend_name,
            "llm_model": container.llm.model_name,
            "indexed_documents": doc_count,
            "indexed_chunks": chunk_count,
        }

    @app.post(
        "/api/v1/documents/ingest",
        response_model=IngestResponse,
        tags=["Ingestion"],
        dependencies=[Depends(require_ingest_key)],
    )
    async def ingest_document(payload: DocumentInput, request: Request) -> IngestResponse:
        """Chunk, embed, and idempotently upsert a regulatory document via SHA-256 hashing."""
        container = _get_container(request)
        return container.retrieval.ingest_document(payload)

    @app.post("/api/v1/query", response_model=QueryResponse, tags=["RAG"])
    async def query_copilot(payload: QueryRequest, request: Request) -> QueryResponse:
        """Run Hybrid Search (Vector + Lexical RRF), Hallucination Guardrails, and Cited RAG."""
        container = _get_container(request)
        return container.rag_pipeline.run(payload, endpoint="/api/v1/query")

    @app.post("/api/v1/agent/ask", response_model=AgentResponse, tags=["Agentic Workflow"])
    async def ask_agent(payload: AgentRequest, request: Request) -> AgentResponse:
        """Run stateful multi-step Agent combining Regulatory RAG with deterministic tools."""
        container = _get_container(request)
        return container.agent.run(payload)

    @app.get("/api/v1/metrics/telemetry", response_model=TelemetrySummary, tags=["Observability"])
    async def get_telemetry(request: Request) -> TelemetrySummary:
        """Return aggregated LLMOps metrics (p50/p95 latency, grounding rate, token cost)."""
        container = _get_container(request)
        doc_count, chunk_count = container.store.stats()
        return container.telemetry.summarize(
            storage_backend=container.store.backend_name,
            indexed_documents=doc_count,
            indexed_chunks=chunk_count,
        )

    return app


app = create_app()

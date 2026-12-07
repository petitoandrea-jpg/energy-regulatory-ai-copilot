"""Strict Pydantic v2 data contracts for ingestion, retrieval, RAG, agents, and telemetry."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid", "dense", "lexical"]


class DocumentInput(BaseModel):
    """Payload to ingest a regulatory or market document."""

    doc_id: str = Field(..., min_length=2, max_length=128, pattern=r"^[a-zA-Z0-9_\-]+$")
    title: str = Field(..., min_length=3, max_length=300)
    content: str = Field(..., min_length=20)
    source_authority: str = Field(default="ARERA / GME", max_length=200)
    category: str = Field(default="regulation", max_length=64)
    effective_date: str | None = Field(default=None, max_length=32)
    language: str = Field(default="en", max_length=16)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """Normalized text chunk with deterministic content hash."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    token_count: int
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    """Result returned after idempotent document ingestion."""

    doc_id: str
    chunks_indexed: int
    content_hash: str
    status: Literal["indexed", "unchanged"]


class RetrievedChunk(BaseModel):
    """Ranked chunk returned by dense, lexical, or hybrid RRF retrieval."""

    chunk_id: str
    doc_id: str
    title: str
    category: str
    source_authority: str
    content: str
    score: float
    dense_score: float = 0.0
    lexical_score: float = 0.0
    rank: int = 1


class Citation(BaseModel):
    """Verified inline citation linking an answer claim to a retrieved chunk."""

    citation_tag: str
    chunk_id: str
    doc_id: str
    title: str
    source_authority: str
    relevance_score: float
    excerpt: str


class GuardrailReport(BaseModel):
    """Output of grounding, citation validity, and abstention checks."""

    confidence_score: float
    grounded: bool
    abstained: bool
    citation_validity_rate: float
    reason: str


class QueryRequest(BaseModel):
    """Request body for POST /api/v1/query."""

    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    retrieval_mode: RetrievalMode = Field(default="hybrid")
    category_filter: str | None = Field(default=None, max_length=64)


class QueryResponse(BaseModel):
    """Grounded RAG response with citations, guardrail report, and latency trace."""

    trace_id: str
    question: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    guardrail: GuardrailReport
    retrieval_mode: RetrievalMode
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


class AgentStep(BaseModel):
    """Single inspectable reasoning/tool step inside the stateful agent graph."""

    step_number: int
    node: Literal["plan", "tool_call", "verify", "synthesize"]
    tool_name: str | None = None
    summary: str
    tool_input: dict[str, Any] | None = None
    tool_output: dict[str, Any] | None = None
    latency_ms: float


class AgentRequest(BaseModel):
    """Request body for POST /api/v1/agent/ask."""

    question: str = Field(..., min_length=3, max_length=1200)
    fixed_tariff_eur_mwh: float | None = Field(default=None, gt=0, le=1000)
    f1_price_eur_mwh: float | None = Field(default=None, ge=-500, le=4000)
    f2_price_eur_mwh: float | None = Field(default=None, ge=-500, le=4000)
    f3_price_eur_mwh: float | None = Field(default=None, ge=-500, le=4000)
    imbalance_buffer_eur_mwh: float = Field(default=4.5, ge=0, le=100)
    local_iso_timestamp: str | None = Field(default=None)
    is_public_holiday: bool = Field(default=False)


class AgentResponse(BaseModel):
    """Structured response from the multi-step EnergyCopilotAgent."""

    trace_id: str
    question: str
    intent: str
    answer: str
    citations: list[Citation]
    quantitative_result: dict[str, Any] | None = None
    steps: list[AgentStep]
    grounded: bool
    abstained: bool
    total_latency_ms: float


class TelemetryRecord(BaseModel):
    """Single query telemetry entry for LLMOps monitoring."""

    trace_id: str
    endpoint: str
    query_text: str
    retrieval_mode: str
    top_k: int
    retrieved_chunks: int
    grounded: bool
    abstained: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TelemetrySummary(BaseModel):
    """Aggregated operational telemetry snapshot."""

    total_requests: int
    grounded_rate: float
    abstention_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_estimated_cost_usd: float
    storage_backend: str
    indexed_documents: int
    indexed_chunks: int

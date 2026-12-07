"""End-to-end RAG pipeline connecting Retrieval, Guardrails, Generation, and Telemetry."""

from __future__ import annotations

import time
import uuid

from copilot.generation.guardrails import (
    compute_retrieval_confidence,
    verify_answer_grounding,
)
from copilot.generation.llm import LLMProvider
from copilot.observability.telemetry import TelemetryTracker
from copilot.retrieval.service import RetrievalService
from copilot.schemas import (
    GuardrailReport,
    QueryRequest,
    QueryResponse,
    TelemetryRecord,
)

ABSTENTION_MESSAGE = (
    "I cannot provide a verified answer because the indexed Italian electricity market "
    "and ARERA regulatory knowledge base does not contain sufficient supporting evidence "
    "for this question."
)


class RAGPipeline:
    """Orchestrates retrieval, hallucination guardrails, grounded generation, and telemetry."""

    def __init__(
        self,
        retrieval: RetrievalService,
        llm: LLMProvider,
        telemetry: TelemetryTracker,
        min_confidence_threshold: float = 0.36,
    ) -> None:
        self.retrieval = retrieval
        self.llm = llm
        self.telemetry = telemetry
        self.min_confidence_threshold = min_confidence_threshold

    def run(self, request: QueryRequest, endpoint: str = "/api/v1/query") -> QueryResponse:
        """Execute a complete grounded RAG query and record operational telemetry."""
        t0 = time.perf_counter()
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"

        chunks = self.retrieval.search(
            query=request.question,
            top_k=request.top_k,
            mode=request.retrieval_mode,
            category_filter=request.category_filter,
        )

        confidence = compute_retrieval_confidence(request.question, chunks)
        if confidence < self.min_confidence_threshold or not chunks:
            answer = ABSTENTION_MESSAGE
            prompt_tokens = TelemetryTracker.estimate_tokens(request.question)
            completion_tokens = TelemetryTracker.estimate_tokens(answer)
            guardrail = GuardrailReport(
                confidence_score=confidence,
                grounded=False,
                abstained=True,
                citation_validity_rate=1.0,
                reason=(
                    f"Abstained prior to generation: confidence ({confidence:.2f}) < "
                    f"threshold ({self.min_confidence_threshold:.2f})."
                ),
            )
            citations = []
        else:
            answer, prompt_tokens, completion_tokens = self.llm.generate_grounded_answer(
                question=request.question,
                chunks=chunks,
            )
            guardrail, citations = verify_answer_grounding(
                question=request.question,
                answer=answer,
                chunks=chunks,
                min_confidence=self.min_confidence_threshold,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cost_usd = TelemetryTracker.estimate_cost_usd(prompt_tokens, completion_tokens)

        rec = TelemetryRecord(
            trace_id=trace_id,
            endpoint=endpoint,
            query_text=request.question,
            retrieval_mode=request.retrieval_mode,
            top_k=request.top_k,
            retrieved_chunks=len(chunks),
            grounded=guardrail.grounded,
            abstained=guardrail.abstained,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=cost_usd,
        )
        self.telemetry.record(rec)
        self.retrieval.store.record_telemetry(rec)

        return QueryResponse(
            trace_id=trace_id,
            question=request.question,
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            guardrail=guardrail,
            retrieval_mode=request.retrieval_mode,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=cost_usd,
        )

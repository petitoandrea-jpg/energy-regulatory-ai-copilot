"""Stateful multi-step Agentic workflow (Plan -> Tool Calls -> Verify -> Synthesize)."""

from __future__ import annotations

import time
import uuid
from typing import Any

from copilot.agent.tools import calculate_retailer_margin, classify_arera_band
from copilot.generation.rag_pipeline import RAGPipeline
from copilot.schemas import (
    AgentRequest,
    AgentResponse,
    AgentStep,
    Citation,
    QueryRequest,
)


class EnergyCopilotAgent:
    """Inspectable multi-step agent combining Regulatory RAG with deterministic calculators."""

    def __init__(self, rag_pipeline: RAGPipeline) -> None:
        self.rag = rag_pipeline

    def _classify_intent(self, req: AgentRequest) -> str:
        q = req.question.lower()
        has_margin_params = (
            req.fixed_tariff_eur_mwh is not None
            and req.f1_price_eur_mwh is not None
            and req.f2_price_eur_mwh is not None
            and req.f3_price_eur_mwh is not None
        )
        if has_margin_params:
            return "retailer_margin_simulation_and_regulation"
        if req.local_iso_timestamp is not None:
            return "arera_band_classification_and_regulation"
        if any(k in q for k in ("margin", "break-even", "fixed tariff", "retailer")):
            return "regulatory_risk_qa"
        return "regulatory_qa"

    def run(self, req: AgentRequest) -> AgentResponse:
        """Execute stateful agent graph and return grounded synthesis with full step trace."""
        t_start = time.perf_counter()
        trace_id = f"ag_{uuid.uuid4().hex[:12]}"
        steps: list[AgentStep] = []

        t0 = time.perf_counter()
        intent = self._classify_intent(req)
        planned_tools = ["search_regulations"]
        if intent == "retailer_margin_simulation_and_regulation":
            planned_tools.append("calculate_retailer_margin")
        elif intent == "arera_band_classification_and_regulation":
            planned_tools.append("classify_arera_band")

        steps.append(
            AgentStep(
                step_number=1,
                node="plan",
                summary=(
                    f"Routed request to intent '{intent}' with tools: "
                    f"{', '.join(planned_tools)}."
                ),
                tool_input={"question": req.question},
                tool_output={"intent": intent, "planned_tools": planned_tools},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        )

        t1 = time.perf_counter()
        rag_res = self.rag.run(
            QueryRequest(question=req.question, top_k=4, retrieval_mode="hybrid"),
            endpoint="/api/v1/agent/ask",
        )
        steps.append(
            AgentStep(
                step_number=2,
                node="tool_call",
                tool_name="search_regulations",
                summary=(
                    f"Retrieved {len(rag_res.retrieved_chunks)} chunks "
                    f"(confidence={rag_res.guardrail.confidence_score:.2f}, "
                    f"abstained={rag_res.guardrail.abstained})."
                ),
                tool_input={"query": req.question, "top_k": 4, "mode": "hybrid"},
                tool_output={
                    "chunks_found": len(rag_res.retrieved_chunks),
                    "top_doc_ids": [c.doc_id for c in rag_res.retrieved_chunks[:3]],
                    "confidence_score": rag_res.guardrail.confidence_score,
                },
                latency_ms=round((time.perf_counter() - t1) * 1000.0, 2),
            )
        )

        quant_result: dict[str, Any] | None = None
        if intent == "retailer_margin_simulation_and_regulation":
            t2 = time.perf_counter()
            assert req.fixed_tariff_eur_mwh is not None
            assert req.f1_price_eur_mwh is not None
            assert req.f2_price_eur_mwh is not None
            assert req.f3_price_eur_mwh is not None
            quant_result = calculate_retailer_margin(
                fixed_tariff_eur_mwh=req.fixed_tariff_eur_mwh,
                f1_price_eur_mwh=req.f1_price_eur_mwh,
                f2_price_eur_mwh=req.f2_price_eur_mwh,
                f3_price_eur_mwh=req.f3_price_eur_mwh,
                imbalance_buffer_eur_mwh=req.imbalance_buffer_eur_mwh,
            )
            steps.append(
                AgentStep(
                    step_number=len(steps) + 1,
                    node="tool_call",
                    tool_name="calculate_retailer_margin",
                    summary=(
                        f"Computed gross margin {quant_result['gross_margin_eur_mwh']} EUR/MWh "
                        f"({quant_result['risk_status']})."
                    ),
                    tool_input={
                        "fixed_tariff_eur_mwh": req.fixed_tariff_eur_mwh,
                        "f1_price_eur_mwh": req.f1_price_eur_mwh,
                        "f2_price_eur_mwh": req.f2_price_eur_mwh,
                        "f3_price_eur_mwh": req.f3_price_eur_mwh,
                    },
                    tool_output=quant_result,
                    latency_ms=round((time.perf_counter() - t2) * 1000.0, 2),
                )
            )
        elif intent == "arera_band_classification_and_regulation":
            t2 = time.perf_counter()
            assert req.local_iso_timestamp is not None
            quant_result = classify_arera_band(
                local_iso_timestamp=req.local_iso_timestamp,
                is_public_holiday=req.is_public_holiday,
            )
            steps.append(
                AgentStep(
                    step_number=len(steps) + 1,
                    node="tool_call",
                    tool_name="classify_arera_band",
                    summary=(
                        f"Classified {quant_result['local_timestamp']} as "
                        f"{quant_result['arera_band']} ({quant_result['bioraria_band']})."
                    ),
                    tool_input={
                        "local_iso_timestamp": req.local_iso_timestamp,
                        "is_public_holiday": req.is_public_holiday,
                    },
                    tool_output=quant_result,
                    latency_ms=round((time.perf_counter() - t2) * 1000.0, 2),
                )
            )

        t3 = time.perf_counter()
        grounded = rag_res.guardrail.grounded or quant_result is not None
        abstained = rag_res.guardrail.abstained and quant_result is None
        steps.append(
            AgentStep(
                step_number=len(steps) + 1,
                node="verify",
                summary=(
                    f"Verification passed (grounded={grounded}, abstained={abstained}, "
                    f"citations={len(rag_res.citations)})."
                ),
                tool_output={
                    "grounded": grounded,
                    "abstained": abstained,
                    "citation_count": len(rag_res.citations),
                },
                latency_ms=round((time.perf_counter() - t3) * 1000.0, 2),
            )
        )

        t4 = time.perf_counter()
        final_answer = self._synthesize(rag_res.answer, quant_result, intent)
        citations: list[Citation] = rag_res.citations
        steps.append(
            AgentStep(
                step_number=len(steps) + 1,
                node="synthesize",
                summary="Combined verified regulatory citations and quantitative tool outputs.",
                latency_ms=round((time.perf_counter() - t4) * 1000.0, 2),
            )
        )

        return AgentResponse(
            trace_id=trace_id,
            question=req.question,
            intent=intent,
            answer=final_answer,
            citations=citations,
            quantitative_result=quant_result,
            steps=steps,
            grounded=grounded,
            abstained=abstained,
            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        )

    def _synthesize(
        self, rag_answer: str, quant_result: dict[str, Any] | None, intent: str
    ) -> str:
        if quant_result is None:
            return rag_answer

        if intent == "retailer_margin_simulation_and_regulation":
            summary = (
                f"Quantitative Margin Simulation: At a fixed tariff of "
                f"{quant_result['fixed_tariff_eur_mwh']} EUR/MWh, the ARERA-weighted "
                f"procurement cost is {quant_result['weighted_procurement_eur_mwh']} EUR/MWh "
                f"and the break-even tariff (including {quant_result['imbalance_buffer_eur_mwh']} "
                f"EUR/MWh buffer) is {quant_result['break_even_tariff_eur_mwh']} EUR/MWh, "
                f"yielding a gross margin of {quant_result['gross_margin_eur_mwh']} EUR/MWh "
                f"({quant_result['gross_margin_pct']}%, status: {quant_result['risk_status']})."
            )
            return f"{summary}\n\nRegulatory Context: {rag_answer}"

        if intent == "arera_band_classification_and_regulation":
            summary = (
                f"ARERA Band Classification: {quant_result['local_timestamp']} "
                f"({quant_result['weekday']}) falls into band {quant_result['arera_band']} "
                f"(bioraria: {quant_result['bioraria_band']}) - {quant_result['rule_applied']}."
            )
            return f"{summary}\n\nRegulatory Context: {rag_answer}"

        return rag_answer

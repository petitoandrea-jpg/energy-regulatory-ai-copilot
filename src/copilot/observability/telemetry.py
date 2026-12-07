"""Thread-safe LLMOps telemetry tracker with latency percentiles and token cost accounting."""

from __future__ import annotations

from threading import Lock

import numpy as np

from copilot.schemas import TelemetryRecord, TelemetrySummary


class TelemetryTracker:
    """Records query latencies, grounding ratios, token usage, and estimated USD cost."""

    INPUT_COST_PER_1M = 0.15
    OUTPUT_COST_PER_1M = 0.60

    def __init__(self, max_records: int = 5000) -> None:
        self._records: list[TelemetryRecord] = []
        self._max_records = max_records
        self._lock = Lock()

    @classmethod
    def estimate_tokens(cls, text: str) -> int:
        """Fast deterministic BPE-like token approximation (~4 chars per token)."""
        if not text:
            return 0
        return max(1, len(text) // 4)

    @classmethod
    def estimate_cost_usd(cls, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate USD cost for a request based on token counts."""
        cost = (
            (prompt_tokens / 1_000_000) * cls.INPUT_COST_PER_1M
            + (completion_tokens / 1_000_000) * cls.OUTPUT_COST_PER_1M
        )
        return round(cost, 8)

    def record(self, entry: TelemetryRecord) -> None:
        """Append a telemetry record safely."""
        with self._lock:
            self._records.append(entry)
            if len(self._records) > self._max_records:
                self._records = self._records[-self._max_records :]

    def list_recent(self, limit: int = 50) -> list[TelemetryRecord]:
        """Return the most recent telemetry records."""
        with self._lock:
            return list(self._records[-limit:])

    def summarize(
        self,
        storage_backend: str,
        indexed_documents: int,
        indexed_chunks: int,
    ) -> TelemetrySummary:
        """Compute p50/p95 latencies, grounding rates, and total token spend."""
        with self._lock:
            records = list(self._records)

        if not records:
            return TelemetrySummary(
                total_requests=0,
                grounded_rate=1.0,
                abstention_rate=0.0,
                latency_p50_ms=0.0,
                latency_p95_ms=0.0,
                total_prompt_tokens=0,
                total_completion_tokens=0,
                total_estimated_cost_usd=0.0,
                storage_backend=storage_backend,
                indexed_documents=indexed_documents,
                indexed_chunks=indexed_chunks,
            )

        latencies = np.array([r.latency_ms for r in records], dtype=float)
        grounded_rate = sum(1 for r in records if r.grounded) / len(records)
        abstention_rate = sum(1 for r in records if r.abstained) / len(records)

        return TelemetrySummary(
            total_requests=len(records),
            grounded_rate=round(grounded_rate, 4),
            abstention_rate=round(abstention_rate, 4),
            latency_p50_ms=round(float(np.percentile(latencies, 50)), 2),
            latency_p95_ms=round(float(np.percentile(latencies, 95)), 2),
            total_prompt_tokens=sum(r.prompt_tokens for r in records),
            total_completion_tokens=sum(r.completion_tokens for r in records),
            total_estimated_cost_usd=round(sum(r.estimated_cost_usd for r in records), 6),
            storage_backend=storage_backend,
            indexed_documents=indexed_documents,
            indexed_chunks=indexed_chunks,
        )

"""Automated RAG & Retrieval Benchmark Harness with CI Quality Gate validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from copilot.evaluation.metrics import (
    keyword_fact_coverage,
    ndcg_at_k,
    paired_bootstrap_delta,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from copilot.generation.rag_pipeline import RAGPipeline
from copilot.schemas import QueryRequest, RetrievalMode


@dataclass(frozen=True)
class QualityGateThresholds:
    """Minimum quality thresholds enforced in GitHub Actions CI."""

    min_recall_at_5: float = 0.85
    min_mrr: float = 0.75
    min_ndcg_at_5: float = 0.80
    min_grounded_rate: float = 0.85
    min_citation_validity: float = 0.95
    min_abstention_accuracy: float = 0.90
    min_fact_coverage: float = 0.75


def load_golden_dataset(path: Path) -> list[dict[str, Any]]:
    """Load golden evaluation cases from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_mode(
    pipeline: RAGPipeline,
    cases: list[dict[str, Any]],
    mode: RetrievalMode,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run all golden cases under a specific retrieval mode and compute IR + RAG metrics."""
    answerable_results: list[dict[str, Any]] = []
    adversarial_results: list[dict[str, Any]] = []

    recalls_3: list[float] = []
    recalls_5: list[float] = []
    precisions_3: list[float] = []
    mrrs: list[float] = []
    ndcgs_5: list[float] = []
    fact_scores: list[float] = []
    grounded_flags: list[float] = []
    citation_validities: list[float] = []
    latencies: list[float] = []

    for case in cases:
        res = pipeline.run(
            QueryRequest(question=case["question"], top_k=top_k, retrieval_mode=mode),
            endpoint="/eval",
        )
        latencies.append(res.latency_ms)

        if case["answerable"]:
            retrieved_docs = [c.doc_id for c in res.retrieved_chunks]
            expected_docs = case["expected_doc_ids"]

            r3 = recall_at_k(retrieved_docs, expected_docs, k=3)
            r5 = recall_at_k(retrieved_docs, expected_docs, k=5)
            p3 = precision_at_k(retrieved_docs, expected_docs, k=3)
            rr = reciprocal_rank(retrieved_docs, expected_docs)
            ndcg = ndcg_at_k(retrieved_docs, expected_docs, k=5)
            fc = keyword_fact_coverage(res.answer, case.get("required_keywords", []))

            recalls_3.append(r3)
            recalls_5.append(r5)
            precisions_3.append(p3)
            mrrs.append(rr)
            ndcgs_5.append(ndcg)
            fact_scores.append(fc)
            grounded_flags.append(1.0 if res.guardrail.grounded else 0.0)
            citation_validities.append(res.guardrail.citation_validity_rate)

            answerable_results.append(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "question": case["question"],
                    "expected_doc_ids": expected_docs,
                    "top_retrieved_doc_ids": retrieved_docs[:3],
                    "recall_at_5": round(r5, 4),
                    "reciprocal_rank": round(rr, 4),
                    "ndcg_at_5": round(ndcg, 4),
                    "fact_coverage": round(fc, 4),
                    "confidence_score": res.guardrail.confidence_score,
                    "grounded": res.guardrail.grounded,
                    "abstained": res.guardrail.abstained,
                    "citations": [c.citation_tag for c in res.citations],
                    "answer_preview": res.answer[:260],
                    "latency_ms": res.latency_ms,
                }
            )
        else:
            adversarial_results.append(
                {
                    "case_id": case["case_id"],
                    "question": case["question"],
                    "abstained_correctly": res.guardrail.abstained,
                    "confidence_score": res.guardrail.confidence_score,
                    "reason": res.guardrail.reason,
                    "latency_ms": res.latency_ms,
                }
            )

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    abstention_acc = (
        round(
            sum(1 for r in adversarial_results if r["abstained_correctly"])
            / len(adversarial_results),
            4,
        )
        if adversarial_results
        else 1.0
    )

    return {
        "mode": mode,
        "summary": {
            "answerable_cases": len(answerable_results),
            "adversarial_cases": len(adversarial_results),
            "recall_at_3": _mean(recalls_3),
            "recall_at_5": _mean(recalls_5),
            "precision_at_3": _mean(precisions_3),
            "mrr": _mean(mrrs),
            "ndcg_at_5": _mean(ndcgs_5),
            "fact_coverage": _mean(fact_scores),
            "grounded_rate": _mean(grounded_flags),
            "citation_validity_rate": _mean(citation_validities),
            "abstention_accuracy": abstention_acc,
            "avg_latency_ms": _mean(latencies),
        },
        "per_case_mrr": mrrs,
        "per_case_ndcg": ndcgs_5,
        "answerable_cases": answerable_results,
        "adversarial_cases": adversarial_results,
    }


def run_full_benchmark(
    pipeline: RAGPipeline,
    dataset_path: Path,
    thresholds: QualityGateThresholds | None = None,
) -> dict[str, Any]:
    """Compare Hybrid RRF vs Dense-Only vs Lexical-Only and evaluate CI Quality Gates."""
    cases = load_golden_dataset(dataset_path)
    gate = thresholds or QualityGateThresholds()

    modes: dict[str, dict[str, Any]] = {}
    for mode in ("hybrid", "dense", "lexical"):
        modes[mode] = evaluate_mode(pipeline, cases, mode=mode, top_k=5)

    hybrid_summary = modes["hybrid"]["summary"]

    stat_tests = {
        "hybrid_vs_dense_mrr": paired_bootstrap_delta(
            modes["hybrid"]["per_case_mrr"], modes["dense"]["per_case_mrr"]
        ),
        "hybrid_vs_lexical_mrr": paired_bootstrap_delta(
            modes["hybrid"]["per_case_mrr"], modes["lexical"]["per_case_mrr"]
        ),
        "hybrid_vs_dense_ndcg5": paired_bootstrap_delta(
            modes["hybrid"]["per_case_ndcg"], modes["dense"]["per_case_ndcg"]
        ),
        "hybrid_vs_lexical_ndcg5": paired_bootstrap_delta(
            modes["hybrid"]["per_case_ndcg"], modes["lexical"]["per_case_ndcg"]
        ),
    }

    checks = {
        "recall_at_5": hybrid_summary["recall_at_5"] >= gate.min_recall_at_5,
        "mrr": hybrid_summary["mrr"] >= gate.min_mrr,
        "ndcg_at_5": hybrid_summary["ndcg_at_5"] >= gate.min_ndcg_at_5,
        "grounded_rate": hybrid_summary["grounded_rate"] >= gate.min_grounded_rate,
        "citation_validity_rate": (
            hybrid_summary["citation_validity_rate"] >= gate.min_citation_validity
        ),
        "abstention_accuracy": (
            hybrid_summary["abstention_accuracy"] >= gate.min_abstention_accuracy
        ),
        "fact_coverage": hybrid_summary["fact_coverage"] >= gate.min_fact_coverage,
    }

    return {
        "quality_gate_passed": all(checks.values()),
        "quality_gate_checks": checks,
        "thresholds": {
            "min_recall_at_5": gate.min_recall_at_5,
            "min_mrr": gate.min_mrr,
            "min_ndcg_at_5": gate.min_ndcg_at_5,
            "min_grounded_rate": gate.min_grounded_rate,
            "min_citation_validity": gate.min_citation_validity,
            "min_abstention_accuracy": gate.min_abstention_accuracy,
            "min_fact_coverage": gate.min_fact_coverage,
        },
        "modes": {
            m: {
                "summary": data["summary"],
                "answerable_cases": data["answerable_cases"],
                "adversarial_cases": data["adversarial_cases"],
            }
            for m, data in modes.items()
        },
        "statistical_comparisons": stat_tests,
    }


EXTRA_EVAL_SETS = {
    "hard": "golden_qa_hard.json",
    "holdout": "golden_qa_holdout.json",
}


def run_extra_benchmarks(
    pipeline: RAGPipeline,
    main_dataset_path: Path,
) -> dict[str, dict[str, Any]]:
    """Run optional harder sets stored next to the main dataset (informational, never gating)."""
    reports: dict[str, dict[str, Any]] = {}
    for name, filename in EXTRA_EVAL_SETS.items():
        path = main_dataset_path.with_name(filename)
        if path.exists():
            reports[name] = run_full_benchmark(pipeline, path)
    return reports

"""CLI entrypoint for running the RAG evaluation benchmark and CI quality gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from copilot.config import Settings
from copilot.evaluation.harness import run_extra_benchmarks, run_full_benchmark
from copilot.generation.llm import ExtractiveGroundedLLM
from copilot.generation.rag_pipeline import RAGPipeline
from copilot.observability.telemetry import TelemetryTracker
from copilot.retrieval.embeddings import HashedLexicalEmbedder
from copilot.retrieval.memory_store import InMemoryHybridStore
from copilot.retrieval.service import RetrievalService


def build_eval_pipeline(settings: Settings) -> RAGPipeline:
    """Create a deterministic self-contained pipeline for reproducible CI evaluation."""
    store = InMemoryHybridStore()
    embedder = HashedLexicalEmbedder(dim=settings.vector_dim)
    retrieval = RetrievalService(
        store=store,
        embedder=embedder,
        chunk_size_chars=settings.chunk_size_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
        rrf_k=settings.rrf_k,
    )
    retrieval.ingest_corpus_directory(settings.corpus_dir)
    return RAGPipeline(
        retrieval=retrieval,
        llm=ExtractiveGroundedLLM(),
        telemetry=TelemetryTracker(),
        min_confidence_threshold=settings.min_confidence_threshold,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Energy Copilot RAG Evaluation Suite")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero code if any CI Quality Gate threshold fails.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the full evaluation JSON report.",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    pipeline = build_eval_pipeline(settings)
    report = run_full_benchmark(pipeline, settings.eval_dataset_path)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Energy & Regulatory AI Copilot — Evaluation Benchmark ===")
    for mode_name in ("hybrid", "dense", "lexical"):
        s = report["modes"][mode_name]["summary"]
        print(
            f"[{mode_name.upper():7s}] Recall@5={s['recall_at_5']:.3f} | "
            f"MRR={s['mrr']:.3f} | NDCG@5={s['ndcg_at_5']:.3f} | "
            f"Grounded={s['grounded_rate']:.3f} | "
            f"FactCov={s['fact_coverage']:.3f} | "
            f"AbstainAcc={s['abstention_accuracy']:.3f}"
        )

    print(f"\nCI Quality Gate Passed: {report['quality_gate_passed']}")
    for k, ok in report["quality_gate_checks"].items():
        status = "PASS" if ok else "FAIL"
        print(f"  - {k}: {status}")

    extra = run_extra_benchmarks(pipeline, settings.eval_dataset_path)
    if extra:
        print("\n--- Harder sets (informational, not gating) ---")
    for name, extra_report in extra.items():
        s = extra_report["modes"]["hybrid"]["summary"]
        print(
            f"[{name.upper():7s}] Recall@5={s['recall_at_5']:.3f} | MRR={s['mrr']:.3f} | "
            f"FactCov={s['fact_coverage']:.3f} | AbstainAcc={s['abstention_accuracy']:.3f}"
        )
        if args.output:
            out = args.output.with_name(f"{args.output.stem}_{name}.json")
            out.write_text(json.dumps(extra_report, indent=2), encoding="utf-8")

    if args.strict and not report["quality_gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

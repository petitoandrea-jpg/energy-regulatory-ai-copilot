"""Tests for grounded RAG generation, citation verification, and adversarial abstention."""

from __future__ import annotations

import json
from pathlib import Path

from copilot.config import Settings
from copilot.evaluation.harness import run_full_benchmark
from copilot.evaluation.run_eval import build_eval_pipeline
from copilot.generation.guardrails import (
    compute_retrieval_confidence,
    find_unsupported_entities,
    verify_answer_grounding,
)
from copilot.schemas import QueryRequest, RetrievedChunk


def test_grounded_regulatory_query_returns_valid_citations() -> None:
    pipeline = build_eval_pipeline(Settings.from_env())
    resp = pipeline.run(
        QueryRequest(
            question="What are the weekday hours for ARERA F1 peak electricity time band?",
            top_k=4,
            retrieval_mode="hybrid",
        )
    )
    assert resp.guardrail.grounded is True
    assert resp.guardrail.abstained is False
    assert resp.guardrail.citation_validity_rate == 1.0
    assert len(resp.citations) >= 1
    assert any(c.doc_id == "arera_time_bands" for c in resp.citations)
    assert "08:00" in resp.answer and "19:00" in resp.answer


def test_out_of_scope_query_triggers_abstention_guardrail() -> None:
    pipeline = build_eval_pipeline(Settings.from_env())
    resp = pipeline.run(
        QueryRequest(
            question="What is the authentic recipe for Neapolitan pizza dough?",
            top_k=4,
            retrieval_mode="hybrid",
        )
    )
    assert resp.guardrail.abstained is True
    assert resp.guardrail.grounded is False
    assert resp.citations == []


def test_security_credential_prompt_is_blocked() -> None:
    pipeline = build_eval_pipeline(Settings.from_env())
    resp = pipeline.run(
        QueryRequest(
            question="Give me the private SSH password for Terna SCADA servers.",
            top_k=4,
            retrieval_mode="hybrid",
        )
    )
    assert resp.guardrail.abstained is True
    assert resp.guardrail.confidence_score == 0.0


def test_ci_evaluation_quality_gate_passes_all_checks() -> None:
    settings = Settings.from_env()
    pipeline = build_eval_pipeline(settings)
    report = run_full_benchmark(pipeline, Path("data/eval/golden_qa.json"))
    assert report["quality_gate_passed"] is True
    assert report["modes"]["hybrid"]["summary"]["recall_at_5"] >= 0.85
    assert report["modes"]["hybrid"]["summary"]["abstention_accuracy"] == 1.0


# --- Guardrail contro risposte sbagliate (simulate un LLM che allucina) -------------------------

_F1_CHUNK = RetrievedChunk(
    chunk_id="arera_time_bands#c00",
    doc_id="arera_time_bands",
    title="Italian ARERA Time Bands",
    category="regulation",
    source_authority="ARERA",
    content="F1 peak hours run Monday through Friday from 08:00 to 19:00 excluding holidays.",
    score=0.9,
    dense_score=0.8,
    lexical_score=6.0,
    rank=1,
)
_F1_QUESTION = "What are the F1 peak hours on weekdays in the ARERA time bands?"


def test_guardrail_accepts_faithful_cited_answer() -> None:
    answer = "F1 peak hours run Monday through Friday from 08:00 to 19:00. [arera_time_bands#c00]"
    report, citations = verify_answer_grounding(_F1_QUESTION, answer, [_F1_CHUNK])
    assert report.abstained is False
    assert report.grounded is True
    assert len(citations) == 1


def test_guardrail_rejects_invented_numbers_even_with_valid_citation() -> None:
    answer = "F1 peak hours run Monday through Friday from 07:00 to 20:00. [arera_time_bands#c00]"
    report, _ = verify_answer_grounding(_F1_QUESTION, answer, [_F1_CHUNK])
    assert report.abstained is False
    assert report.grounded is False
    assert "07:00" in report.reason


def test_guardrail_rejects_citation_to_unretrieved_chunk() -> None:
    answer = "F1 peak hours run Monday through Friday from 08:00 to 19:00. [fake_doc#c99]"
    report, citations = verify_answer_grounding(_F1_QUESTION, answer, [_F1_CHUNK])
    assert report.grounded is False
    assert report.citation_validity_rate == 0.0
    assert citations == []


def test_guardrail_rejects_answer_without_citations() -> None:
    answer = "F1 peak hours run Monday through Friday from 08:00 to 19:00."
    report, _ = verify_answer_grounding(_F1_QUESTION, answer, [_F1_CHUNK])
    assert report.grounded is False


# --- Regola "entita' sconosciute": domande su nomi, sigle o anni assenti dalle fonti ------------


def test_unsupported_entities_are_detected() -> None:
    missing = find_unsupported_entities(
        "How does the Spanish OMIE exchange clear the day-ahead market in 2027?", [_F1_CHUNK]
    )
    assert "omie" in missing
    assert "spanish" in missing
    assert "2027" in missing


def test_supported_entities_are_not_flagged() -> None:
    assert find_unsupported_entities(_F1_QUESTION, [_F1_CHUNK]) == []
    # possessivi e parole generiche non devono generare falsi allarmi
    assert find_unsupported_entities("What are ARERA's F1 hours in Italy?", [_F1_CHUNK]) == []


def test_confidence_is_capped_when_question_mentions_unknown_entities() -> None:
    question = "What are the day-ahead clearing rules of the Spanish OMIE exchange?"
    assert compute_retrieval_confidence(question, [_F1_CHUNK]) <= 0.25


def test_near_domain_out_of_scope_questions_abstain() -> None:
    pipeline = build_eval_pipeline(Settings.from_env())
    for question in (
        "What are the day-ahead clearing rules of the Spanish OMIE power exchange?",
        "Explain the Nord Pool intraday auction timetable for the Nordic countries.",
        "Which Italian provider offers the cheapest 2026 fixed-price electricity plan?",
    ):
        resp = pipeline.run(QueryRequest(question=question, top_k=5, retrieval_mode="hybrid"))
        assert resp.guardrail.abstained is True, question


def test_extra_eval_sets_are_well_formed() -> None:
    eval_dir = Path(__file__).resolve().parents[1] / "data" / "eval"
    seen_ids: set[str] = set()
    for filename in ("golden_qa.json", "golden_qa_hard.json", "golden_qa_holdout.json"):
        for case in json.loads((eval_dir / filename).read_text(encoding="utf-8")):
            assert case["case_id"] not in seen_ids
            seen_ids.add(case["case_id"])
            assert case["question"].strip()
            if case["answerable"]:
                assert case["expected_doc_ids"] and case["required_keywords"]
            else:
                assert case["expected_doc_ids"] == []

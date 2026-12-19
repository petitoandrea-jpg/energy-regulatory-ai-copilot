"""Hallucination guardrails: retrieval confidence gate, citation verifier, and faithfulness."""

from __future__ import annotations

import re

from copilot.retrieval.embeddings import SYNONYM_MAP, tokenize_text
from copilot.schemas import Citation, GuardrailReport, RetrievedChunk

CITATION_TAG_RE = re.compile(r"\[([a-zA-Z0-9_\-]+#c\d+)\]")
NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")
YEAR_RE = re.compile(r"20\d{2}")
# Capitalized words that are too generic to require evidence (nationalities, days, months).
GENERIC_CAPITALIZED = frozenset(
    {
        "italy", "italian", "european", "europe", "eu", "monday", "tuesday", "wednesday",
        "thursday", "friday", "saturday", "sunday", "january", "february", "march", "april",
        "may", "june", "july", "august", "september", "october", "november", "december",
    }
)
SECURITY_BLOCK_TERMS = frozenset(
    {"password", "passwords", "ssh", "scada", "credentials", "secret_key", "private_key"}
)


def extract_numbers(text: str) -> set[str]:
    """Return normalized numeric tokens (hours, percentages, amounts) found in text."""
    return {m.replace(",", ".") for m in NUMBER_RE.findall(text)}


def find_unsupported_entities(question: str, chunks: list[RetrievedChunk]) -> list[str]:
    """Named entities, acronyms and years in the question that never appear in the evidence.

    A question about "OMIE", "Nord Pool" or "2027" cannot be answered from documents that never
    mention them, even when generic words (market, price, gas) match well.
    """
    context = " ".join(f"{c.title} {c.content}" for c in chunks).lower()
    missing: list[str] = []
    for idx, raw in enumerate(question.split()):
        word = re.sub(r"['\u2019]s$", "", raw.strip(".,;:!?()\"'"))
        if len(word) < 3:
            continue
        is_year = bool(YEAR_RE.fullmatch(word))
        is_entity = idx > 0 and word[0].isupper() and word.lower() not in GENERIC_CAPITALIZED
        if (is_year or is_entity) and word.lower() not in context and word.lower() not in missing:
            missing.append(word.lower())
    return missing


def compute_retrieval_confidence(question: str, chunks: list[RetrievedChunk]) -> float:
    """Heuristic [0, 1] confidence score (hand-tuned weights, not statistically calibrated)."""
    if not chunks:
        return 0.0

    q_tokens = {SYNONYM_MAP.get(t, t) for t in tokenize_text(question)}
    if not q_tokens:
        return 0.0

    if q_tokens & SECURITY_BLOCK_TERMS:
        return 0.0

    top_chunks = chunks[:3]
    best_dense = max(c.dense_score for c in top_chunks)
    best_lex = max(c.lexical_score for c in top_chunks)

    best_overlap = 0.0
    for c in top_chunks:
        c_tokens = {SYNONYM_MAP.get(t, t) for t in tokenize_text(f"{c.title} {c.content}")}
        overlap_ratio = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        if overlap_ratio > best_overlap:
            best_overlap = overlap_ratio

    lex_signal = min(1.0, best_lex / 6.0) if best_lex > 0 else 0.0
    dense_signal = min(1.0, max(0.0, best_dense))

    confidence = 0.45 * best_overlap + 0.35 * dense_signal + 0.20 * lex_signal
    if find_unsupported_entities(question, chunks):
        confidence = min(confidence, 0.25)
    return round(min(1.0, confidence), 4)


def verify_answer_grounding(
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
    min_confidence: float = 0.36,
) -> tuple[GuardrailReport, list[Citation]]:
    """Validate citations against retrieved chunks and measure claim-to-context grounding."""
    confidence = compute_retrieval_confidence(question, chunks)
    if confidence < min_confidence or not chunks:
        return (
            GuardrailReport(
                confidence_score=confidence,
                grounded=False,
                abstained=True,
                citation_validity_rate=1.0,
                reason=(
                    f"Abstained: retrieval confidence ({confidence:.2f}) fell below "
                    f"safety threshold ({min_confidence:.2f}) or query is out of scope."
                ),
            ),
            [],
        )

    chunk_map = {c.chunk_id: c for c in chunks}
    cited_ids = CITATION_TAG_RE.findall(answer)

    valid_ids: list[str] = []
    seen: set[str] = set()
    for cid in cited_ids:
        if cid in chunk_map and cid not in seen:
            seen.add(cid)
            valid_ids.append(cid)

    citation_validity = (
        len([cid for cid in cited_ids if cid in chunk_map]) / len(cited_ids)
        if cited_ids
        else 0.0
    )

    ans_clean = CITATION_TAG_RE.sub("", answer)
    ans_tokens = {SYNONYM_MAP.get(t, t) for t in tokenize_text(ans_clean)}
    ctx_tokens: set[str] = set()
    for c in chunks:
        ctx_tokens.update(SYNONYM_MAP.get(t, t) for t in tokenize_text(f"{c.title} {c.content}"))

    grounding_ratio = (
        len(ans_tokens & ctx_tokens) / max(1, len(ans_tokens)) if ans_tokens else 0.0
    )
    ctx_text = " ".join(f"{c.title} {c.content}" for c in chunks)
    unsupported_numbers = sorted(extract_numbers(ans_clean) - extract_numbers(ctx_text))
    is_grounded = (
        citation_validity >= 0.8
        and grounding_ratio >= 0.65
        and len(valid_ids) > 0
        and not unsupported_numbers
    )

    citations = [
        Citation(
            citation_tag=f"[{cid}]",
            chunk_id=cid,
            doc_id=chunk_map[cid].doc_id,
            title=chunk_map[cid].title,
            source_authority=chunk_map[cid].source_authority,
            relevance_score=chunk_map[cid].score,
            excerpt=chunk_map[cid].content.replace("\n", " ").strip()[:220],
        )
        for cid in valid_ids
    ]

    if is_grounded:
        reason = (
            f"Verified grounded response (support={grounding_ratio:.2f}, "
            f"citations={len(citations)}/{len(cited_ids)})."
        )
    elif unsupported_numbers:
        reason = (
            "Numeric claims not found in the retrieved context: "
            f"{', '.join(unsupported_numbers[:5])}."
        )
    else:
        reason = f"Low grounding support ({grounding_ratio:.2f}) or invalid citations."

    return (
        GuardrailReport(
            confidence_score=confidence,
            grounded=is_grounded,
            abstained=False,
            citation_validity_rate=round(citation_validity, 4),
            reason=reason,
        ),
        citations,
    )

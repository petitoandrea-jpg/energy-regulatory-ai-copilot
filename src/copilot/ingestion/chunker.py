"""Structure-aware text chunker with overlap and SHA-256 content fingerprinting."""

from __future__ import annotations

import hashlib
import re

from copilot.schemas import DocumentChunk, DocumentInput


def compute_sha256(text: str) -> str:
    """Compute a stable SHA-256 hex digest for idempotent upsert checks."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _split_paragraphs(text: str) -> list[str]:
    """Split Markdown or prose into clean non-empty structural paragraphs."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    raw_blocks = re.split(r"\n{2,}", normalized)
    return [block.strip() for block in raw_blocks if block.strip()]


def chunk_document(
    doc: DocumentInput,
    chunk_size_chars: int = 650,
    chunk_overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Chunk a document along paragraph boundaries while preserving contextual overlap."""
    if chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must be strictly smaller than chunk_size_chars")

    paragraphs = _split_paragraphs(doc.content)
    chunks_text: list[str] = []
    current = ""
    active_heading = ""

    for para in paragraphs:
        if para.startswith("#"):
            active_heading = para.splitlines()[0].strip()

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size_chars:
            current = candidate
            continue

        if current:
            chunks_text.append(current)
            tail = current[-chunk_overlap_chars:].strip()
            prefix = f"{active_heading}\n" if active_heading and active_heading not in para else ""
            current = f"{tail}\n\n{prefix}{para}".strip() if tail else f"{prefix}{para}".strip()
        else:
            words = para.split()
            buf = ""
            for word in words:
                nxt = f"{buf} {word}".strip() if buf else word
                if len(nxt) <= chunk_size_chars:
                    buf = nxt
                else:
                    if buf:
                        chunks_text.append(buf)
                    buf = word
            current = buf

    if current:
        chunks_text.append(current)

    output: list[DocumentChunk] = []
    for idx, text in enumerate(chunks_text):
        chunk_id = f"{doc.doc_id}#c{idx:02d}"
        token_count = max(1, len(text.split()))
        output.append(
            DocumentChunk(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                chunk_index=idx,
                content=text,
                token_count=token_count,
                content_hash=compute_sha256(text),
                metadata={
                    "title": doc.title,
                    "source_authority": doc.source_authority,
                    "category": doc.category,
                    "effective_date": doc.effective_date,
                    "language": doc.language,
                    **doc.metadata,
                },
            )
        )
    return output

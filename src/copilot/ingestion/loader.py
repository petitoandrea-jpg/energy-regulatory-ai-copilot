"""Loader for regulatory Markdown corpus files with lightweight frontmatter parsing."""

from __future__ import annotations

from pathlib import Path

from copilot.schemas import DocumentInput


def parse_markdown_document(path: Path) -> DocumentInput:
    """Parse a Markdown file with optional YAML-style frontmatter into a DocumentInput."""
    raw = path.read_text(encoding="utf-8").strip()
    meta: dict[str, str] = {}
    body = raw

    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            header_block, body = parts[1].strip(), parts[2].strip()
            for line in header_block.splitlines():
                if ":" in line:
                    key, val = line.split(":", 1)
                    meta[key.strip()] = val.strip()

    doc_id = meta.get("doc_id") or path.stem
    title = meta.get("title") or doc_id.replace("_", " ").title()
    return DocumentInput(
        doc_id=doc_id,
        title=title,
        content=body,
        source_authority=meta.get("source_authority", "ARERA / GME"),
        category=meta.get("category", "regulation"),
        effective_date=meta.get("effective_date"),
        language=meta.get("language", "en"),
        metadata={"source_file": path.name},
    )


def load_corpus_directory(corpus_dir: Path) -> list[DocumentInput]:
    """Load all Markdown documents from a directory in deterministic sorted order."""
    if not corpus_dir.exists():
        return []
    files = sorted(corpus_dir.glob("*.md"))
    return [parse_markdown_document(path) for path in files]

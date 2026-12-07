"""Production PostgreSQL 16 + pgvector HNSW & GIN Full-Text Hybrid Vector Store."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from copilot.retrieval.embeddings import tokenize_text
from copilot.retrieval.fusion import reciprocal_rank_fusion
from copilot.schemas import (
    DocumentChunk,
    DocumentInput,
    IngestResponse,
    RetrievedChunk,
    TelemetryRecord,
)

SAFE_TS_TOKEN = re.compile(r"^[a-z0-9]+$")


def _vector_literal(vec: list[float]) -> str:
    """Serialize a float vector into PostgreSQL pgvector text format."""
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _build_or_tsquery(query: str) -> str:
    """Build a safe PostgreSQL OR-based tsquery string from normalized tokens."""
    tokens = tokenize_text(query)
    clean: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        for part in re.split(r"[^a-z0-9]+", tok):
            if len(part) >= 2 and SAFE_TS_TOKEN.match(part) and part not in seen:
                seen.add(part)
                clean.append(part)
    return " | ".join(clean[:20])


class PgVectorStore:
    """PostgreSQL 16 + pgvector hybrid store with idempotent SHA-256 upserts."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    @property
    def backend_name(self) -> str:
        return "postgresql-16-pgvector"

    def _connect(self) -> Any:
        import psycopg

        return psycopg.connect(self._dsn)

    def ensure_schema(self, sql_path: Path = Path("sql/001_init_pgvector.sql")) -> None:
        """Apply idempotent pgvector DDL schema."""
        ddl = sql_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    def upsert_document(
        self,
        doc: DocumentInput,
        content_hash: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> IngestResponse:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT content_hash FROM documents WHERE doc_id = %s",
                    (doc.doc_id,),
                )
                row = cur.fetchone()
                if row is not None and row[0] == content_hash:
                    cur.execute(
                        "SELECT COUNT(*) FROM document_chunks WHERE doc_id = %s",
                        (doc.doc_id,),
                    )
                    count_row = cur.fetchone()
                    existing_count = int(count_row[0]) if count_row else 0
                    return IngestResponse(
                        doc_id=doc.doc_id,
                        chunks_indexed=existing_count,
                        content_hash=content_hash,
                        status="unchanged",
                    )

                cur.execute(
                    """
                    INSERT INTO documents (
                        doc_id, title, source_authority, category,
                        effective_date, language, content_hash, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        source_authority = EXCLUDED.source_authority,
                        category = EXCLUDED.category,
                        effective_date = EXCLUDED.effective_date,
                        language = EXCLUDED.language,
                        content_hash = EXCLUDED.content_hash,
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW()
                    """,
                    (
                        doc.doc_id,
                        doc.title,
                        doc.source_authority,
                        doc.category,
                        doc.effective_date,
                        doc.language,
                        content_hash,
                        json.dumps(doc.metadata),
                    ),
                )
                cur.execute("DELETE FROM document_chunks WHERE doc_id = %s", (doc.doc_id,))

                for chunk, emb in zip(chunks, embeddings, strict=True):
                    cur.execute(
                        """
                        INSERT INTO document_chunks (
                            chunk_id, doc_id, chunk_index, content,
                            token_count, content_hash, embedding, metadata
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.chunk_index,
                            chunk.content,
                            chunk.token_count,
                            chunk.content_hash,
                            _vector_literal(emb),
                            json.dumps(chunk.metadata),
                        ),
                    )
            conn.commit()
        return IngestResponse(
            doc_id=doc.doc_id,
            chunks_indexed=len(chunks),
            content_hash=content_hash,
            status="indexed",
        )

    def _fetch_dense_rows(
        self,
        query_embedding: list[float],
        limit: int,
        category_filter: str | None,
    ) -> list[tuple[str, str, str, str, str, str, float]]:
        vec_str = _vector_literal(query_embedding)
        sql = """
            SELECT
                c.chunk_id,
                c.doc_id,
                d.title,
                d.category,
                d.source_authority,
                c.content,
                GREATEST(0.0, 1.0 - (c.embedding <=> %s::vector)) AS cosine_score
            FROM document_chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE (%s::text IS NULL OR LOWER(d.category) = LOWER(%s::text))
            ORDER BY c.embedding <=> %s::vector ASC
            LIMIT %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (vec_str, category_filter, category_filter, vec_str, limit))
                return list(cur.fetchall())

    def _fetch_lexical_rows(
        self,
        query: str,
        limit: int,
        category_filter: str | None,
    ) -> list[tuple[str, str, str, str, str, str, float]]:
        tsq = _build_or_tsquery(query)
        if not tsq:
            return []
        sql = """
            SELECT
                c.chunk_id,
                c.doc_id,
                d.title,
                d.category,
                d.source_authority,
                c.content,
                ts_rank_cd(c.tsv, to_tsquery('simple', %s)) AS lex_score
            FROM document_chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.tsv @@ to_tsquery('simple', %s)
              AND (%s::text IS NULL OR LOWER(d.category) = LOWER(%s::text))
            ORDER BY lex_score DESC, c.chunk_id ASC
            LIMIT %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tsq, tsq, category_filter, category_filter, limit))
                return list(cur.fetchall())

    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        rows = self._fetch_dense_rows(query_embedding, top_k, category_filter)
        return [
            RetrievedChunk(
                chunk_id=r[0],
                doc_id=r[1],
                title=r[2],
                category=r[3],
                source_authority=r[4],
                content=r[5],
                score=round(float(r[6]), 6),
                dense_score=round(float(r[6]), 6),
                lexical_score=0.0,
                rank=idx,
            )
            for idx, r in enumerate(rows, start=1)
        ]

    def search_lexical(
        self,
        query: str,
        top_k: int = 5,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        rows = self._fetch_lexical_rows(query, top_k, category_filter)
        return [
            RetrievedChunk(
                chunk_id=r[0],
                doc_id=r[1],
                title=r[2],
                category=r[3],
                source_authority=r[4],
                content=r[5],
                score=round(float(r[6]), 6),
                dense_score=0.0,
                lexical_score=round(float(r[6]), 6),
                rank=idx,
            )
            for idx, r in enumerate(rows, start=1)
        ]

    def search_hybrid(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
        category_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        candidate_k = max(top_k * 4, 20)
        dense_rows = self._fetch_dense_rows(query_embedding, candidate_k, category_filter)
        lex_rows = self._fetch_lexical_rows(query, candidate_k, category_filter)

        meta_map: dict[str, tuple[str, str, str, str, str]] = {}
        for r in dense_rows + lex_rows:
            meta_map[r[0]] = (r[1], r[2], r[3], r[4], r[5])

        dense_ranked = [(r[0], float(r[6])) for r in dense_rows if float(r[6]) > 0.0]
        lex_ranked = [(r[0], float(r[6])) for r in lex_rows if float(r[6]) > 0.0]

        fused = reciprocal_rank_fusion(dense_ranked, lex_ranked, rrf_k=rrf_k)[:top_k]
        results: list[RetrievedChunk] = []
        for idx, (cid, f_score, d_score, l_score) in enumerate(fused, start=1):
            doc_id, title, cat, auth, content = meta_map[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=doc_id,
                    title=title,
                    category=cat,
                    source_authority=auth,
                    content=content,
                    score=f_score,
                    dense_score=d_score,
                    lexical_score=l_score,
                    rank=idx,
                )
            )
        return results

    def record_telemetry(self, entry: TelemetryRecord) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO query_telemetry (
                        trace_id, endpoint, query_text, retrieval_mode, top_k,
                        retrieved_chunks, grounded, abstained, latency_ms,
                        prompt_tokens, completion_tokens, estimated_cost_usd
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (trace_id) DO NOTHING
                    """,
                    (
                        entry.trace_id,
                        entry.endpoint,
                        entry.query_text,
                        entry.retrieval_mode,
                        entry.top_k,
                        entry.retrieved_chunks,
                        entry.grounded,
                        entry.abstained,
                        entry.latency_ms,
                        entry.prompt_tokens,
                        entry.completion_tokens,
                        entry.estimated_cost_usd,
                    ),
                )
            conn.commit()

    def stats(self) -> tuple[int, int]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM documents")
                docs_row = cur.fetchone()
                cur.execute("SELECT COUNT(*) FROM document_chunks")
                chunks_row = cur.fetchone()
                return (
                    int(docs_row[0]) if docs_row else 0,
                    int(chunks_row[0]) if chunks_row else 0,
                )

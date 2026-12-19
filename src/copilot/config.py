"""Application configuration via environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Centralized runtime settings with zero-key local fallback defaults."""

    app_name: str = "Energy & Regulatory AI Copilot"
    app_version: str = "1.0.0"
    environment: str = "development"

    database_url: str | None = None
    vector_dim: int = 384

    embedding_provider: str = "local"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embedding_model: str = "text-embedding-3-small"
    st_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    llm_provider: str = "local"
    llm_model: str = "gpt-4o-mini"

    chunk_size_chars: int = 650
    chunk_overlap_chars: int = 120
    default_top_k: int = 4
    rrf_k: int = 60
    min_confidence_threshold: float = 0.36

    corpus_dir: Path = Path("data/corpus")
    eval_dataset_path: Path = Path("data/eval/golden_qa.json")

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings cleanly from OS environment variables."""
        db_url = os.getenv("DATABASE_URL") or None
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or None
        emb_provider = os.getenv("EMBEDDING_PROVIDER", "local").lower()
        llm_provider = os.getenv("LLM_PROVIDER", "local").lower()
        if emb_provider == "openai" and not api_key:
            emb_provider = "local"
        if llm_provider == "openai" and not api_key:
            llm_provider = "local"

        return cls(
            environment=os.getenv("ENVIRONMENT", "development"),
            database_url=db_url,
            vector_dim=int(os.getenv("VECTOR_DIM", "384")),
            embedding_provider=emb_provider,
            openai_api_key=api_key,
            openai_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            openai_embedding_model=os.getenv(
                "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
            ),
            st_model=os.getenv(
                "ST_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            ),
            llm_provider=llm_provider,
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            chunk_size_chars=int(os.getenv("CHUNK_SIZE_CHARS", "650")),
            chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "120")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "4")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            min_confidence_threshold=float(os.getenv("MIN_CONFIDENCE_THRESHOLD", "0.36")),
            corpus_dir=Path(os.getenv("CORPUS_DIR", "data/corpus")),
            eval_dataset_path=Path(os.getenv("EVAL_DATASET_PATH", "data/eval/golden_qa.json")),
        )

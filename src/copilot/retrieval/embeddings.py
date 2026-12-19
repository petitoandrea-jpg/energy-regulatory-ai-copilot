"""Embedding providers: hashed-lexical local embedder (default), sentence-transformers, OpenAI."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.:/][a-z0-9]+)*")

STOPWORDS = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "has",
        "was", "were", "that", "this", "with", "from", "have", "what", "when",
        "where", "which", "how", "why", "who", "does", "into", "over", "under",
        "about", "between", "through", "their", "they", "them", "its", "our",
        "your", "more", "than", "also", "such", "each", "only", "very", "will",
        "per", "che", "del", "della", "delle", "degli", "dei", "nel", "nella",
        "con", "una", "uno", "sono", "come", "cosa", "quale", "quali",
    }
)

SYNONYM_MAP: dict[str, str] = {
    "fasce": "band",
    "fascia": "band",
    "punta": "peak",
    "picco": "peak",
    "rinnovabili": "renewable",
    "rinnovabile": "renewable",
    "fotovoltaico": "solar",
    "solare": "solar",
    "eolico": "wind",
    "sbilanciamento": "imbalance",
    "dispacciamento": "dispatching",
    "congestione": "congestion",
    "prezzo": "price",
    "prezzi": "price",
    "tariffa": "tariff",
    "tariffe": "tariff",
    "margine": "margin",
    "volatilita": "volatility",
    "anomalia": "anomaly",
    "anomalie": "anomaly",
    "festivi": "holiday",
    "festivo": "holiday",
    "domenica": "sunday",
    "sabato": "saturday",
    "germania": "de-lu",
    "german": "de-lu",
    "pv": "solar",
    "photovoltaic": "solar",
    "bottlenecks": "congestion",
    "bottleneck": "congestion",
    "outages": "outage",
    "holidays": "holiday",
    "bands": "band",
    "zones": "zonal",
    "zone": "zonal",
    "prices": "price",
    "tariffs": "tariff",
    "margins": "margin",
    "anomalies": "anomaly",
    "renewables": "renewable",
    "imbalances": "imbalance",
    "limits": "limit",
    "rules": "rule",
}


def tokenize_text(text: str) -> list[str]:
    """Extract normalized domain tokens preserving technical identifiers (F1, DE-LU, 12:00)."""
    lowered = text.lower()
    raw_tokens = TOKEN_RE.findall(lowered)
    return [tok for tok in raw_tokens if len(tok) >= 2 and tok not in STOPWORDS]


class EmbeddingProvider(Protocol):
    """Protocol for dense text embedding backends."""

    @property
    def dimension(self) -> int:
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class HashedLexicalEmbedder:
    """Deterministic 384-dim L2-normalized *lexical* embedder (feature hashing).

    It hashes words, a small hand-written synonym map, char n-grams and bigrams into a fixed-size
    vector. It needs no model and no network, so CI is reproducible, but it is NOT a learned
    semantic model: use ``SentenceTransformerEmbeddingProvider`` or an API provider for real
    semantic similarity.
    """

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self._dim
        sign = 1.0 if (val >> 63) == 0 else -1.0
        return idx, sign

    def _embed_single(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = tokenize_text(text)
        if not tokens:
            return vec.tolist()

        counts: dict[str, float] = {}
        for tok in tokens:
            canon = SYNONYM_MAP.get(tok, tok)
            counts[f"w:{canon}"] = counts.get(f"w:{canon}", 0.0) + 1.0
            if canon != tok:
                counts[f"w:{tok}"] = counts.get(f"w:{tok}", 0.0) + 0.5
            if len(canon) >= 4:
                padded = f"<{canon}>"
                for i in range(len(padded) - 3):
                    ngram = f"g:{padded[i : i + 4]}"
                    counts[ngram] = counts.get(ngram, 0.0) + 0.35

        for i in range(len(tokens) - 1):
            a = SYNONYM_MAP.get(tokens[i], tokens[i])
            b = SYNONYM_MAP.get(tokens[i + 1], tokens[i + 1])
            bg = f"b:{a}_{b}"
            counts[bg] = counts.get(bg, 0.0) + 0.85

        for feat, tf in counts.items():
            idx, sign = self._hash_feature(feat)
            weight = 1.0 + math.log(1.0 + tf)
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return [round(float(x), 6) for x in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_single(query)


# Backward-compatible alias (the old name over-stated what this embedder does).
LocalSemanticHashEmbedder = HashedLexicalEmbedder


class SentenceTransformerEmbeddingProvider:
    """Local learned embeddings (optional extra: ``pip install -e ".[st]"``).

    The default model is multilingual (handles Italian questions) and outputs 384 dimensions,
    matching the pgvector schema.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dim: int = 384,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -e '.[st]'"
            ) from exc
        self._model = SentenceTransformer(model_name)
        model_dim = int(self._model.get_sentence_embedding_dimension())
        if model_dim != dim:
            raise ValueError(f"Model outputs {model_dim} dims but VECTOR_DIM is {dim}")
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class OpenAIEmbeddingProvider:
    """OpenAI-compatible REST embedding client using httpx with exponential backoff."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dim: int = 384,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        import httpx
        from tenacity import retry, stop_after_attempt, wait_exponential

        @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
        def _call() -> list[list[float]]:
            payload: dict[str, object] = {
                "model": self._model,
                "input": texts,
                "dimensions": self._dim,
            }
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    f"{self._base_url}/embeddings", json=payload, headers=headers
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]

        return _call()

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]

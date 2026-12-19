"""LLM providers: deterministic grounded synthesizer + OpenAI-compatible REST client."""

from __future__ import annotations

import re
from typing import Protocol

from copilot.retrieval.embeddings import SYNONYM_MAP, tokenize_text
from copilot.schemas import RetrievedChunk

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class LLMProvider(Protocol):
    """Protocol for grounded answer generation backends."""

    @property
    def model_name(self) -> str:
        ...

    def generate_grounded_answer(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[str, int, int]:
        """Return (answer_text, prompt_tokens, completion_tokens)."""
        ...


class ExtractiveGroundedLLM:
    """Deterministic extractive synthesizer: copies the most relevant sentences and cites them.

    It uses no generative model, so its answers cannot add facts; it also means grounding
    metrics measured with it say little about how a real LLM would behave.
    """

    @property
    def model_name(self) -> str:
        return "deterministic-grounded-synthesizer-v1"

    def generate_grounded_answer(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[str, int, int]:
        if not chunks:
            return (
                "Insufficient evidence in the indexed regulatory knowledge base to answer safely.",
                len(question) // 4,
                16,
            )

        q_tokens = {SYNONYM_MAP.get(t, t) for t in tokenize_text(question)}
        scored_sentences: list[tuple[float, str, RetrievedChunk]] = []

        for chunk in chunks:
            raw_lines = [line.strip() for line in SENTENCE_SPLIT_RE.split(chunk.content)]
            for line in raw_lines:
                cleaned = re.sub(r"^#+\s*", "", line).strip("-* ").strip()
                if len(cleaned) < 25:
                    continue
                s_tokens = {SYNONYM_MAP.get(t, t) for t in tokenize_text(cleaned)}
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens)
                sent_score = (overlap / max(1, len(q_tokens))) * 2.0 + chunk.score * 0.75
                if overlap > 0 or chunk.rank == 1:
                    scored_sentences.append((sent_score, cleaned, chunk))

        scored_sentences.sort(key=lambda x: -x[0])

        selected_lines: list[str] = []
        seen_texts: set[str] = set()
        for _, sent, chunk in scored_sentences:
            norm = sent.lower()
            if norm in seen_texts:
                continue
            seen_texts.add(norm)
            selected_lines.append(f"{sent} [{chunk.chunk_id}]")
            if len(selected_lines) >= 4:
                break

        if not selected_lines:
            top = chunks[0]
            snippet = top.content.replace("\n", " ").strip()[:280]
            selected_lines.append(f"{snippet} [{top.chunk_id}]")

        answer = " ".join(selected_lines)
        context_chars = sum(len(c.content) for c in chunks) + len(question)
        prompt_tokens = max(1, context_chars // 4)
        completion_tokens = max(1, len(answer) // 4)
        return answer, prompt_tokens, completion_tokens


class OpenAICompatibleLLM:
    """Client for OpenAI-compatible chat-completions APIs (OpenAI, Azure OpenAI, Groq, Ollama)."""

    SYSTEM_PROMPT = (
        "You are an expert Italian Electricity Market and ARERA Regulatory AI Copilot. "
        "Answer strictly using the provided context chunks. Cite every factual claim with "
        "its exact bracketed tag, e.g. [arera_time_bands#c00]. If the context does not "
        "contain enough evidence, state clearly that you cannot answer from the indexed sources."
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")

    @property
    def model_name(self) -> str:
        return self._model

    def generate_grounded_answer(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[str, int, int]:
        import httpx
        from tenacity import retry, stop_after_attempt, wait_exponential

        context_blocks = [
            f"[{c.chunk_id}] ({c.title} - {c.source_authority}):\n{c.content}"
            for c in chunks
        ]
        user_prompt = (
            "Context:\n"
            + "\n\n".join(context_blocks)
            + f"\n\nQuestion: {question}\n\nGrounded Answer with citations:"
        )

        @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
        def _call() -> tuple[str, int, int]:
            payload = {
                "model": self._model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            }
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(
                    f"{self._base_url}/chat/completions", json=payload, headers=headers
                )
                resp.raise_for_status()
                body = resp.json()
                answer = body["choices"][0]["message"]["content"].strip()
                usage = body.get("usage", {})
                p_tok = int(usage.get("prompt_tokens", len(user_prompt) // 4))
                c_tok = int(usage.get("completion_tokens", len(answer) // 4))
                return answer, p_tok, c_tok

        return _call()

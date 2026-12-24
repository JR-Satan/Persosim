from __future__ import annotations

import time
from typing import Protocol

from .models import EmbeddingResponse, EmbeddingSettings


class EmbeddingClient(Protocol):
    def embed(
        self,
        texts: list[str],
        settings: EmbeddingSettings,
    ) -> EmbeddingResponse:
        ...


class OpenAICompatibleEmbeddingClient:
    """Minimal client for a dedicated OpenAI-compatible embeddings endpoint."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(
        self,
        texts: list[str],
        settings: EmbeddingSettings,
    ) -> EmbeddingResponse:
        if not texts:
            return EmbeddingResponse(vectors=[])
        if not settings.api_key:
            raise RuntimeError("Missing dedicated embedding API key")
        if not settings.base_url:
            raise RuntimeError("Missing dedicated embedding base_url")

        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            OpenAI,
            RateLimitError,
        )

        client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=0,
        )
        request = {"model": settings.model, "input": texts}
        if settings.dimensions is not None:
            request["dimensions"] = settings.dimensions
        retryable = (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )
        response = None
        attempt_limit = min(5, max(1, settings.max_retries + 1))
        for attempt in range(1, attempt_limit + 1):
            try:
                response = client.embeddings.create(**request)
                break
            except retryable:
                if attempt >= attempt_limit:
                    raise
                time.sleep(min(20, 2 * attempt))
        if response is None:
            raise RuntimeError("embedding provider did not return a response")
        vectors = [list(row.embedding) for row in sorted(response.data, key=lambda row: row.index)]
        if len(vectors) != len(texts) or any(not vector for vector in vectors):
            raise RuntimeError("embedding provider returned an invalid vector inventory")
        self.calls += 1
        usage = getattr(response, "usage", None)
        return EmbeddingResponse(
            vectors=vectors,
            token_usage={
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            },
            metadata={
                "response_model": getattr(response, "model", None),
                "transport_attempt_count": attempt,
            },
        )

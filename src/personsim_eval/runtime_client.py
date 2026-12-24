from __future__ import annotations

import time
from threading import Lock
from typing import Any, Protocol

from .models import ChatMessage, LLMResponse, RoleSettings


class LLMClient(Protocol):
    def complete(
        self,
        role: str,
        messages: list[ChatMessage],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        ...


class OpenAICompatibleClient:
    """Minimal shared client for the three runtime roles."""

    def __init__(self, *, seed: int | None = None) -> None:
        self.seed = seed
        self.calls = 0
        self._calls_lock = Lock()

    def complete(
        self,
        role: str,
        messages: list[ChatMessage],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if not settings.api_key:
            raise RuntimeError(f"Missing API key for role {role}")
        if not settings.base_url:
            raise RuntimeError(f"Missing base_url for role {role}")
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
        request: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "temperature": settings.temperature,
            "max_tokens": settings.max_output_tokens,
        }
        if self.seed is not None:
            request["seed"] = self.seed
        if settings.response_format_json:
            request["response_format"] = {"type": "json_object"}
        retryable = (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )
        response = None
        attempt_limit = min(5, max(1, int(settings.max_retries) + 1))
        for attempt in range(1, attempt_limit + 1):
            try:
                response = client.chat.completions.create(**request)
                break
            except retryable:
                if attempt >= attempt_limit:
                    raise
                time.sleep(min(20, 2 * attempt))
        if response is None:
            raise RuntimeError("provider did not return a response")
        with self._calls_lock:
            self.calls += 1
        choice = response.choices[0]
        content = choice.message.content or ""
        usage = getattr(response, "usage", None)
        return LLMResponse(
            content=content,
            token_usage={
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            },
            metadata={
                "response_id": getattr(response, "id", None),
                "response_model": getattr(response, "model", None),
                "finish_reason": getattr(choice, "finish_reason", None),
                "transport_attempt_count": attempt,
                "caller": dict(metadata or {}),
            },
        )

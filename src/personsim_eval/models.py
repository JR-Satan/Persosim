from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RoleSettings:
    role: str
    model: str = "deepseek-v4-flash"
    temperature: float = 0.0
    max_output_tokens: int = 1536
    timeout_seconds: int = 90
    max_retries: int = 1
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = field(default=None, repr=False)
    # Ask the provider to constrain the assistant message to one JSON object.
    # Only roles whose whole output is a JSON verdict (the judge) should set it.
    response_format_json: bool = False


@dataclass(frozen=True)
class LLMResponse:
    content: str
    token_usage: dict[str, int | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


ChatMessage = dict[str, Any]


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str = "text-embedding-3-large"
    dimensions: int | None = None
    timeout_seconds: int = 90
    max_retries: int = 1
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class EmbeddingResponse:
    vectors: list[list[float]]
    token_usage: dict[str, int | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

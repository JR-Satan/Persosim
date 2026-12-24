from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol


VISIBLE_ROLES = frozenset({"user", "assistant"})
SETTINGS = frozenset({"lifelong", "scaling"})


def _required_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True)
class TaskMemoryRecord:
    run_id: str
    setting: str
    memory_system: str
    persona_id: str
    task_id: str
    task_index: int
    period_id: str
    source_turns: tuple[dict[str, str], ...]
    interaction_success: bool

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "setting",
            "memory_system",
            "persona_id",
            "task_id",
            "period_id",
        ):
            _required_text(getattr(self, name), name)
        if self.setting not in SETTINGS:
            raise ValueError(f"setting must be one of {sorted(SETTINGS)}")
        if not isinstance(self.task_index, int) or self.task_index < 1:
            raise ValueError("task_index must be a positive integer")
        if not self.source_turns:
            raise ValueError("source_turns must contain assistant-visible turns")
        for turn in self.source_turns:
            if not isinstance(turn, dict) or set(turn) != {"role", "content"}:
                raise ValueError("each assistant-visible turn must contain role/content")
            if turn["role"] not in VISIBLE_ROLES or not str(turn["content"]).strip():
                raise ValueError("source_turns may contain assistant-visible user/assistant text only")
        if not isinstance(self.interaction_success, bool):
            raise ValueError("interaction_success must be boolean")

    @property
    def task_key(self) -> dict[str, str]:
        return {"persona_id": self.persona_id, "task_id": self.task_id}


@dataclass(frozen=True)
class MemoryCandidate:
    memory_system: str
    memory_id: str
    text: str
    source_user_id: str
    source_task_ids: tuple[str, ...]
    representation_type: str
    raw_score: float | None
    score_kind: str
    ranking_score: float | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "memory_system",
            "memory_id",
            "text",
            "source_user_id",
            "representation_type",
            "score_kind",
        ):
            _required_text(getattr(self, name), name)
        if not self.source_task_ids or any(
            not isinstance(value, str) or not value.strip()
            for value in self.source_task_ids
        ):
            raise ValueError("source_task_ids must contain non-empty task IDs")
        if len(set(self.source_task_ids)) != len(self.source_task_ids):
            raise ValueError("source_task_ids must not contain duplicates")
        for name in ("raw_score", "ranking_score"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, (int, float)) or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be finite when provided")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary")


@dataclass(frozen=True)
class WriteReceipt:
    task_id: str
    native_memory_ids: tuple[str, ...]
    native_memory_count: int
    llm_calls: int = 0
    embedding_calls: int = 0
    token_usage: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _required_text(self.task_id, "task_id")
        for name in (
            "native_memory_count",
            "llm_calls",
            "embedding_calls",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.native_memory_count != len(self.native_memory_ids):
            raise ValueError("native_memory_count differs from native_memory_ids")


class OnlineMemoryAdapter(Protocol):
    memory_system: str
    persona_id: str

    def write_task(self, record: TaskMemoryRecord) -> WriteReceipt: ...

    def retrieve_self(self, query: str, limit: int) -> list[MemoryCandidate]: ...

    def periodic_update(self, task_index: int, period_id: str) -> dict[str, Any]: ...

    def checkpoint(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


class FrozenPeerShard(Protocol):
    memory_system: str
    persona_id: str

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]: ...

    def close(self) -> None: ...


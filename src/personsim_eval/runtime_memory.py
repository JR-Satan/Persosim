"""NaiveRAG: recent transcript plus similarity-ranked older transcripts.

By default, recent and older transcripts share ``token_budget`` (normally
``LONG_TERM_MEMORY_TOKEN_BUDGET``), with recent taking priority.  Opting into
``recent_token_budget`` gives recent its own budget and leaves ``token_budget``
independently available for similarity-ranked older transcripts.  Both modes
keep whole turns while they fit and truncate only the turn that overflows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

from .fair_memory_protocol import (
    LONG_TERM_MEMORY_TOKEN_BUDGET,
    MEMORY_TOKEN_BUDGET_ENFORCED,
    TOKENIZER_ID,
)
from .models import EmbeddingSettings
from .exact_tokenizer import get_exact_encoding
from .runtime_embedding import EmbeddingClient


MemoryRecord = dict[str, Any]
MemoryVector = list[float]


class RuntimeMemoryStore(Protocol):
    def write(
        self,
        records: list[MemoryRecord],
        *,
        vectors: list[MemoryVector | None] | None = None,
    ) -> list[MemoryVector]:
        ...

    def retrieve(self, query: str, memory_count_limit: int) -> list[MemoryRecord]:
        ...


def render_source_turns(record: MemoryRecord) -> str:
    lines = []
    for turn in record.get("source_turns") or []:
        if not isinstance(turn, dict):
            continue
        role, content = turn.get("role"), turn.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        if content.strip():
            lines.append(f"{role}: {content.strip()}")
    return "\n".join(lines)


def count_agent_tokens(text: str) -> int:
    """Exact count under the shared o200k budget; never approximate/download."""
    return len(get_exact_encoding().encode(text))


def truncate_agent_tokens(text: str, limit: int) -> str:
    if limit < 1:
        return ""
    encoding = get_exact_encoding()
    return encoding.decode(encoding.encode(text)[:limit])


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("embedding vectors must be non-empty and have equal dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


class NoMemoryStore:
    def write(
        self,
        records: list[MemoryRecord],
        *,
        vectors: list[MemoryVector | None] | None = None,
    ) -> list[MemoryVector]:
        return []

    def retrieve(self, query: str, memory_count_limit: int) -> list[MemoryRecord]:
        return []


@dataclass
class _IndexedRecord:
    record: MemoryRecord
    vector: list[float]
    write_index: int
    rendered: str = field(default="")


class EmbeddingTranscriptMemoryStore:
    """Recent transcript plus similarity-ranked older transcripts, budgeted."""

    def __init__(
        self,
        *,
        client: EmbeddingClient,
        settings: EmbeddingSettings,
        token_budget: int = LONG_TERM_MEMORY_TOKEN_BUDGET,
        recent_token_budget: int | None = None,
    ) -> None:
        if token_budget < 1:
            raise ValueError("NaiveRAG token budget must be positive")
        if recent_token_budget is not None and recent_token_budget < 1:
            raise ValueError("NaiveRAG recent token budget must be positive")
        self.client = client
        self.settings = settings
        self.token_budget = token_budget
        self.recent_token_budget = recent_token_budget
        self._records: list[_IndexedRecord] = []
        self.last_retrieval_audit: dict[str, Any] = {}

    def write(
        self,
        records: list[MemoryRecord],
        *,
        vectors: list[MemoryVector | None] | None = None,
    ) -> list[MemoryVector]:
        prepared = [
            (index, record, render_source_turns(record))
            for index, record in enumerate(records)
        ]
        prepared = [row for row in prepared if row[2]]
        if not prepared:
            return []
        if vectors is None:
            resolved: list[MemoryVector | None] = [None] * len(records)
        else:
            if len(vectors) != len(records):
                raise ValueError("persisted vector count differs from memory record count")
            resolved = [list(vector) if vector is not None else None for vector in vectors]
        missing = [row for row in prepared if resolved[row[0]] is None]
        if missing:
            response = self.client.embed([text for _, _, text in missing], self.settings)
            if len(response.vectors) != len(missing):
                raise RuntimeError("embedding vector count differs from memory record count")
            for (index, _, _), vector in zip(missing, response.vectors):
                resolved[index] = list(vector)
        prepared_vectors = [resolved[index] for index, _, _ in prepared]
        if any(vector is None for vector in prepared_vectors):
            raise RuntimeError("memory embedding resolution left an empty vector")
        materialized = [list(vector or []) for vector in prepared_vectors]
        dimensions = {len(item.vector) for item in self._records}
        dimensions.update(len(vector) for vector in materialized)
        if len(dimensions) > 1:
            raise RuntimeError("embedding dimensions changed within one memory store")
        if not dimensions or 0 in dimensions:
            raise RuntimeError("memory embeddings must be non-empty")
        for (_, record, rendered), vector in zip(prepared, materialized):
            self._records.append(
                _IndexedRecord(
                    record=dict(record),
                    vector=list(vector),
                    write_index=len(self._records) + 1,
                    rendered=rendered,
                )
            )
        return materialized

    def retrieve(self, query: str, memory_count_limit: int) -> list[MemoryRecord]:
        """Return recent plus as many similarity-ranked older tasks as fit.

        ``memory_count_limit`` is a minimum, not a cap: at most two records are
        required (recent + one older), and more are added while the budget
        allows.  With ``recent_token_budget=None``, recent has priority and
        older tasks get the remainder of ``token_budget``.  A specified,
        positive ``recent_token_budget`` instead caps recent independently;
        older tasks always get ``token_budget``, without borrowing unused
        capacity from either part.  Failure to fit any older task is audited
        rather than fabricating a second record.  Both modes use the same
        whole-turn packing and overflow truncation.
        """
        if memory_count_limit <= 0 or not self._records:
            self.last_retrieval_audit = {**self._budget_audit(0), "selected": []}
            return []

        recent_budget = (
            self.token_budget if self.recent_token_budget is None else self.recent_token_budget
        )
        recent = self._records[-1]
        recent_turns, recent_tokens = self._budget_turns(
            recent.record.get("source_turns") or [], recent_budget
        )
        older_budget = (
            self.token_budget - recent_tokens
            if self.recent_token_budget is None
            else self.token_budget
        )
        recent_truncated = recent_tokens < count_agent_tokens(recent.rendered)
        result = [
            self._project(
                recent,
                retrieval_kind="recent",
                rank=1,
                source_turns=recent_turns,
            )
        ]
        older_used = 0
        selected_audit = [
            {
                "task_id": self._task_id(recent),
                "retrieval_kind": "recent",
                "rank": 1,
                "visible_token_count": recent_tokens,
                "truncated": recent_truncated,
            }
        ]
        if memory_count_limit == 1 or len(self._records) == 1:
            self.last_retrieval_audit = {
                **self._budget_audit(recent_tokens),
                "candidate_count": len(self._records) - 1,
                "selected": selected_audit,
            }
            return result

        query_vector = self.client.embed([query], self.settings).vectors[0]
        scored = [
            (_cosine(query_vector, item.vector), item.write_index, item)
            for item in self._records[:-1]
        ]
        # Best similarity first; on ties prefer the more recent older task.
        scored.sort(key=lambda row: (-row[0], -row[1]))
        decisions = []
        for score, _, item in scored:
            remaining = older_budget - older_used
            if remaining <= 0:
                decisions.append({"task_id": self._task_id(item), "selection": "budget_exhausted"})
                continue
            turns, visible_tokens = self._budget_turns(item.record.get("source_turns") or [], remaining)
            truncated = visible_tokens < count_agent_tokens(item.rendered)
            if visible_tokens <= 0 or not turns:
                decisions.append({"task_id": self._task_id(item), "selection": "budget_exhausted"})
                continue
            result.append(
                self._project(
                    item,
                    retrieval_kind="rag",
                    rank=len(result) + 1,
                    retrieval_score=round(score, 6),
                    source_turns=turns,
                )
            )
            older_used += visible_tokens
            decisions.append(
                {
                    "task_id": self._task_id(item),
                    "similarity": round(score, 6),
                    "visible_token_count": visible_tokens,
                    "truncated": truncated,
                    "selection": "selected" if not truncated else "selected_truncated",
                }
            )
            selected_audit.append(
                {
                    "task_id": self._task_id(item),
                    "retrieval_kind": "rag",
                    "rank": len(result),
                    "visible_token_count": visible_tokens,
                    "truncated": truncated,
                }
            )
            if older_used >= older_budget:
                break
        retrieval_failed = len(self._records) > 1 and len(result) == 1
        self.last_retrieval_audit = {
            "tokenizer": TOKENIZER_ID,
            **self._budget_audit(recent_tokens, older_used),
            "retrieval_failed": retrieval_failed,
            "retrieval_failure_reason": (
                (
                    "recent_exhausted_budget"
                    if self.recent_token_budget is None
                    else "older_budget_exhausted"
                )
                if retrieval_failed
                else None
            ),
            "budget_enforced": MEMORY_TOKEN_BUDGET_ENFORCED,
            "candidate_count": len(scored),
            "selected_older_task_count": len(result) - 1,
            "selected": selected_audit,
            "decisions": decisions,
        }
        return result

    def _budget_audit(self, recent_used: int, older_used: int = 0) -> dict[str, Any]:
        """Report independent caps, or the effective older remainder in shared mode."""
        separate = self.recent_token_budget is not None
        recent_budget = (
            self.token_budget if self.recent_token_budget is None else self.recent_token_budget
        )
        total_budget = self.token_budget + recent_budget if separate else self.token_budget
        return {
            "budget_mode": "separate" if separate else "shared",
            "recent_token_budget": recent_budget,
            "older_token_budget": self.token_budget if separate else self.token_budget - recent_used,
            "recent_used_tokens": recent_used,
            "older_used_tokens": older_used,
            "total_token_budget": total_budget,
            # Retain the existing aggregate fields for audit consumers.
            "budget": total_budget,
            "used_tokens": recent_used + older_used,
        }

    @staticmethod
    def _budget_turns(
        turns: list[dict[str, Any]], budget: int
    ) -> tuple[list[dict[str, Any]], int]:
        """Keep whole turns while they fit; truncate only the turn that overflows."""
        kept: list[dict[str, Any]] = []
        used = 0
        for turn in turns:
            role = str(turn.get("role") or "")
            content = str(turn.get("content") or "")
            if role not in {"user", "assistant"} or not content.strip():
                continue
            cost = count_agent_tokens(f"{role}: {content.strip()}") + 1
            if used + cost <= budget:
                kept.append({"role": role, "content": content})
                used += cost
                continue
            remaining = budget - used
            if remaining > 8:
                trimmed = truncate_agent_tokens(content, remaining - 8)
                if trimmed.strip():
                    kept.append({"role": role, "content": trimmed})
                    used += count_agent_tokens(f"{role}: {trimmed.strip()}") + 1
            break
        return kept, used

    @staticmethod
    def _task_id(item: _IndexedRecord) -> str:
        return str((item.record.get("task_key") or {}).get("task_id") or item.record.get("task_id") or "")

    @staticmethod
    def _project(
        item: _IndexedRecord,
        *,
        retrieval_kind: str,
        rank: int,
        retrieval_score: float | None = None,
        source_turns: list[dict[str, Any]] | None = None,
    ) -> MemoryRecord:
        projected = {
            key: value
            for key, value in item.record.items()
            if key
            in {
                "task_key",
                "task_id",
                "task_index",
                "interaction_success",
            }
        }
        # Only the budgeted turns are exposed; the stored record is untouched.
        projected["source_turns"] = (
            source_turns if source_turns is not None else (item.record.get("source_turns") or [])
        )
        projected["retrieval_kind"] = retrieval_kind
        projected["retrieval_score"] = retrieval_score
        projected["rank"] = rank
        return projected

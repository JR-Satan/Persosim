"""Deterministic, agent-visible packing for the fair-memory protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
import re
from typing import Any, Iterable

from personsim_eval import paths as repo_paths
from personsim_eval.exact_tokenizer import get_exact_encoding
from personsim_eval.fair_memory_protocol import (
    LONG_TERM_MEMORY_TOKEN_BUDGET,
    NATIVE_CANDIDATE_POOL_K,
    TOKENIZER_ID,
)

from .contracts import MemoryCandidate


PEER_MEMORY_PACKING_STRATEGY = "one_native_candidate_per_distinct_source_user_v1"
PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER = LONG_TERM_MEMORY_TOKEN_BUDGET


def _encoding():
    # Match the core's exact, verified local resource without hidden downloads.
    return get_exact_encoding()


def count_agent_tokens(text: str) -> int:
    return len(_encoding().encode(text))


def truncate_agent_tokens(text: str, limit: int) -> str:
    if limit < 1:
        raise ValueError("token truncation limit must be positive")
    encoding = _encoding()
    return encoding.decode(encoding.encode(text)[:limit])


@dataclass(frozen=True)
class PackedCandidates:
    selected: tuple[MemoryCandidate, ...]
    audit: dict[str, Any]


def pack_peer_candidates_per_source_user(
    candidates: Iterable[MemoryCandidate],
    *,
    token_budget_per_source_user: int = PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
) -> PackedCandidates:
    """Pack one selected peer example per source user with independent budgets.

    Scaling K is defined over distinct peer users.  Therefore each selected
    user's one native candidate receives the full peer-example allowance rather
    than competing with the other selected users for one shared envelope.
    Frozen peer pools represent completed Lifelong runs: task-ID leakage is
    prevented by the pool manager's same-task exclusion, not by target-run
    temporal filtering.
    """
    rows = tuple(candidates)
    if token_budget_per_source_user < 1:
        raise ValueError("peer token budget per source user must be positive")
    source_users = [candidate.source_user_id for candidate in rows]
    if len(set(source_users)) != len(source_users):
        raise ValueError("selected peer candidates must have distinct source users")

    selected: list[MemoryCandidate] = []
    per_source_audits: list[dict[str, Any]] = []
    for candidate in rows:
        packed = pack_long_term_candidates(
            (candidate,),
            recent_task_id=None,
            # A peer's Lifelong run is a completed, separate source corpus.
            # The current task ID itself is excluded before selection; applying
            # target-user chronology here would make early Scaling tasks unable
            # to receive any peer experience at all.
            current_task_index=None,
            token_budget=token_budget_per_source_user,
        )
        if len(packed.selected) != 1:
            raise ValueError("selected peer candidate was not visible after packing")
        selected.extend(packed.selected)
        per_source_audits.append(
            {
                "source_user_id": candidate.source_user_id,
                "memory_id": candidate.memory_id,
                "packing": packed.audit,
            }
        )

    return PackedCandidates(
        selected=tuple(selected),
        audit={
            "packing_strategy": PEER_MEMORY_PACKING_STRATEGY,
            "selected_peer_count": len(rows),
            "token_budget_per_source_user": token_budget_per_source_user,
            "total_token_budget": token_budget_per_source_user * len(rows),
            "total_visible_token_count": sum(
                item["packing"]["selected_token_count"] for item in per_source_audits
            ),
            "per_source": per_source_audits,
        },
    )


def pack_long_term_candidates(
    candidates: Iterable[MemoryCandidate],
    *,
    recent_task_id: str | None,
    current_task_index: int | None,
    token_budget: int = LONG_TERM_MEMORY_TOKEN_BUDGET,
) -> PackedCandidates:
    """Pack adapter-ranked candidates without using evaluator-side information."""
    if token_budget < 1:
        raise ValueError("long-term token budget must be positive")
    remaining = token_budget
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    selected: list[MemoryCandidate] = []
    decisions: list[dict[str, Any]] = []

    for rank, candidate in enumerate(candidates, start=1):
        original_tokens = count_agent_tokens(candidate.text)
        decision = {
            "adapter_rank": rank,
            "memory_id": candidate.memory_id,
            "source_task_ids": list(candidate.source_task_ids),
            "representation_type": candidate.representation_type,
            "original_token_count": original_tokens,
        }
        if recent_task_id and recent_task_id in candidate.source_task_ids:
            decision["selection"] = "excluded_common_recent_task"
        elif current_task_index is not None and any(
            (match := re.fullmatch(r"task_(\d+)", task_id)) is not None
            and int(match.group(1)) >= current_task_index
            for task_id in candidate.source_task_ids
        ):
            decision["selection"] = "excluded_current_or_future_task"
        elif candidate.memory_id in seen_ids:
            decision["selection"] = "excluded_duplicate_memory_id"
        elif candidate.text in seen_text:
            decision["selection"] = "excluded_duplicate_text"
        elif remaining == 0:
            decision["selection"] = "excluded_budget_exhausted"
        else:
            visible_tokens = min(original_tokens, remaining)
            visible_text = (
                candidate.text
                if visible_tokens == original_tokens
                else truncate_agent_tokens(candidate.text, visible_tokens)
            )
            metadata = {
                **candidate.metadata,
                "fair_protocol_original_token_count": original_tokens,
                "fair_protocol_visible_token_count": visible_tokens,
                "fair_protocol_truncated": visible_tokens < original_tokens,
            }
            selected_candidate = replace(candidate, text=visible_text, metadata=metadata)
            selected.append(selected_candidate)
            seen_ids.add(candidate.memory_id)
            seen_text.add(candidate.text)
            remaining -= visible_tokens
            decision.update(
                {
                    "selection": "selected" if visible_tokens == original_tokens else "selected_truncated",
                    "visible_token_count": visible_tokens,
                    "cumulative_token_count": token_budget - remaining,
                }
            )
        decisions.append(decision)

    return PackedCandidates(
        selected=tuple(selected),
        audit={
            "tokenizer": TOKENIZER_ID,
            "token_budget": token_budget,
            "candidate_pool_k": NATIVE_CANDIDATE_POOL_K,
            "recent_task_id_excluded": recent_task_id,
            "selected_memory_ids": [candidate.memory_id for candidate in selected],
            "selected_token_count": token_budget - remaining,
            "decisions": decisions,
        },
    )

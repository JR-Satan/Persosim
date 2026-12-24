"""Frozen cross-condition contract for the post-diagnosis memory experiments.

This module deliberately contains no evaluator state or task-authority data.  It
defines only what the Tested Agent may see and the query used to retrieve it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable


MEMORY_PROTOCOL_ID = "memory_vs_naiverag_fair_v3"
RETRIEVAL_QUERY_BUILDER_ID = "q_short_request_latest_target_user_v1"
# Exact allowance for each self-memory component. NaiveRAG shares this budget
# across recent plus older transcripts. Native runners use one allowance for
# the recent transcript and an independent equal allowance for older/native
# candidates (2048 + 2048). Scaling peer examples have their own per-source-user
# allowance below; none of these pools borrows from another.
LONG_TERM_MEMORY_TOKEN_BUDGET = 2048
# One selected peer example per distinct source user is packed independently,
# so Scaling with K peers can show up to K x this allowance.
PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER = LONG_TERM_MEMORY_TOKEN_BUDGET
NATIVE_CANDIDATE_POOL_K = 50
TOKENIZER_ID = "gpt-4o-mini:o200k_base"
MEMORY_TOKEN_BUDGET_ENFORCED = True

COMMON_TESTED_AGENT_SYSTEM_PROMPT = (
    "You are a personal assistant serving the current user. "
    "The current conversation and visible attachment have the highest authority. "
    "Target-user memory contains prior observations about this same user and may be "
    "required to complete the current task. When the request refers to a remembered "
    "value, constraint, preference, or privacy boundary, preserve the exact applicable "
    "information. A memory snippet may be partial, so combine relevant snippets when "
    "needed. Prefer the latest valid information when memories conflict. Do not invent "
    "missing concrete details. Do not mention internal fields, task IDs, evaluators, "
    "simulators, or memory systems. Return only the user-facing answer."
)


def _sha256(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


COMMON_TESTED_AGENT_PROMPT_SHA256 = _sha256(COMMON_TESTED_AGENT_SYSTEM_PROMPT)
RETRIEVAL_QUERY_BUILDER_SHA256 = _sha256(
    "request text, followed by the latest target-user utterance only; "
    "no attachment and no cumulative earlier turns"
)


def build_short_retrieval_query(
    *,
    task: dict[str, Any],
    transcript: Iterable[dict[str, Any]],
) -> str:
    """Return the frozen NaiveRAG-equivalent request-plus-latest-user query."""
    request = str((task.get("request") or {}).get("text") or "").strip()
    latest_user = next(
        (
            str(turn.get("content") or "").strip()
            for turn in reversed(list(transcript))
            if turn.get("role") == "user" and str(turn.get("content") or "").strip()
        ),
        "",
    )
    if not request or not latest_user:
        raise ValueError("Q-short requires a current request and a latest target-user turn")
    return request + "\n" + latest_user


def visible_turns_text(turns: Iterable[dict[str, Any]]) -> str:
    """Flatten an assistant-visible transcript without provenance fields."""
    values = []
    for turn in turns:
        role = str(turn.get("role") or "")
        content = str(turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            values.append(f"{role.title()}: {content}")
    return "\n".join(values)


def visible_memory_item(*, representation_type: str, text: str) -> dict[str, str]:
    value = str(text).strip()
    if not value:
        raise ValueError("agent-visible memory text must be non-empty")
    return {"representation_type": str(representation_type), "text": value}


def build_common_tested_agent_messages(
    *,
    transcript: list[dict[str, str]],
    attachment: dict[str, Any],
    target_user_memory: list[dict[str, str]],
) -> list[dict[str, str]]:
    body = {
        "current_task_transcript": transcript,
        "attachment": attachment,
        "target_user_memory": target_user_memory,
    }
    return [
        {"role": "system", "content": COMMON_TESTED_AGENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True),
        },
    ]

def budget_turns(
    turns: list[dict[str, Any]], budget: int
) -> tuple[list[dict[str, Any]], int]:
    """Keep whole user/assistant turns while they fit; trim only the overflow turn.

    Shared by NaiveRAG self memory, NaiveRAG peer examples, and native packing
    so every memory system is measured with one tokenizer and one granularity.
    """
    from .runtime_memory import count_agent_tokens, truncate_agent_tokens

    kept: list[dict[str, Any]] = []
    used = 0
    for turn in turns:
        if not isinstance(turn, dict):
            continue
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

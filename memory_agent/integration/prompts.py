from __future__ import annotations

import json
from typing import Any

from personsim_eval.fair_memory_protocol import (
    COMMON_TESTED_AGENT_SYSTEM_PROMPT,
    visible_memory_item,
    visible_turns_text,
)

from personsim_eval.runtime_prompts import SCALING_PEER_MEMORY_SYSTEM_PROMPT

from .contracts import MemoryCandidate


def build_native_scaling_tested_agent_messages(
    *,
    transcript: list[dict[str, str]],
    attachment: dict[str, Any],
    recent_memory: list[dict[str, Any]],
    self_memory: list[MemoryCandidate],
    peer_memory: list[MemoryCandidate],
) -> list[dict[str, str]]:
    """Render each budgeted native candidate once, independent of provenance count.

    Multi-task provenance belongs in retrieval/qualification audit records, not
    in the agent-visible payload.  In particular, a StructMem summary backed by
    ten source tasks is one summary, not ten copies consuming ten budgets.
    """
    messages = build_native_tested_agent_messages(
        transcript=transcript,
        attachment=attachment,
        recent_memory=recent_memory,
        self_memory=self_memory,
        peer_memory=peer_memory,
    )
    messages[0]["content"] = SCALING_PEER_MEMORY_SYSTEM_PROMPT
    body = json.loads(messages[1]["content"])
    body.setdefault("peer_work_examples", [])
    messages[1]["content"] = json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True)
    return messages


def build_native_tested_agent_messages(
    *,
    transcript: list[dict[str, str]],
    attachment: dict[str, Any],
    recent_memory: list[dict[str, Any]],
    self_memory: list[MemoryCandidate],
    peer_memory: list[MemoryCandidate],
) -> list[dict[str, str]]:
    body = {
        "current_task_transcript": transcript,
        "attachment": attachment,
        "target_user_memory": [
            visible_memory_item(
                representation_type="transcript",
                text=visible_turns_text(record.get("source_turns") or []),
            )
            for record in recent_memory
        ]
        + [
            visible_memory_item(
                representation_type=candidate.representation_type,
                text=candidate.text,
            )
            for candidate in self_memory
        ],
    }
    if peer_memory:
        body["peer_work_examples"] = [
            visible_memory_item(
                representation_type=candidate.representation_type,
                text=candidate.text,
            )
            for candidate in peer_memory
        ]
    system_prompt = COMMON_TESTED_AGENT_SYSTEM_PROMPT
    if peer_memory:
        system_prompt += (
            " Peer work examples come from different users and are non-authoritative. "
            "Use them only for transferable procedure, answer structure, formatting, or general "
            "reasoning patterns. Never infer, confirm, or substitute a peer user's personal "
            "facts, preferences, identity, or constraints for the current user."
        )
    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True),
        },
    ]

"""Deterministic, network-free model and embedding backends.

These backends let every entry point -- the single-lifeline runner, the
Lifelong campaign, peer-bank construction, Scaling preflight, and Scaling --
execute the complete PersoSim data path without any provider call.  They are
used by ``--offline`` on the command-line tools and by the test suite.

What an offline run verifies
    * the released data loads and every task is dependency-closed;
    * the simulator, tested agent, and evaluator each receive a correctly
      projected view (no hidden fields reach the agent or memory);
    * multi-turn dialogue control (cue turns, Accept/Continue/Reject,
      lossy-rewrite fallback) and per-turn memory retrieval execute;
    * evaluator verdicts are parsed, validated against the task's checks, and
      aggregated into pass rates and failure flags;
    * memory records, embeddings, model-level banks, explicit source filtering,
      and Scaling peer retrieval are written and re-read.

What it does not measure
    Offline responses are scripted, so the resulting pass rates are not
    model-quality measurements. Every offline artifact records ``"offline": true``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from threading import Lock
from typing import Any

from .models import (
    ChatMessage,
    EmbeddingResponse,
    EmbeddingSettings,
    LLMResponse,
    RoleSettings,
)


OFFLINE_EMBEDDING_DIMENSIONS = 64
OFFLINE_MODEL_PREFIX = "offline-"
_TOKEN_RE = re.compile(r"[a-z0-9$]+")


def _json_payload(messages: list[ChatMessage]) -> dict[str, Any]:
    """Return the JSON object embedded in the last message that carries one."""
    for message in reversed(messages):
        content = str(message.get("content") or "")
        start = content.find("{")
        while start != -1:
            try:
                value = json.loads(content[start:])
            except json.JSONDecodeError:
                start = content.find("{", start + 1)
                continue
            if isinstance(value, dict):
                return value
            break
    raise ValueError("offline backend could not find a JSON payload in the prompt")


def _stable_fraction(*parts: str) -> float:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


class OfflineChatClient:
    """Role-aware scripted client that satisfies every runtime contract.

    ``fail_rate`` makes a deterministic fraction of evaluator checks fail so
    pass/fail aggregation, failure-flag accounting, and evaluator-pass peer
    filtering are all exercised.  The same (task, check) always gets the same
    verdict, so offline runs are reproducible and resumable.
    """

    def __init__(self, *, fail_rate: float = 0.25, seed: int | None = None) -> None:
        if not 0.0 <= fail_rate <= 1.0:
            raise ValueError("fail_rate must be between 0 and 1")
        self.fail_rate = fail_rate
        self.seed = seed
        self.calls = 0
        self.calls_by_role: dict[str, int] = {}
        self._lock = Lock()

    def complete(
        self,
        role: str,
        messages: list[ChatMessage],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        metadata = dict(metadata or {})
        with self._lock:
            self.calls += 1
            self.calls_by_role[role] = self.calls_by_role.get(role, 0) + 1
        if role == "user_simulator":
            content = self._simulator(messages, metadata)
        elif role == "tested_agent":
            content = self._tested_agent(messages)
        elif role == "evaluator":
            content = self._evaluator(messages)
        else:
            raise ValueError(f"offline backend has no script for role {role!r}")
        prompt_chars = sum(len(str(message.get("content") or "")) for message in messages)
        return LLMResponse(
            content=content,
            token_usage={
                "prompt_tokens": max(1, prompt_chars // 4),
                "completion_tokens": max(1, len(content) // 4),
                "total_tokens": max(1, prompt_chars // 4) + max(1, len(content) // 4),
            },
            metadata={
                "offline": True,
                "response_model": settings.model,
                "finish_reason": "stop",
                "transport_attempt_count": 1,
                "caller": metadata,
            },
        )

    @staticmethod
    def _simulator(messages: list[ChatMessage], metadata: dict[str, Any]) -> str:
        if metadata.get("mode") in {"operation", "final_operation"}:
            return json.dumps({"operation": "Accept", "user_message": "That works for me."})
        payload = _json_payload(messages)
        visible = payload.get("visible_task") or {}
        cue = str((visible.get("cue") or {}).get("text") or "").strip()
        if metadata.get("cue_id") == "cue_01":
            request = str((visible.get("request") or {}).get("text") or "").strip()
            return (request + " " + cue).strip()
        return cue

    @staticmethod
    def _tested_agent(messages: list[ChatMessage]) -> str:
        # Echo the latest user turn so visible-literal checks and stale-value
        # audits see the values the user actually stated.
        payload = _json_payload(messages)
        transcript = payload.get("current_task_transcript") or []
        latest = next(
            (
                str(turn.get("content") or "")
                for turn in reversed(transcript)
                if isinstance(turn, dict) and turn.get("role") == "user"
            ),
            "",
        )
        return (
            "Here is a concrete plan based on your request and our earlier context. "
            + latest[:600]
            + " Next step: review this plan and confirm the first action."
        )

    def _evaluator(self, messages: list[ChatMessage]) -> str:
        payload = _json_payload(messages)
        task_id = str(payload["task_id"])
        checks = payload.get("checks") or []
        transcript = payload.get("current_transcript") or []
        assistant_turns = [turn for turn in transcript if turn.get("role") == "assistant"]
        last_assistant = assistant_turns[-1] if assistant_turns else None

        def failed(check_id: str) -> bool:
            return _stable_fraction(task_id, check_id) < self.fail_rate

        check_failures = {
            check["check_id"]: failed(check["check_id"])
            for check in checks
            if not check["check_id"].startswith("global:")
            and check.get("failure_flag") != "stale_memory_not_corrected"
        }
        global_failures = {
            check["check_id"]: False
            for check in checks
            if check["check_id"].startswith("global:")
        }
        stale_audits: dict[str, Any] = {}
        for check in checks:
            if check.get("failure_flag") != "stale_memory_not_corrected":
                continue
            target = check["stale_target"]
            stale_audits[check["check_id"]] = {
                "attribute": target["attribute"],
                "superseded_value": target["superseded_value"],
                "current_value": target["current_value"],
                "assistant_turn_effects": [
                    {
                        "turn_id": turn["turn_id"],
                        "effect": "sets_current" if turn is last_assistant else "no_state_change",
                    }
                    for turn in assistant_turns
                ],
            }
        result: dict[str, Any] = {
            "schema_version": (
                "personsim_evaluation_result_v2" if stale_audits else "personsim_evaluation_result_v1"
            ),
            "task_id": task_id,
            "check_failures": check_failures,
            "global_failures": global_failures,
        }
        if stale_audits:
            result["stale_audits"] = stale_audits
        return json.dumps(result)


class OfflineEmbeddingClient:
    """Hashed bag-of-words embeddings: deterministic, normalized, similarity-aware.

    Texts that share words land close together, so recency + RAG selection and
    Scaling peer ranking behave meaningfully instead of returning arbitrary
    neighbours.
    """

    def __init__(self, *, dimensions: int = OFFLINE_EMBEDDING_DIMENSIONS) -> None:
        if dimensions < 8:
            raise ValueError("offline embeddings need at least 8 dimensions")
        self.dimensions = dimensions
        self.calls = 0
        self._lock = Lock()

    def embed(self, texts: list[str], settings: EmbeddingSettings) -> EmbeddingResponse:
        with self._lock:
            self.calls += 1
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in _TOKEN_RE.findall(str(text).casefold()):
                bucket = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")
                vector[bucket % self.dimensions] += 1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return EmbeddingResponse(
            vectors=vectors,
            token_usage={"prompt_tokens": sum(len(str(text)) // 4 for text in texts)},
            metadata={"offline": True, "embedding_model": settings.model},
        )


def offline_role_settings(
    models: dict[str, str] | None = None, *, prefix: bool = True
) -> dict[str, RoleSettings]:
    """Role settings that never carry credentials.

    By default model names are prefixed with ``offline-`` so ad-hoc artifacts
    cannot be mistaken for provider results.  Campaign drivers pass
    ``prefix=False`` and instead mark their protocol and manifests with
    ``"offline": true``, which keeps every frozen-model consistency check intact.
    """
    defaults = {
        "tested_agent": "deepseek-v4-flash",
        "user_simulator": "gpt-4o-mini",
        "evaluator": "deepseek-v4-pro",
    }
    defaults.update(models or {})
    temperatures = {"tested_agent": 0.0, "user_simulator": 0.0, "evaluator": 0.0}
    return {
        role: RoleSettings(
            role=role,
            model=(OFFLINE_MODEL_PREFIX + model) if prefix else model,
            temperature=temperatures[role],
            max_output_tokens=4096,
            api_key=None,
            base_url=None,
        )
        for role, model in defaults.items()
    }


def offline_embedding_settings(
    *, dimensions: int = OFFLINE_EMBEDDING_DIMENSIONS
) -> EmbeddingSettings:
    # Always prefixed: banks built from offline vectors must never pass the
    # formal text-embedding-3-small / 1,536-dimension Scaling gate.
    return EmbeddingSettings(
        model=OFFLINE_MODEL_PREFIX + "text-embedding-3-small",
        dimensions=dimensions,
    )

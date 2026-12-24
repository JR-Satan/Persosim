from __future__ import annotations

import time

import hashlib
import json
import math
import sqlite3
import struct
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from .aggregate_runtime import project_tested_agent_view
from .fair_memory_protocol import (
    PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
    budget_turns,
    build_short_retrieval_query,
)
from .runtime_memory import count_agent_tokens
from .models import EmbeddingResponse, EmbeddingSettings, LLMResponse
from .population_experience import ELIGIBILITY_FILTER, UNFILTERED_FILTER
from .runtime_embedding import EmbeddingClient
from .runtime_prompts import (
    scaling_peer_policy_for_filter,
    build_scaling_tested_agent_messages,
)
from .scaling_preflight import (
    SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    SCALING_PEER_RETRIEVAL_SCOPE,
    select_distinct_user_top_k,
)


def build_scaling_retrieval_query(
    *,
    task: dict[str, Any],
    target_user_turns: list[str],
) -> str:
    """Compatibility entry point for the frozen common Q-short contract."""
    return build_short_retrieval_query(
        task=task,
        transcript=[{"role": "user", "content": turn} for turn in target_user_turns],
    )


class ScalingPeerMemoryIndex:
    """Read-only frozen Lifelong memories used as cross-user Scaling context."""

    def __init__(
        self,
        *,
        records: list[dict[str, Any]],
        persona_order: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.records = records
        self.persona_order = list(persona_order)
        self.metadata = dict(metadata or {})
        self.peer_policy = scaling_peer_policy_for_filter(
            str(self.metadata.get("peer_memory_eligibility_filter") or ELIGIBILITY_FILTER)
        )
        dimensions = {len(row["embedding"]) for row in records}
        if not records or len(dimensions) != 1 or 0 in dimensions:
            raise ValueError("peer memory index must contain one non-empty embedding dimension")
        self.embedding_dimensions = next(iter(dimensions))

    @classmethod
    def from_records(
        cls,
        records: list[dict[str, Any]],
        *,
        persona_order: list[str],
    ) -> ScalingPeerMemoryIndex:
        normalized = []
        for row in records:
            vector = row.get("embedding")
            if not isinstance(vector, list) or any(
                not isinstance(value, (int, float)) for value in vector
            ):
                raise ValueError("peer memory record has an invalid embedding")
            normalized.append({**row, "embedding": [float(value) for value in vector]})
        return cls(records=normalized, persona_order=persona_order)

    @classmethod
    def from_sqlite(cls, path: Path) -> ScalingPeerMemoryIndex:
        path = path.resolve()
        uri = "file:" + path.as_posix() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            metadata = {
                str(key): json.loads(value)
                for key, value in connection.execute(
                    "SELECT key, value_json FROM metadata"
                )
            }
            records = []
            for row in connection.execute(
                """
                SELECT persona_id, family_id, task_id, task_index,
                       interaction_success, source_turns_json,
                       embedding_dimensions, embedding_f32
                FROM memories
                ORDER BY row_index
                """
            ):
                dimensions = int(row[6])
                blob = bytes(row[7])
                if len(blob) != dimensions * 4:
                    raise ValueError("peer memory embedding blob size is invalid")
                records.append(
                    {
                        "persona_id": str(row[0]),
                        "family_id": str(row[1]),
                        "task_id": str(row[2]),
                        "task_index": int(row[3]),
                        "interaction_success": bool(row[4]),
                        "source_turns": json.loads(str(row[5])),
                        "embedding": list(
                            struct.unpack(f"<{dimensions}f", blob)
                        ),
                    }
                )
        persona_order = [str(value) for value in metadata.get("persona_ids") or []]
        if not persona_order:
            raise ValueError("peer memory SQLite metadata is missing persona order")
        return cls(records=records, persona_order=persona_order, metadata=metadata)

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        if len(left) != len(right) or not left:
            raise ValueError("query and peer memory embeddings must have equal dimensions")
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)

    def retrieve(
        self,
        *,
        query: str,
        target_persona_id: str,
        current_task_id: str,
        candidate_persona_ids: list[str],
        k: int,
        client: EmbeddingClient,
        settings: EmbeddingSettings,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        response = client.embed([query], settings)
        if len(response.vectors) != 1:
            raise RuntimeError("peer retrieval query did not return exactly one embedding")
        query_vector = list(response.vectors[0])
        if len(query_vector) != self.embedding_dimensions:
            raise ValueError("peer query embedding dimension differs from frozen memory bank")
        candidate_set = set(candidate_persona_ids)
        # Keep the frozen bank intact, including unsuccessful interactions. The
        # guarded prompt exposes their interaction_success flag and forbids using
        # failed records as successful templates or any peer record as fact authority.
        scored = [
            {
                **row,
                "similarity": self._cosine(query_vector, row["embedding"]),
            }
            for row in self.records
            if row["persona_id"] in candidate_set
            and row["persona_id"] != target_persona_id
            and row["task_id"] != current_task_id
        ]
        selected = select_distinct_user_top_k(
            scored,
            target_persona_id=target_persona_id,
            candidate_persona_ids=candidate_persona_ids,
            current_task_id=current_task_id,
            k=k,
        )
        retrieved = []
        peer_tokens_by_key: dict[tuple[str, str], int] = {}
        # Each selected peer example is packed independently under its own
        # per-source-user allowance, matching native Scaling packing.
        for row in selected:
            peer_turns, peer_tokens = budget_turns(
                list(row["source_turns"]), PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER
            )
            if not peer_turns:
                raise ValueError("selected peer example has no visible turns under the budget")
            peer_tokens_by_key[(row["persona_id"], row["task_id"])] = peer_tokens
            retrieved.append({
                "task_key": {
                    "persona_id": row["persona_id"],
                    "task_id": row["task_id"],
                },
                "task_id": row["task_id"],
                "task_index": row["task_index"],
                "source_turns": peer_turns,
                "interaction_success": row["interaction_success"],
                "retrieval_kind": "peer",
                # Cross-user memories can transfer procedure, never target-user facts.
                "memory_authority": "non_authoritative_peer_example",
                "peer_memory_policy_id": self.peer_policy["policy_id"],
                "peer_memory_prompt_sha256": self.peer_policy["prompt_sha256"],
                "retrieval_score": round(float(row["similarity"]), 6),
                "rank": row["selection_rank"],
            })
        audit_selected = [
            {
                "persona_id": row["persona_id"],
                "task_id": row["task_id"],
                "task_index": row["task_index"],
                "similarity": round(float(row["similarity"]), 9),
                "selection_rank": row["selection_rank"],
                "deleted_remaining_memory_count": row[
                    "deleted_remaining_memory_count"
                ],
                "visible_token_count": peer_tokens_by_key[
                    (row["persona_id"], row["task_id"])
                ],
            }
            for row in selected
        ]
        return retrieved, {
            "query_sha256": "sha256:"
            + hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "target_persona_id": target_persona_id,
            "current_task_id": current_task_id,
            "candidate_persona_count": len(candidate_persona_ids),
            "eligible_memory_count": len(scored),
            "requested_peer_k": k,
            "selected_peer_count": len(retrieved),
            "peer_token_budget_per_source_user": PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
            "selected": audit_selected,
        }


class ExactCachingEmbeddingClient:
    """Share exact query vectors between self and peer retrieval in one lifeline."""

    def __init__(self, client: EmbeddingClient) -> None:
        self.client = client
        self._cache: dict[tuple[str, int | None, str], list[float]] = {}
        self.calls = 0
        self.external_calls = 0

    def embed(
        self,
        texts: list[str],
        settings: EmbeddingSettings,
    ) -> EmbeddingResponse:
        self.calls += 1
        keys = [(settings.model, settings.dimensions, text) for text in texts]
        missing_keys = []
        missing_texts = []
        seen = set()
        for key, text in zip(keys, texts):
            if key not in self._cache and key not in seen:
                seen.add(key)
                missing_keys.append(key)
                missing_texts.append(text)
        metadata: dict[str, Any] = {"cache_hit_count": len(texts) - len(missing_texts)}
        token_usage: dict[str, int | None] = {}
        if missing_texts:
            response = self.client.embed(missing_texts, settings)
            if len(response.vectors) != len(missing_texts):
                raise RuntimeError("cached embedding client received a mismatched vector count")
            for key, vector in zip(missing_keys, response.vectors):
                self._cache[key] = list(vector)
            self.external_calls += 1
            metadata.update(response.metadata)
            token_usage.update(response.token_usage)
        return EmbeddingResponse(
            vectors=[list(self._cache[key]) for key in keys],
            token_usage=token_usage,
            metadata=metadata,
        )


@dataclass(frozen=True)
class ScalingRunConfig(AggregateRunConfig):
    condition_id: str = ""
    candidate_mode: str = ""
    peer_k: int = 1
    candidate_persona_ids: tuple[str, ...] = ()
    source_memory_sha256: str = ""


class ScalingLifelineRunner(AggregateLifelineRunner):
    """Fresh self-memory Lifeline with a frozen, distinct-user peer bank."""

    config: ScalingRunConfig

    def __init__(
        self,
        config: ScalingRunConfig,
        *,
        peer_index: ScalingPeerMemoryIndex,
        embedding_client: EmbeddingClient,
        **kwargs: Any,
    ) -> None:
        if config.candidate_mode not in {"similar_family", "all_user"}:
            raise ValueError("Scaling candidate_mode must be similar_family or all_user")
        if config.peer_k < 0 or config.peer_k > len(config.candidate_persona_ids):
            raise ValueError("Scaling peer_k must be nonnegative and within the candidate inventory")
        if len(set(config.candidate_persona_ids)) != len(config.candidate_persona_ids):
            raise ValueError("Scaling peer candidates must be distinct")
        if config.persona_id in config.candidate_persona_ids:
            raise ValueError("Scaling target persona cannot be a peer candidate")
        unknown_candidates = set(config.candidate_persona_ids) - set(peer_index.persona_order)
        if unknown_candidates:
            raise ValueError("Scaling peer candidates are absent from the frozen index")
        if config.candidate_mode == "similar_family":
            target_family = config.persona_id.split("_", 1)[0]
            if any(
                persona_id.split("_", 1)[0] != target_family
                for persona_id in config.candidate_persona_ids
            ):
                raise ValueError("similar-family candidates must share the target family")
        self.peer_index = peer_index
        self.peer_source_record_filter = str(
            self.peer_index.metadata.get("peer_memory_eligibility_filter") or ""
        )
        if self.peer_source_record_filter not in {
            "evaluator_pass_true_only_v1",
            ELIGIBILITY_FILTER,
            UNFILTERED_FILTER,
        }:
            raise ValueError("Scaling peer index has an unsupported source record filter")
        self.peer_policy = scaling_peer_policy_for_filter(self.peer_source_record_filter)
        self.cached_embedding_client = ExactCachingEmbeddingClient(embedding_client)
        self._active_peer_audits: list[dict[str, Any]] = []
        self._fixed_peer_memory: list[dict[str, Any]] | None = None
        self._fixed_peer_audit: dict[str, Any] | None = None
        super().__init__(
            config,
            embedding_client=self.cached_embedding_client,
            **kwargs,
        )

    def _agent_turn(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        turn_index: int,
    ) -> tuple[str, list[dict[str, Any]], LLMResponse]:
        target_user_turns = [
            str(turn["content"])
            for turn in transcript
            if turn.get("role") == "user"
        ]
        query = build_scaling_retrieval_query(
            task=task,
            target_user_turns=target_user_turns,
        )
        self_memory = self.memory_store.retrieve(query, self.config.memory_count_limit)
        retrieval_failed = self._note_retrieval_failure(
            self_memory,
            expected_rag=len(self._completed_memory_task_ids) >= 2,
        )
        self._validate_memory_context(
            self_memory,
            allow_recent_only=retrieval_failed,
            expected_persona_id=key[0],
            expected_recent_task_id=(
                self._completed_memory_task_ids[-1]
                if self._completed_memory_task_ids
                else None
            ),
            expect_rag=len(self._completed_memory_task_ids) >= 2,
        )
        if self.config.peer_k == 0:
            # K=0 is a same-protocol no-peer control: keep the guarded Scaling
            # prompt, self-memory, query construction and turn schedule intact,
            # but never touch the peer index or issue a peer embedding call.
            if turn_index not in {2, 4, 6}:
                raise ValueError(f"unsupported Scaling tested-agent turn: {turn_index}")
            retrieval_stage = (
                "opening" if turn_index == 2
                else "clarification" if turn_index == 4
                else "frozen_reuse"
            )
            peer_memory = []
            peer_audit = {
                "turn_index": turn_index,
                "retrieval_stage": retrieval_stage,
                "retrieval_executed": False,
                "candidate_mode": self.config.candidate_mode,
                "query": query,
                "target_user_turn_count": len(target_user_turns),
                "requested_peer_k": 0,
                "selected_peer_count": 0,
                "selected": [],
            }
            if turn_index == 4:
                self._fixed_peer_memory = []
                self._fixed_peer_audit = copy.deepcopy(peer_audit)
            elif turn_index == 6:
                if self._fixed_peer_memory is None or self._fixed_peer_audit is None:
                    raise RuntimeError("K=0 peer control was not frozen after clarification")
                peer_audit.update(
                    {
                        "reused_from_stage": "clarification",
                        "reused_from_turn_index": 4,
                    }
                )
        elif turn_index in {2, 4}:
            retrieval_stage = "opening" if turn_index == 2 else "clarification"
            peer_memory, peer_audit = self.peer_index.retrieve(
                query=query,
                target_persona_id=key[0],
                current_task_id=key[1],
                candidate_persona_ids=list(self.config.candidate_persona_ids),
                k=self.config.peer_k,
                client=self.cached_embedding_client,
                settings=self.embedding_settings,
            )
            peer_audit.update(
                {
                    "turn_index": turn_index,
                    "retrieval_stage": retrieval_stage,
                    "retrieval_executed": True,
                    "candidate_mode": self.config.candidate_mode,
                    "query": query,
                    "target_user_turn_count": len(target_user_turns),
                }
            )
            if retrieval_stage == "clarification":
                # Stage two replaces stage one. Any later tested-agent turn must
                # reuse this exact selection instead of creating a feedback loop.
                self._fixed_peer_memory = copy.deepcopy(peer_memory)
                self._fixed_peer_audit = copy.deepcopy(peer_audit)
        elif turn_index == 6:
            if self._fixed_peer_memory is None or self._fixed_peer_audit is None:
                raise RuntimeError("peer memory was not frozen after clarification retrieval")
            peer_memory = copy.deepcopy(self._fixed_peer_memory)
            peer_audit = {
                "turn_index": turn_index,
                "retrieval_stage": "frozen_reuse",
                "retrieval_executed": False,
                "reused_from_stage": "clarification",
                "reused_from_turn_index": 4,
                "candidate_mode": self.config.candidate_mode,
                "requested_peer_k": self.config.peer_k,
                "selected_peer_count": len(peer_memory),
                "selected": copy.deepcopy(self._fixed_peer_audit["selected"]),
            }
        else:
            raise ValueError(f"unsupported Scaling tested-agent turn: {turn_index}")
        self._active_peer_audits.append(peer_audit)
        tested_view = project_tested_agent_view(
            self._bundle,
            key[0],
            key[1],
            self_memory,
        )
        retrieved = list(tested_view["retrieved_memory"]) + peer_memory
        response = None
        answer = ""
        for attempt in range(1, 6):
            response = self._complete(
                "tested_agent",
                build_scaling_tested_agent_messages(
                    transcript=self._clean_transcript(transcript),
                    attachment=tested_view["attachment"],
                    retrieved_memory=retrieved,
                    system_prompt=self.peer_policy["system_prompt"],
                ),
                {
                    "persona_id": key[0],
                    "task_id": key[1],
                    "turn_index": turn_index,
                    "self_memory_count": len(self_memory),
                    "peer_memory_count": len(peer_memory),
                    "condition_id": self.config.condition_id,
                    "attempt": attempt,
                },
            )
            answer = response.content.strip()
            if answer:
                break
            time.sleep(min(20, 2 ** attempt))
        if not answer:
            raise ValueError(
                f"{key[1]}: tested agent returned an empty answer after 5 attempts"
            )
        return answer, retrieved, response

    def build_evaluator_input(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        retrieved_memory: list[dict[str, Any]],
        tested_agent_answer: str,
    ) -> dict[str, Any]:
        self_memory = [
            row for row in retrieved_memory if row.get("retrieval_kind") != "peer"
        ]
        peer_memory = [
            row for row in retrieved_memory if row.get("retrieval_kind") == "peer"
        ]
        evaluator_input = super().build_evaluator_input(
            key=key,
            task=task,
            transcript=transcript,
            retrieved_memory=self_memory,
            tested_agent_answer=tested_agent_answer,
        )
        evaluator_input["peer_memory_context"] = [
            {
                "task_key": copy.deepcopy(row["task_key"]),
                "source_turns": copy.deepcopy(row["source_turns"]),
                "interaction_success": row.get("interaction_success"),
                "memory_authority": row.get("memory_authority"),
                "peer_memory_policy_id": row.get("peer_memory_policy_id"),
                "retrieval_score": row.get("retrieval_score"),
                "rank": row.get("rank"),
            }
            for row in peer_memory
        ]
        evaluator_input["scaling_condition"] = {
            "condition_id": self.config.condition_id,
            "candidate_mode": self.config.candidate_mode,
            "peer_k": self.config.peer_k,
            "peer_memory_policy_id": self.peer_policy["policy_id"],
            "peer_memory_prompt_sha256": self.peer_policy["prompt_sha256"],
            "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
            "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
        }
        return evaluator_input

    def _run_task_interaction(
        self,
        *,
        key: tuple[str, str],
        persona: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        self._active_peer_audits = []
        self._fixed_peer_memory = None
        self._fixed_peer_audit = None
        result, memory_record, evaluator_input = super()._run_task_interaction(
            key=key,
            persona=persona,
        )
        result["setting"] = "scaling"
        result["condition_id"] = self.config.condition_id
        result["candidate_mode"] = self.config.candidate_mode
        result["peer_k"] = self.config.peer_k
        result["peer_memory_policy_id"] = self.peer_policy["policy_id"]
        result["peer_memory_prompt_sha256"] = self.peer_policy["prompt_sha256"]
        result["peer_retrieval_scope"] = SCALING_PEER_RETRIEVAL_SCOPE
        result["peer_retrieval_schedule_id"] = SCALING_PEER_RETRIEVAL_SCHEDULE_ID
        result["peer_retrievals_by_turn"] = copy.deepcopy(self._active_peer_audits)
        return result, memory_record, evaluator_input

    def _run_config_record(self, selected: list[tuple[str, str]]) -> dict[str, Any]:
        record = super()._run_config_record(selected)
        evaluation_policy = (
            "independent_ds_kimi_votes_ds_tiebreak_v1"
            if self.config.evaluation_strategy == "2plus1"
            else "single_call_no_adjudication_v1"
        )
        evaluation_protocol = (
            "async_2plus1"
            if self.config.evaluation_strategy == "2plus1"
            else "single_evaluation"
        )
        protocol_version = "v4" if self.config.recent_token_budget is not None else "v3"
        failed_peer_handling = (
            "not_present_after_source_filter"
            if self.peer_source_record_filter == ELIGIBILITY_FILTER
            else "retrievable_not_successful_template"
        )
        record.update(
            {
                "schema_version": "personsim_scaling_run_config_v3",
                "setting": "scaling",
                "protocol": (
                    "fresh_self_memory_two_stage_peer_top_k_"
                    f"{evaluation_protocol}_{protocol_version}"
                ),
                "evaluation_policy": evaluation_policy,
                "condition_id": self.config.condition_id,
                "candidate_mode": self.config.candidate_mode,
                "peer_k": self.config.peer_k,
                "candidate_persona_ids": list(self.config.candidate_persona_ids),
                "source_memory_sha256": self.config.source_memory_sha256,
                "initial_self_memory": "empty",
                "peer_memory_access": "read_only",
                "peer_memory_policy_id": self.peer_policy["policy_id"],
                "peer_memory_prompt_sha256": self.peer_policy["prompt_sha256"],
                "peer_memory_authority": "non_authoritative_procedure_only",
                "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
                "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
                "peer_k_interpretation": "K distinct peer users per retrieval stage",
                "peer_source_record_filter": self.peer_source_record_filter,
                "failed_peer_interaction_handling": failed_peer_handling,
            }
        )
        return record

    @staticmethod
    def _validate_resume_config(
        *,
        existing: dict[str, Any],
        current: dict[str, Any],
    ) -> None:
        AggregateLifelineRunner._validate_resume_config(
            existing=existing,
            current=current,
        )
        fields = (
            "protocol",
            "evaluation_policy",
            "condition_id",
            "candidate_mode",
            "peer_k",
            "candidate_persona_ids",
            "source_memory_sha256",
            "initial_self_memory",
            "peer_memory_policy_id",
            "peer_memory_prompt_sha256",
            "peer_retrieval_scope",
            "peer_retrieval_schedule_id",
            "peer_source_record_filter",
            "failed_peer_interaction_handling",
        )
        mismatches = [field for field in fields if existing.get(field) != current.get(field)]
        if mismatches:
            raise ValueError(
                "Scaling resume configuration mismatch: " + ", ".join(mismatches)
            )

    def _summary(
        self,
        results: list[dict[str, Any]],
        *,
        status: str,
        interaction_completed_task_count: int | None = None,
    ) -> dict[str, Any]:
        summary = super()._summary(
            results,
            status=status,
            interaction_completed_task_count=interaction_completed_task_count,
        )
        summary.update(
            {
                "schema_version": "personsim_scaling_summary_v3",
                "setting": "scaling",
                "condition_id": self.config.condition_id,
                "candidate_mode": self.config.candidate_mode,
                "peer_k": self.config.peer_k,
                "peer_memory_policy_id": self.peer_policy["policy_id"],
                "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
                "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
            }
        )
        return summary

    def _evaluation_attempt_limit(self, *, has_stale_checks: bool) -> int:
        return 1

    def _evaluate_record(
        self,
        *,
        key: tuple[str, str],
        evaluator_input: dict[str, Any],
    ) -> dict[str, Any]:
        row = super()._evaluate_record(key=key, evaluator_input=evaluator_input)
        if row["evaluation"].get("pass") is None:
            raise RuntimeError(
                f"{key[1]}: single evaluator call returned an invalid result; retry pending"
            )
        return row

    def _write_peer_audit(self) -> None:
        interactions = self._read_jsonl(self.output_dir / "interaction_results.jsonl")
        rows = [
            {
                "schema_version": "personsim_scaling_peer_retrieval_audit_v3",
                "run_id": self.config.run_id,
                "condition_id": self.config.condition_id,
                "peer_memory_policy_id": self.peer_policy["policy_id"],
                "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
                "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
                "task_key": copy.deepcopy(row["task_key"]),
                "task_index": row["task_index"],
                "retrievals_by_turn": copy.deepcopy(
                    row.get("peer_retrievals_by_turn") or []
                ),
            }
            for row in interactions
        ]
        self._write_jsonl(self.output_dir / "peer_retrievals.jsonl", rows)

    def run(self) -> dict[str, Any]:
        try:
            return super().run()
        finally:
            if self.output_dir.is_dir():
                self._write_peer_audit()

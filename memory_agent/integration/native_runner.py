from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from personsim_eval.aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from personsim_eval.fair_memory_protocol import (
    COMMON_TESTED_AGENT_PROMPT_SHA256,
    LONG_TERM_MEMORY_TOKEN_BUDGET,
    MEMORY_PROTOCOL_ID,
    RETRIEVAL_QUERY_BUILDER_ID,
    RETRIEVAL_QUERY_BUILDER_SHA256,
    build_short_retrieval_query,
)
from personsim_eval.models import LLMResponse
from personsim_eval.runtime_prompts import (
    SCALING_PEER_MEMORY_POLICY_ID,
    SCALING_PEER_MEMORY_PROMPT_SHA256,
)

from .contracts import MemoryCandidate
from .fair_retrieval import (
    NATIVE_CANDIDATE_POOL_K,
    PEER_MEMORY_PACKING_STRATEGY,
    PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
    pack_long_term_candidates,
    pack_peer_candidates_per_source_user,
)
from .pool_manager import PopulationPoolManager
from .prompts import (
    build_native_tested_agent_messages,
    build_native_scaling_tested_agent_messages,
)


_TASK_ID_RE = re.compile(r"^task_(\d+)$")
SCALING_PEER_RETRIEVAL_SCOPE = "two_stage_per_task"
SCALING_PEER_RETRIEVAL_SCHEDULE_ID = "two_stage_cumulative_user_query_then_freeze_v1"
SCALING_PEER_QUERY_BUILDER_ID = "scaling_request_attachment_cumulative_target_users_v1"
SCALING_PEER_SAME_TASK_ID_EXCLUDED = True
NATIVE_SCALING_PROMPT_REPRESENTATION_ID = "one_visible_candidate_per_native_memory_v2"
NATIVE_RECENT_MEMORY_TOKEN_BUDGET = LONG_TERM_MEMORY_TOKEN_BUDGET
NATIVE_OLDER_MEMORY_TOKEN_BUDGET = LONG_TERM_MEMORY_TOKEN_BUDGET
NATIVE_MEMORY_TOKEN_BUDGET = (
    NATIVE_RECENT_MEMORY_TOKEN_BUDGET + NATIVE_OLDER_MEMORY_TOKEN_BUDGET
)
NATIVE_MEMORY_BUDGET_SCOPE = (
    "recent transcript plus independent native older-memory pool"
)
NATIVE_MEMORY_PROTOCOL_ID = "native_independent_recent_older_v4"
NATIVE_SIMULATOR_CONTINUITY_PROTOCOL_ID = "transcript_independent_recent_older_v1"
SCALING_PEER_QUERY_BUILDER_SHA256 = "sha256:" + hashlib.sha256(
    b"canonical request + visible attachment + cumulative natural target-user turns"
).hexdigest()
_EVALUATOR_RETRIEVAL_KEYS = (
    "task_key",
    "task_id",
    "task_index",
    "source_turns",
    "interaction_success",
    "retrieval_kind",
    "retrieval_score",
    "rank",
)


def _task_index(task_id: str, candidate: MemoryCandidate) -> int:
    value = candidate.metadata.get("task_index")
    if isinstance(value, int) and value > 0:
        return value
    match = _TASK_ID_RE.fullmatch(task_id)
    if match is None:
        raise ValueError(f"native memory provenance has an invalid task ID: {task_id}")
    return int(match.group(1))


def _audit_candidate(
    candidate: MemoryCandidate,
    *,
    retrieval_kind: str,
    rank: int,
) -> list[dict[str, Any]]:
    records = []
    for task_id in candidate.source_task_ids:
        record = {
                "task_key": {
                    "persona_id": candidate.source_user_id,
                    "task_id": task_id,
                },
                "task_id": task_id,
                "task_index": _task_index(task_id, candidate),
                "source_turns": [{"role": "user", "content": candidate.text}],
                "interaction_success": candidate.metadata.get("interaction_success") is True,
                "retrieval_kind": retrieval_kind,
                "retrieval_score": candidate.raw_score,
                "rank": rank,
                "representation_type": candidate.representation_type,
            }
        if retrieval_kind == "peer":
            record.update(
                {
                    "memory_authority": "non_authoritative_peer_example",
                    "peer_memory_policy_id": SCALING_PEER_MEMORY_POLICY_ID,
                }
            )
        records.append(record)
    return records


class NativeLifelineRunner(AggregateLifelineRunner):
    """PersonSim runner whose Tested Agent reads a native memory adapter."""

    def __init__(self, config: AggregateRunConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        native_adapter = getattr(self.memory_store, "native_adapter", None)
        if native_adapter is None:
            raise ValueError("NativeLifelineRunner requires a DualWriteStore-like memory store")
        if native_adapter.persona_id != config.persona_id:
            raise ValueError("native adapter persona differs from runner persona")
        self.native_adapter = native_adapter
        if config.recent_token_budget is not None:
            transcript_store = getattr(self.memory_store, "transcript_store", None)
            if (
                config.recent_token_budget != NATIVE_RECENT_MEMORY_TOKEN_BUDGET
                or getattr(transcript_store, "recent_token_budget", None)
                != NATIVE_RECENT_MEMORY_TOKEN_BUDGET
                or getattr(transcript_store, "token_budget", None)
                != NATIVE_OLDER_MEMORY_TOKEN_BUDGET
            ):
                raise ValueError("new native runs require independent simulator recent/older budgets")
        self._active_native_retrievals: list[dict[str, Any]] = []

    def _peer_candidates(
        self,
        *,
        query: str,
        key: tuple[str, str],
        turn_index: int,
        task: dict[str, Any] | None = None,
        transcript: list[dict[str, Any]] | None = None,
    ) -> list[MemoryCandidate]:
        return []

    def _agent_turn(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        turn_index: int,
    ) -> tuple[str, list[dict[str, Any]], LLMResponse]:
        query = build_short_retrieval_query(task=task, transcript=transcript)
        continuity = self.memory_store.retrieve(query, self.config.memory_count_limit)
        recent_memory = [
            copy.deepcopy(record)
            for record in continuity
            if record.get("retrieval_kind") == "recent"
        ][:1]
        raw_self_candidates = self.native_adapter.retrieve_self(
            query, limit=NATIVE_CANDIDATE_POOL_K
        )
        for candidate in raw_self_candidates:
            if candidate.memory_system != self.native_adapter.memory_system:
                raise ValueError("self retrieval returned another memory system")
            if candidate.source_user_id != key[0]:
                raise ValueError("self retrieval returned another user")
        packed_self = pack_long_term_candidates(
            raw_self_candidates,
            recent_task_id=(
                str((recent_memory[0].get("task_key") or {}).get("task_id") or "")
                if recent_memory
                else None
            ),
            current_task_index=int(task["task_index"]),
        )
        raw_peer_candidates = self._peer_candidates(
            query=query,
            key=key,
            turn_index=turn_index,
            task=task,
            transcript=transcript,
        )
        # Peer memory has a separate *per selected source user* budget.  Thus
        # K=2 exposes two independently packed examples (up to 2 x 2,048
        # tokens), without consuming target-user self-memory capacity.
        packed_peer = pack_peer_candidates_per_source_user(raw_peer_candidates)
        self_candidates = list(packed_self.selected)
        peer_candidates = list(packed_peer.selected)

        self_records = []
        for index, candidate in enumerate(self_candidates, 1):
            self_records.extend(
                _audit_candidate(candidate, retrieval_kind="rag", rank=index + 1)
            )
        peer_records = []
        for index, candidate in enumerate(peer_candidates, 1):
            peer_records.extend(
                _audit_candidate(candidate, retrieval_kind="peer", rank=index)
            )

        # Match AggregateLifelineRunner: an empty completion is a transient
        # transport-quality event and receives the same five backoff attempts.
        response = None
        answer = ""
        for attempt in range(1, 6):
            response = self._complete(
                "tested_agent",
                (
                    build_native_scaling_tested_agent_messages(
                        transcript=self._clean_transcript(transcript),
                        attachment=copy.deepcopy(task["attachment"]),
                        recent_memory=recent_memory,
                        self_memory=self_candidates,
                        peer_memory=peer_candidates,
                    )
                    if isinstance(self.config, NativeScalingRunConfig)
                    else build_native_tested_agent_messages(
                        transcript=self._clean_transcript(transcript),
                        attachment=copy.deepcopy(task["attachment"]),
                        recent_memory=recent_memory,
                        self_memory=self_candidates,
                        peer_memory=peer_candidates,
                    )
                ),
                {
                    "persona_id": key[0],
                    "task_id": key[1],
                    "turn_index": turn_index,
                    "native_self_memory_count": len(self_candidates),
                    "native_peer_memory_count": len(peer_candidates),
                    "attempt": attempt,
                },
            )
            answer = response.content.strip()
            if answer:
                break
            time.sleep(min(20, 2 ** attempt))
        if not answer:
            details = response.metadata if response is not None else {}
            usage = response.token_usage if response is not None else {}
            raise ValueError(
                f"{key[1]}: tested agent returned an empty answer after 5 attempts; "
                f"finish_reason={details.get('finish_reason')}; "
                f"response_model={details.get('response_model')}; "
                f"prompt_tokens={usage.get('prompt_tokens')}; "
                f"completion_tokens={usage.get('completion_tokens')}"
            )

        audit_records = list(recent_memory)
        audit_records.extend(self_records)
        audit_records.extend(peer_records)
        self._active_native_retrievals.append(
            {
                "turn_index": turn_index,
                "query": query,
                "self": [asdict(candidate) for candidate in self_candidates],
                "peer": [asdict(candidate) for candidate in peer_candidates],
                "self_packing": packed_self.audit,
                "peer_packing": packed_peer.audit,
                "peer_schedule": copy.deepcopy(
                    getattr(self, "_current_peer_schedule", None)
                ),
            }
        )
        return answer, audit_records, response

    def _run_task_interaction(self, **kwargs: Any):
        self._active_native_retrievals = []
        result, memory_record, evaluator_input = super()._run_task_interaction(**kwargs)
        result["setting"] = self.config.setting if hasattr(self.config, "setting") else "lifelong"
        result["native_retrievals_by_turn"] = copy.deepcopy(
            self._active_native_retrievals
        )
        return result, memory_record, evaluator_input

    @staticmethod
    def _evaluator_retrieval_records(
        retrieved_memory: list[dict[str, Any]], *, target_persona_id: str
    ) -> list[dict[str, Any]]:
        """Project Agent retrieval into the Evaluator's transcript-only contract.

        Native candidates carry an Agent-facing representation type, and Scaling
        candidates can additionally carry peer-policy audit fields.  Those are
        intentionally not part of the on-policy transcript records accepted by
        the Evaluator.  Peer examples are also not target-user evidence, so they
        must never be used by the target-user memory retrieval gate.
        """
        projected: list[dict[str, Any]] = []
        for record in retrieved_memory:
            task_key = record.get("task_key") or {}
            if task_key.get("persona_id") != target_persona_id:
                continue
            projected.append(
                {
                    field: copy.deepcopy(record[field])
                    for field in _EVALUATOR_RETRIEVAL_KEYS
                    if field in record
                }
            )
        return projected

    def build_evaluator_input(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        retrieved_memory: list[dict[str, Any]],
        tested_agent_answer: str,
    ) -> dict[str, Any]:
        return super().build_evaluator_input(
            key=key,
            task=task,
            transcript=transcript,
            retrieved_memory=self._evaluator_retrieval_records(
                retrieved_memory, target_persona_id=key[0]
            ),
            tested_agent_answer=tested_agent_answer,
        )

    def _run_config_record(self, selected: list[tuple[str, str]]) -> dict[str, Any]:
        value = super()._run_config_record(selected)
        value["setting"] = getattr(self.config, "setting", "lifelong")
        value["memory_system"] = self.native_adapter.memory_system
        value["native_protocol"] = MEMORY_PROTOCOL_ID
        value["tested_agent_prompt_sha256"] = COMMON_TESTED_AGENT_PROMPT_SHA256
        value["retrieval_query_builder_id"] = RETRIEVAL_QUERY_BUILDER_ID
        value["retrieval_query_builder_sha256"] = RETRIEVAL_QUERY_BUILDER_SHA256
        if self.config.recent_token_budget is not None:
            value.update({
                "native_protocol": NATIVE_MEMORY_PROTOCOL_ID,
                "memory_protocol_id": NATIVE_MEMORY_PROTOCOL_ID,
                "simulator_continuity_protocol_id": NATIVE_SIMULATOR_CONTINUITY_PROTOCOL_ID,
                "simulator_recent_memory_token_budget": NATIVE_RECENT_MEMORY_TOKEN_BUDGET,
                "simulator_older_memory_token_budget": NATIVE_OLDER_MEMORY_TOKEN_BUDGET,
                "simulator_memory_token_budget": NATIVE_MEMORY_TOKEN_BUDGET,
                "simulator_memory_budget_scope": "independent recent and older transcript pools",
            })
        # User-approved split accounting for every native setting: recent plus
        # an independent older 2048-token pool. Peer examples remain separate.
        value.update({
            "recent_memory_token_budget": NATIVE_RECENT_MEMORY_TOKEN_BUDGET,
            "older_memory_token_budget": NATIVE_OLDER_MEMORY_TOKEN_BUDGET,
            "memory_token_budget": NATIVE_MEMORY_TOKEN_BUDGET,
            "memory_budget_scope": NATIVE_MEMORY_BUDGET_SCOPE,
        })
        if isinstance(self.config, NativeScalingRunConfig):
            value["condition_id"] = self.config.condition_id
            value["candidate_user_ids"] = list(self.config.candidate_user_ids)
            value["peer_k"] = self.config.peer_k
            value["scaling_preflight_schema_version"] = (
                self.config.scaling_preflight_schema_version
            )
            value["scaling_preflight_sha256"] = self.config.scaling_preflight_sha256
            validated_preflight = getattr(self, "validated_scaling_preflight", None)
            if validated_preflight is not None:
                # Local import avoids the preflight/native-runner constants cycle.
                from .scaling_preflight import native_scaling_evaluation_binding

                value.update(
                    native_scaling_evaluation_binding(validated_preflight.document)
                )
            value["evaluator_secondary_model"] = self.config.evaluator_secondary_model
            embedding_settings = getattr(self, "embedding_settings", None)
            value["embedding_model"] = (
                embedding_settings.model if embedding_settings is not None else None
            )
            value["peer_memory_policy_id"] = SCALING_PEER_MEMORY_POLICY_ID
            value["peer_memory_prompt_sha256"] = SCALING_PEER_MEMORY_PROMPT_SHA256
            value["peer_retrieval_scope"] = SCALING_PEER_RETRIEVAL_SCOPE
            value["peer_retrieval_schedule_id"] = SCALING_PEER_RETRIEVAL_SCHEDULE_ID
            value["peer_retrieval_query_builder_id"] = SCALING_PEER_QUERY_BUILDER_ID
            value["peer_retrieval_query_builder_sha256"] = SCALING_PEER_QUERY_BUILDER_SHA256
            value["peer_memory_packing_strategy"] = PEER_MEMORY_PACKING_STRATEGY
            value["peer_memory_token_budget_per_selected_source_user"] = (
                PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER
            )
            value["peer_memory_total_token_budget"] = (
                PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER * self.config.peer_k
            )
            value["peer_same_task_id_excluded"] = SCALING_PEER_SAME_TASK_ID_EXCLUDED
            value["native_scaling_prompt_representation_id"] = NATIVE_SCALING_PROMPT_REPRESENTATION_ID
            value["peer_target_task_index_future_filter"] = False
        return value

    @staticmethod
    def _validate_resume_config(
        *, existing: dict[str, Any], current: dict[str, Any]
    ) -> None:
        AggregateLifelineRunner._validate_resume_config(
            existing=existing,
            current=current,
        )
        fields = (
            "setting",
            "memory_system",
            "native_protocol",
            "simulator_continuity_protocol_id",
            "simulator_recent_memory_token_budget",
            "simulator_older_memory_token_budget",
            "simulator_memory_token_budget",
            "simulator_memory_budget_scope",
            "recent_memory_token_budget",
            "older_memory_token_budget",
            "memory_token_budget",
            "memory_budget_scope",
            "condition_id",
            "candidate_user_ids",
            "peer_k",
            "scaling_preflight_schema_version",
            "scaling_preflight_sha256",
            "evaluation_policy",
            "evaluator_route_fingerprints",
            "route_fingerprints",
            "models",
            "embedding_model",
            "evaluator_secondary_model",
            "peer_memory_policy_id",
            "peer_memory_prompt_sha256",
            "peer_retrieval_scope",
            "peer_retrieval_schedule_id",
            "peer_retrieval_query_builder_id",
            "peer_retrieval_query_builder_sha256",
            "peer_memory_packing_strategy",
            "peer_memory_token_budget_per_selected_source_user",
            "peer_memory_total_token_budget",
            "peer_same_task_id_excluded",
            "native_scaling_prompt_representation_id",
            "peer_target_task_index_future_filter",
            "tested_agent_prompt_sha256",
            "retrieval_query_builder_id",
            "retrieval_query_builder_sha256",
        )
        mismatches = [
            field
            for field in fields
            if field in current and existing.get(field) != current.get(field)
        ]
        if mismatches:
            raise ValueError(
                "native memory resume configuration mismatch: "
                + ", ".join(mismatches)
            )


@dataclass(frozen=True)
class NativeScalingRunConfig(AggregateRunConfig):
    setting: str = "scaling"
    condition_id: str = ""
    candidate_user_ids: tuple[str, ...] = ()
    peer_k: int = 1
    scaling_preflight_schema_version: str | None = None
    scaling_preflight_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.setting != "scaling":
            raise ValueError("NativeScalingRunConfig setting must be scaling")
        if not self.condition_id.strip():
            raise ValueError("Scaling condition_id is required")
        if (self.scaling_preflight_schema_version is None) != (
            self.scaling_preflight_sha256 is None
        ):
            raise ValueError("Scaling preflight schema and SHA256 must be recorded together")
        if self.peer_k == 2 and (
            self.scaling_preflight_schema_version != "personsim_native_scaling_preflight_v3"
            or not self.scaling_preflight_sha256
        ):
            raise ValueError("native Scaling K=2 requires a validated preflight identity")
        if self.peer_k != 2 and self.scaling_preflight_sha256 is not None:
            raise ValueError("a native Scaling K=2 preflight cannot be used with another K")
        if self.persona_id in self.candidate_user_ids:
            raise ValueError("Scaling target cannot enter candidate_user_ids")
        if self.peer_k < 0 or self.peer_k > len(self.candidate_user_ids):
            raise ValueError("Scaling peer_k must be nonnegative and within the candidate inventory")


class NativeScalingRunner(NativeLifelineRunner):
    config: NativeScalingRunConfig

    def __init__(
        self,
        config: NativeScalingRunConfig,
        *,
        peer_pool: PopulationPoolManager,
        validated_scaling_preflight: Any | None = None,
        **kwargs: Any,
    ) -> None:
        self.peer_pool = peer_pool
        super().__init__(config, **kwargs)
        self.validated_scaling_preflight = None
        try:
            if peer_pool.memory_system != self.native_adapter.memory_system:
                raise ValueError("Scaling peer pool belongs to another memory system")
            if config.peer_k == 2:
                if config.recent_token_budget != NATIVE_RECENT_MEMORY_TOKEN_BUDGET:
                    raise ValueError("native Scaling K=2 requires the new simulator continuity protocol")
                # Local import avoids the preflight/native-runner constants cycle.
                from .scaling_preflight import revalidate_scaling_preflight

                self.validated_scaling_preflight = revalidate_scaling_preflight(
                    validated_preflight=validated_scaling_preflight,
                    memory_system=self.native_adapter.memory_system,
                    target_user_id=config.persona_id,
                    peer_k=config.peer_k,
                    candidate_user_ids=tuple(config.candidate_user_ids),
                    peer_pool=peer_pool,
                    role_settings=self.role_settings,
                    embedding_settings=self.embedding_settings,
                    secondary_evaluator_settings=self.secondary_evaluator_settings,
                    memory_base_url=getattr(self.native_adapter, "base_url", None),
                    evaluation_strategy=config.evaluation_strategy,
                    secondary_evaluator_model=config.evaluator_secondary_model,
                    schema_version=config.scaling_preflight_schema_version,
                    sha256=config.scaling_preflight_sha256,
                )
            elif validated_scaling_preflight is not None:
                raise ValueError("a validated K=2 preflight cannot be used with another K")
        except BaseException:
            # A direct caller can construct an adapter before validation fails.
            # Close both owned resources without masking the original error.
            for resource in (self.native_adapter, peer_pool):
                close = getattr(resource, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            raise
        self._fixed_peer_candidates: list[MemoryCandidate] | None = None
        self._fixed_peer_audit: dict[str, Any] | None = None
        self._current_peer_schedule: dict[str, Any] | None = None

    def _peer_candidates(
        self,
        *,
        query: str,
        key: tuple[str, str],
        turn_index: int,
        task: dict[str, Any] | None = None,
        transcript: list[dict[str, Any]] | None = None,
    ) -> list[MemoryCandidate]:
        if self.config.peer_k == 0:
            # Same Scaling prompt and self-memory protocol, but do not query the
            # population pool.  This is the no-peer causal control for K=2.
            if turn_index in {2, 4}:
                if task is None or transcript is None:
                    raise ValueError("K=0 control requires task and transcript context")
                stage = "opening" if turn_index == 2 else "clarification"
                peer_query = self._build_scaling_peer_query(
                    task=task, transcript=transcript
                )
                audit = {
                    "turn_index": turn_index,
                    "retrieval_stage": stage,
                    "retrieval_executed": False,
                    "requested_peer_k": 0,
                    "query": peer_query,
                    "selected_peer_count": 0,
                    "selected_memory_ids": [],
                    "selected_source_users": [],
                }
                if turn_index == 4:
                    self._fixed_peer_candidates = []
                    self._fixed_peer_audit = copy.deepcopy(audit)
                self._current_peer_schedule = audit
                return []
            if turn_index == 6:
                if self._fixed_peer_candidates is None or self._fixed_peer_audit is None:
                    raise RuntimeError("K=0 peer control was not frozen after clarification")
                self._current_peer_schedule = {
                    "turn_index": turn_index,
                    "retrieval_stage": "frozen_reuse",
                    "retrieval_executed": False,
                    "reused_from_stage": "clarification",
                    "reused_from_turn_index": 4,
                    "requested_peer_k": 0,
                    "selected_peer_count": 0,
                    "selected_memory_ids": [],
                    "selected_source_users": [],
                }
                return []
            raise ValueError(f"unsupported Scaling tested-agent turn: {turn_index}")
        if turn_index in {2, 4}:
            if task is None or transcript is None:
                raise ValueError("Scaling peer retrieval requires task and transcript context")
            stage = "opening" if turn_index == 2 else "clarification"
            peer_query = self._build_scaling_peer_query(task=task, transcript=transcript)
            candidates = self.peer_pool.retrieve_peers(
                query=peer_query,
                target_user_id=key[0],
                candidate_user_ids=self.config.candidate_user_ids,
                k=self.config.peer_k,
                # Exclude any peer candidate whose provenance contains the
                # current task ID, including a summary backed by several tasks.
                # Filtering must happen before distinct-user Top-K selection.
                excluded_task_id=key[1],
            )
            audit = {
                "turn_index": turn_index,
                "retrieval_stage": stage,
                "retrieval_executed": True,
                "requested_peer_k": self.config.peer_k,
                "query": peer_query,
                "selected_peer_count": len(candidates),
                "selected_memory_ids": [row.memory_id for row in candidates],
                "selected_source_users": [row.source_user_id for row in candidates],
            }
            if turn_index == 4:
                self._fixed_peer_candidates = copy.deepcopy(candidates)
                self._fixed_peer_audit = copy.deepcopy(audit)
            self._current_peer_schedule = audit
            return candidates
        if turn_index == 6:
            if self._fixed_peer_candidates is None or self._fixed_peer_audit is None:
                raise RuntimeError("peer memory was not frozen after clarification retrieval")
            self._current_peer_schedule = {
                "turn_index": turn_index,
                "retrieval_stage": "frozen_reuse",
                "retrieval_executed": False,
                "reused_from_stage": "clarification",
                "reused_from_turn_index": 4,
                "requested_peer_k": self.config.peer_k,
                "selected_peer_count": len(self._fixed_peer_candidates),
                "selected_memory_ids": [
                    row.memory_id for row in self._fixed_peer_candidates
                ],
                "selected_source_users": [
                    row.source_user_id for row in self._fixed_peer_candidates
                ],
            }
            return copy.deepcopy(self._fixed_peer_candidates)
        raise ValueError(f"unsupported Scaling tested-agent turn: {turn_index}")

    @staticmethod
    def _build_scaling_peer_query(
        *, task: dict[str, Any], transcript: list[dict[str, Any]]
    ) -> str:
        request = str((task.get("request") or {}).get("text") or "").strip()
        target_user_turns = [
            str(turn.get("content") or "").strip()
            for turn in transcript
            if turn.get("role") == "user" and str(turn.get("content") or "").strip()
        ]
        if not request or not target_user_turns:
            raise ValueError("Scaling peer query requires request and target-user turns")
        return json.dumps(
            {
                "canonical_request": request,
                "visible_attachment": copy.deepcopy(task.get("attachment") or {}),
                "target_user_turns": target_user_turns,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def _run_task_interaction(self, **kwargs: Any):
        self._fixed_peer_candidates = None
        self._fixed_peer_audit = None
        self._current_peer_schedule = None
        result, memory_record, evaluator_input = super()._run_task_interaction(**kwargs)
        result["peer_memory_policy_id"] = SCALING_PEER_MEMORY_POLICY_ID
        result["peer_memory_prompt_sha256"] = SCALING_PEER_MEMORY_PROMPT_SHA256
        result["peer_retrieval_scope"] = SCALING_PEER_RETRIEVAL_SCOPE
        result["peer_retrieval_schedule_id"] = SCALING_PEER_RETRIEVAL_SCHEDULE_ID
        result["peer_retrieval_query_builder_id"] = SCALING_PEER_QUERY_BUILDER_ID
        result["peer_retrieval_query_builder_sha256"] = SCALING_PEER_QUERY_BUILDER_SHA256
        result["peer_memory_packing_strategy"] = PEER_MEMORY_PACKING_STRATEGY
        result["peer_memory_token_budget_per_selected_source_user"] = (
            PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER
        )
        result["peer_memory_total_token_budget"] = (
            PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER * self.config.peer_k
        )
        result["peer_same_task_id_excluded"] = SCALING_PEER_SAME_TASK_ID_EXCLUDED
        return result, memory_record, evaluator_input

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
            "peer_k": self.config.peer_k,
            "peer_memory_policy_id": SCALING_PEER_MEMORY_POLICY_ID,
            "peer_memory_prompt_sha256": SCALING_PEER_MEMORY_PROMPT_SHA256,
            "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
            "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
            "peer_retrieval_query_builder_id": SCALING_PEER_QUERY_BUILDER_ID,
            "peer_retrieval_query_builder_sha256": SCALING_PEER_QUERY_BUILDER_SHA256,
            "peer_memory_packing_strategy": PEER_MEMORY_PACKING_STRATEGY,
            "peer_memory_token_budget_per_selected_source_user": (
                PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER
            ),
            "peer_memory_total_token_budget": (
                PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER * self.config.peer_k
            ),
            "peer_same_task_id_excluded": SCALING_PEER_SAME_TASK_ID_EXCLUDED,
        }
        return evaluator_input

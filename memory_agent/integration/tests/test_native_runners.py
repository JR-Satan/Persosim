from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from integration.contracts import MemoryCandidate
from integration.adapters.a_mem_adapter import AMemAdapter
from integration.native_runner import (
    NativeLifelineRunner,
    NativeScalingRunConfig,
    NativeScalingRunner,
)
from integration.pool_manager import PopulationPoolManager
from personsim_eval.aggregate_runner import AggregateRunConfig
from personsim_eval.aggregate_runtime import load_aggregate_runtime
from personsim_eval.models import EmbeddingSettings, LLMResponse, RoleSettings
import pytest


from personsim_eval.paths import DATA_DIR


class CaptureClient:
    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def complete(self, role, messages, settings, metadata=None):
        assert role == "tested_agent"
        self.payloads.append(json.loads(messages[-1]["content"]))
        return LLMResponse(content="native-memory answer", token_usage={})


class FixtureNativeAdapter:
    memory_system = "fixture"
    persona_id = "cap_002"

    def __init__(self, candidates: list[MemoryCandidate]) -> None:
        self.candidates = candidates

    def retrieve_self(self, query: str, limit: int) -> list[MemoryCandidate]:
        return self.candidates[:limit]


class FixtureBridge:
    def __init__(self, native_adapter: FixtureNativeAdapter) -> None:
        self.native_adapter = native_adapter

    def retrieve(self, query: str, memory_count_limit: int):
        return [
            {
                "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
                "task_id": "task_001",
                "task_index": 1,
                "source_turns": [{"role": "user", "content": "raw recent transcript"}],
                "interaction_success": True,
                "retrieval_kind": "recent",
                "retrieval_score": None,
                "rank": 1,
            }
        ]


class FixtureShard:
    memory_system = "fixture"
    persona_id = "cap_001"

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        return [
            MemoryCandidate(
                memory_system="fixture",
                memory_id="peer-memory",
                text="peer native memory text",
                source_user_id="cap_001",
                source_task_ids=("task_010",),
                representation_type="fact",
                raw_score=0.8,
                score_kind="similarity",
                ranking_score=0.8,
                metadata={},
            )
        ][:limit]

    def close(self) -> None:
        return None


def _settings() -> dict[str, RoleSettings]:
    return {
        role: RoleSettings(role=role, model=f"fixture-{role}")
        for role in ("user_simulator", "tested_agent", "evaluator")
    }


def _self_candidate() -> MemoryCandidate:
    return MemoryCandidate(
        memory_system="fixture",
        memory_id="self-memory",
        text="self native memory text",
        source_user_id="cap_002",
        source_task_ids=("task_001",),
        representation_type="fact",
        raw_score=0.9,
        score_kind="similarity",
        ranking_score=0.9,
        metadata={},
    )


def test_lifelong_runner_injects_native_text_and_keeps_recent_transcript(tmp_path: Path) -> None:
    client = CaptureClient()
    bridge = FixtureBridge(FixtureNativeAdapter([_self_candidate()]))
    runner = NativeLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="fixture_lifelong",
            persona_id="cap_002",
            task_ids=("task_001", "task_002"),
        ),
        client=client,
        role_settings=_settings(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
        memory_store=bridge,
    )
    runner._bundle = load_aggregate_runtime(DATA_DIR)
    runner._completed_memory_task_ids = ["task_001"]
    task = runner._bundle._runtime_tasks[("cap_002", "task_001")]

    answer, audit_records, _ = runner._agent_turn(
        key=("cap_002", "task_001"),
        task=task,
        transcript=[{"role": "user", "content": "current turn"}],
        turn_index=2,
    )

    assert answer == "native-memory answer"
    assert client.payloads[-1]["target_user_memory"] == [
        {"representation_type": "transcript", "text": "User: raw recent transcript"}
    ]
    assert set(client.payloads[-1]) == {
        "current_task_transcript",
        "attachment",
        "target_user_memory",
    }
    assert runner._active_native_retrievals[-1]["self_packing"]["decisions"][0][
        "selection"
    ] == "excluded_common_recent_task"
    assert {row["retrieval_kind"] for row in audit_records} == {"recent"}


def test_native_evaluator_projection_keeps_only_target_transcript_records() -> None:
    records = [
        {
            "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
            "task_id": "task_001",
            "task_index": 1,
            "source_turns": [{"role": "user", "content": "target memory"}],
            "interaction_success": True,
            "retrieval_kind": "rag",
            "retrieval_score": 0.8,
            "rank": 2,
            "representation_type": "fact",
        },
        {
            "task_key": {"persona_id": "cap_001", "task_id": "task_001"},
            "task_id": "task_001",
            "task_index": 1,
            "source_turns": [{"role": "user", "content": "peer example"}],
            "interaction_success": True,
            "retrieval_kind": "peer",
            "retrieval_score": 0.7,
            "rank": 1,
            "representation_type": "fact",
            "memory_authority": "non_authoritative_peer_example",
        },
    ]

    projected = NativeLifelineRunner._evaluator_retrieval_records(
        records, target_persona_id="cap_002"
    )

    assert projected == [
        {
            "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
            "task_id": "task_001",
            "task_index": 1,
            "source_turns": [{"role": "user", "content": "target memory"}],
            "interaction_success": True,
            "retrieval_kind": "rag",
            "retrieval_score": 0.8,
            "rank": 2,
        }
    ]


def test_a_mem_visible_note_excludes_prior_assistant_prose() -> None:
    visible = AMemAdapter._visible_text(
        "[persona_id=cap_002][task_id=task_001]\n"
        "user: Preserve the $72 budget and privacy boundary.\n"
        "assistant: Here is a long old answer that must not be copied.\n"
        "user: Keep the same review date."
    )

    assert visible == (
        "User: Preserve the $72 budget and privacy boundary.\n"
        "User: Keep the same review date."
    )


def test_scaling_runner_adds_same_system_peer_memory_and_excludes_target_user(tmp_path: Path) -> None:
    client = CaptureClient()
    bridge = FixtureBridge(FixtureNativeAdapter([_self_candidate()]))
    pool = PopulationPoolManager(
        memory_system="fixture",
        shards={"cap_001": FixtureShard()},
        eligible_task_ids_by_user={"cap_001": frozenset({"task_010"})},
        eligibility_filter_id="evaluator_pass_true_only_v1",
    )
    runner = NativeScalingRunner(
        NativeScalingRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="fixture_scaling",
            persona_id="cap_002",
            task_ids=("task_001", "task_002"),
            condition_id="fixture_all_user_k1",
            candidate_user_ids=("cap_001",),
            peer_k=1,
        ),
        peer_pool=pool,
        client=client,
        role_settings=_settings(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
        memory_store=bridge,
    )
    runner._bundle = load_aggregate_runtime(DATA_DIR)
    runner._completed_memory_task_ids = ["task_001"]
    task = runner._bundle._runtime_tasks[("cap_002", "task_002")]

    _, audit_records, _ = runner._agent_turn(
        key=("cap_002", "task_002"),
        task=task,
        transcript=[{"role": "user", "content": "current turn"}],
        turn_index=2,
    )

    payload = client.payloads[-1]
    assert payload["target_user_memory"] == [
        {"representation_type": "transcript", "text": "User: raw recent transcript"}
    ]
    assert payload["peer_work_examples"] == [
        {"representation_type": "fact", "text": "peer native memory text"}
    ]
    assert "peer_memory_policy" not in payload
    assert any(row["retrieval_kind"] == "peer" for row in audit_records)
    assert pool.audit[-1]["target_user_id"] == "cap_002"
    assert pool.audit[-1]["excluded_task_id"] == "task_002"
    assert runner._active_native_retrievals[-1]["peer_schedule"]["retrieval_stage"] == "opening"
    opening_query = json.loads(runner._active_native_retrievals[-1]["peer_schedule"]["query"])
    assert opening_query["target_user_turns"] == ["current turn"]
    assert opening_query["visible_attachment"] == task["attachment"]

    runner._agent_turn(
        key=("cap_002", "task_001"),
        task=task,
        transcript=[
            {"role": "user", "content": "current turn"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "clarification"},
        ],
        turn_index=4,
    )
    clarification_query = json.loads(runner._active_native_retrievals[-1]["peer_schedule"]["query"])
    assert clarification_query["target_user_turns"] == ["current turn", "clarification"]
    runner._agent_turn(
        key=("cap_002", "task_001"),
        task=task,
        transcript=[
            {"role": "user", "content": "current turn"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "clarification"},
            {"role": "assistant", "content": "second answer"},
            {"role": "user", "content": "final request"},
        ],
        turn_index=6,
    )

    assert len(pool.audit) == 2
    assert runner._active_native_retrievals[-1]["peer_schedule"] == {
        "turn_index": 6,
        "retrieval_stage": "frozen_reuse",
        "retrieval_executed": False,
        "reused_from_stage": "clarification",
        "reused_from_turn_index": 4,
        "requested_peer_k": 1,
        "selected_peer_count": 1,
        "selected_memory_ids": ["peer-memory"],
        "selected_source_users": ["cap_001"],
    }


def test_native_resume_rejects_memory_system_or_peer_policy_change() -> None:
    base = {
        "run_id": "run_001",
        "setting": "scaling",
        "data_dir": "data",
        "runtime_lifeline_sha256": "sha256:a",
        "eval_aggregate_sha256": "sha256:b",
        "persona_id": "cap_002",
        "task_ids": ["task_001"],
        "max_turns": 7,
        "memory_count_limit": 2,
        "models": {},
        "embedding_model": "embedding",
        "embedding_dimensions": 8,
        "memory_system": "mem0",
        "native_protocol": "independent_on_policy_native_memory_v1",
        "peer_memory_policy_id": "policy-a",
    }
    changed = {**base, "memory_system": "a_mem", "peer_memory_policy_id": "policy-b"}

    with pytest.raises(ValueError, match="native memory resume"):
        NativeLifelineRunner._validate_resume_config(existing=base, current=changed)


def test_native_resume_allows_only_a_task_prefix_extension() -> None:
    existing = {
        "run_id": "run_001",
        "setting": "lifelong",
        "data_dir": "data",
        "runtime_lifeline_sha256": "sha256:a",
        "eval_aggregate_sha256": "sha256:b",
        "persona_id": "cap_002",
        "task_ids": ["task_001", "task_002"],
        "max_turns": 7,
        "memory_count_limit": 2,
        "models": {},
        "embedding_model": "embedding",
        "embedding_dimensions": 8,
        "memory_system": "a_mem",
        "native_protocol": "memory_vs_naiverag_fair_v2",
    }
    extended = {**existing, "task_ids": ["task_001", "task_002", "task_003"]}
    NativeLifelineRunner._validate_resume_config(existing=existing, current=extended)

    reordered = {**existing, "task_ids": ["task_002", "task_001", "task_003"]}
    with pytest.raises(ValueError, match="task_ids"):
        NativeLifelineRunner._validate_resume_config(existing=existing, current=reordered)

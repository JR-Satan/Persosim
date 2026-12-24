from __future__ import annotations

import pytest

from integration.contracts import MemoryCandidate, TaskMemoryRecord
from integration.population import select_distinct_user_top_k


def _candidate(
    *,
    user: str,
    task: str,
    memory_id: str,
    score: float,
) -> MemoryCandidate:
    return MemoryCandidate(
        memory_system="fixture",
        memory_id=memory_id,
        text=f"memory from {user}/{task}",
        source_user_id=user,
        source_task_ids=(task,),
        representation_type="fact",
        raw_score=score,
        score_kind="similarity",
        ranking_score=score,
        metadata={},
    )


def test_task_record_accepts_only_assistant_visible_turns() -> None:
    record = TaskMemoryRecord(
        run_id="run_001",
        setting="lifelong",
        memory_system="mem0",
        persona_id="apu_001",
        task_id="task_001",
        task_index=1,
        period_id="period_01",
        source_turns=(
            {"role": "user", "content": "Help me plan."},
            {"role": "assistant", "content": "Here is a plan."},
        ),
        interaction_success=True,
    )

    assert record.task_key == {"persona_id": "apu_001", "task_id": "task_001"}

    with pytest.raises(ValueError, match="assistant-visible"):
        TaskMemoryRecord(
            run_id="run_001",
            setting="lifelong",
            memory_system="mem0",
            persona_id="apu_001",
            task_id="task_002",
            task_index=2,
            period_id="period_01",
            source_turns=({"role": "evaluator", "content": "hidden"},),
            interaction_success=False,
        )


def test_memory_candidate_requires_provenance_and_normalized_ranking_score() -> None:
    with pytest.raises(ValueError, match="source_task_ids"):
        MemoryCandidate(
            memory_system="mem0",
            memory_id="m1",
            text="fact",
            source_user_id="apu_001",
            source_task_ids=(),
            representation_type="fact",
            raw_score=0.5,
            score_kind="similarity",
            ranking_score=0.5,
            metadata={},
        )

    with pytest.raises(ValueError, match="finite"):
        _candidate(
            user="apu_001",
            task="task_001",
            memory_id="m1",
            score=float("nan"),
        )


def test_peer_selection_excludes_target_and_keeps_one_candidate_per_user() -> None:
    selected = select_distinct_user_top_k(
        [
            _candidate(user="apu_001", task="task_001", memory_id="target", score=0.99),
            _candidate(user="apu_002", task="task_002", memory_id="u2-best", score=0.90),
            _candidate(user="apu_002", task="task_003", memory_id="u2-second", score=0.85),
            _candidate(user="apu_003", task="task_004", memory_id="u3", score=0.80),
        ],
        target_user_id="apu_001",
        candidate_user_ids=("apu_002", "apu_003"),
        k=2,
    )

    assert [item.memory_id for item in selected] == ["u2-best", "u3"]
    assert len({item.source_user_id for item in selected}) == 2


def test_peer_selection_has_deterministic_persona_order_tie_breaking() -> None:
    selected = select_distinct_user_top_k(
        [
            _candidate(user="apu_003", task="task_001", memory_id="u3", score=0.8),
            _candidate(user="apu_002", task="task_050", memory_id="u2", score=0.8),
        ],
        target_user_id="apu_001",
        candidate_user_ids=("apu_002", "apu_003"),
        k=2,
    )

    assert [item.source_user_id for item in selected] == ["apu_002", "apu_003"]


def test_peer_selection_rejects_invalid_k_and_candidate_inventory() -> None:
    candidates = [_candidate(user="apu_002", task="task_001", memory_id="m", score=0.7)]

    with pytest.raises(ValueError, match="positive"):
        select_distinct_user_top_k(
            candidates,
            target_user_id="apu_001",
            candidate_user_ids=("apu_002",),
            k=0,
        )

    with pytest.raises(ValueError, match="target"):
        select_distinct_user_top_k(
            candidates,
            target_user_id="apu_001",
            candidate_user_ids=("apu_001", "apu_002"),
            k=1,
        )

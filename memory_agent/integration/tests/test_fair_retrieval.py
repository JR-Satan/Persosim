from __future__ import annotations

from integration.contracts import MemoryCandidate
from integration.fair_retrieval import (
    pack_long_term_candidates,
    pack_peer_candidates_per_source_user,
)
from personsim_eval.fair_memory_protocol import build_short_retrieval_query


def _candidate(memory_id: str, text: str, task_id: str) -> MemoryCandidate:
    return MemoryCandidate(
        memory_system="fixture",
        memory_id=memory_id,
        text=text,
        source_user_id="cap_002",
        source_task_ids=(task_id,),
        representation_type="fact",
        raw_score=1.0,
        score_kind="similarity",
        ranking_score=1.0,
    )


def test_q_short_uses_request_and_latest_user_turn_only() -> None:
    query = build_short_retrieval_query(
        task={
            "request": {"text": "original request"},
            "attachment": {"content": "must not enter query"},
        },
        transcript=[
            {"role": "user", "content": "opening"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "latest clarification"},
        ],
    )
    assert query == "original request\nlatest clarification"


def test_packer_excludes_recent_current_future_and_duplicate_candidates() -> None:
    packed = pack_long_term_candidates(
        [
            _candidate("recent", "recent", "task_004"),
            _candidate("current", "current", "task_005"),
            _candidate("future", "future", "task_006"),
            _candidate("selected", "keep this value", "task_003"),
            _candidate("duplicate", "keep this value", "task_002"),
        ],
        recent_task_id="task_004",
        current_task_index=5,
        token_budget=100,
    )
    assert [row.memory_id for row in packed.selected] == ["selected"]
    assert [row["selection"] for row in packed.audit["decisions"]] == [
        "excluded_common_recent_task",
        "excluded_current_or_future_task",
        "excluded_current_or_future_task",
        "selected",
        "excluded_duplicate_text",
    ]


def test_packer_truncates_deterministically_at_the_token_budget() -> None:
    packed = pack_long_term_candidates(
        [_candidate("long", "one two three four five six", "task_001")],
        recent_task_id=None,
        current_task_index=2,
        token_budget=3,
    )
    assert packed.audit["selected_token_count"] == 3
    assert packed.audit["decisions"][0]["selection"] == "selected_truncated"
    assert packed.selected[0].metadata["fair_protocol_truncated"] is True


def test_peer_k2_gives_each_distinct_source_its_own_token_budget() -> None:
    first = MemoryCandidate(
        memory_system="fixture",
        memory_id="peer-one",
        text="one two three four five six",
        source_user_id="cap_001",
        source_task_ids=("task_050",),
        representation_type="fact",
        raw_score=1.0,
        score_kind="similarity",
        ranking_score=1.0,
    )
    second = MemoryCandidate(
        memory_system="fixture",
        memory_id="peer-two",
        text="alpha beta gamma delta epsilon zeta",
        source_user_id="cap_003",
        source_task_ids=("task_049",),
        representation_type="fact",
        raw_score=0.9,
        score_kind="similarity",
        ranking_score=0.9,
    )

    packed = pack_peer_candidates_per_source_user(
        [first, second], token_budget_per_source_user=3
    )

    assert [row.memory_id for row in packed.selected] == ["peer-one", "peer-two"]
    assert all(row.metadata["fair_protocol_visible_token_count"] == 3 for row in packed.selected)
    assert packed.audit["token_budget_per_source_user"] == 3
    assert packed.audit["total_token_budget"] == 6
    assert packed.audit["total_visible_token_count"] == 6

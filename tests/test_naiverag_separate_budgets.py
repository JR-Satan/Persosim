from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from personsim_eval.models import EmbeddingResponse, EmbeddingSettings
from personsim_eval.runtime_memory import (
    EmbeddingTranscriptMemoryStore,
    count_agent_tokens,
)


class QueryEmbeddingClient:
    """Local query-only fixture; writes must reuse the supplied vectors."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str], settings: EmbeddingSettings) -> EmbeddingResponse:
        assert texts == ["visible query"]
        self.calls.append(list(texts))
        return EmbeddingResponse(vectors=[[1.0, 0.0]])


def _record(task_id: str, content: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "source_turns": [{"role": "user", "content": content}],
        "private_goal": "hidden goal must not be projected or embedded",
        "need_exact": ["hidden gold"],
    }


def _store(**budgets: Any) -> EmbeddingTranscriptMemoryStore:
    return EmbeddingTranscriptMemoryStore(
        client=QueryEmbeddingClient(),
        settings=EmbeddingSettings(model="fixture-embedding"),
        **budgets,
    )


def _turn_tokens(turns: list[dict[str, str]]) -> int:
    # Match the existing whole-turn accounting, including its separator reserve.
    return sum(
        count_agent_tokens(f"{turn['role']}: {turn['content'].strip()}") + 1
        for turn in turns
    )


def _assert_audit(store: EmbeddingTranscriptMemoryStore, rows: list[dict[str, Any]]) -> None:
    audit = store.last_retrieval_audit
    recent_used = sum(_turn_tokens(row["source_turns"]) for row in rows if row["retrieval_kind"] == "recent")
    older_used = sum(_turn_tokens(row["source_turns"]) for row in rows if row["retrieval_kind"] == "rag")
    assert audit["recent_used_tokens"] == recent_used
    assert audit["older_used_tokens"] == older_used
    assert recent_used <= audit["recent_token_budget"]
    assert older_used <= audit["older_token_budget"]
    assert audit["used_tokens"] == recent_used + older_used
    assert audit["used_tokens"] <= audit["total_token_budget"] == audit["budget"]
    if audit["budget_mode"] == "separate":
        assert audit["older_token_budget"] == store.token_budget
        assert audit["recent_token_budget"] == store.recent_token_budget
        assert audit["total_token_budget"] == store.token_budget + store.recent_token_budget
    else:
        assert audit["budget_mode"] == "shared"
        assert audit["total_token_budget"] == store.token_budget
        assert audit["older_token_budget"] == store.token_budget - recent_used


@pytest.mark.parametrize("recent_budget", [0, -1])
def test_recent_budget_must_be_positive(recent_budget: int) -> None:
    with pytest.raises(ValueError, match="recent token budget must be positive"):
        _store(recent_token_budget=recent_budget)


@pytest.mark.parametrize("older_budget", [0, -1])
def test_separate_mode_preserves_positive_older_budget_validation(older_budget: int) -> None:
    with pytest.raises(ValueError, match="NaiveRAG token budget must be positive"):
        _store(token_budget=older_budget, recent_token_budget=120)


@pytest.mark.parametrize("explicit_none", [False, True])
def test_default_and_explicit_none_keep_shared_packing(explicit_none: bool) -> None:
    store = _store(token_budget=120, **({"recent_token_budget": None} if explicit_none else {}))
    older = _record("older", "older context " + "detail " * 400)
    recent = _record("recent", "recent short note")
    store.write([older, recent], vectors=[[1.0, 0.0], [0.0, 1.0]])

    rows = store.retrieve("visible query", 2)

    assert [row["task_id"] for row in rows] == ["recent", "older"]
    assert rows[0]["source_turns"] == recent["source_turns"]
    expected_older, expected_tokens = store._budget_turns(
        older["source_turns"], 120 - _turn_tokens(recent["source_turns"])
    )
    assert rows[1]["source_turns"] == expected_older
    assert store.last_retrieval_audit["older_used_tokens"] == expected_tokens
    assert store.last_retrieval_audit["budget_mode"] == "shared"
    assert store.last_retrieval_audit["retrieval_failed"] is False
    _assert_audit(store, rows)

    store.write([_record("recent_overflow", "recent overflow " + "filler " * 400)], vectors=[[0.0, 1.0]])
    rows = store.retrieve("visible query", 2)
    assert [row["task_id"] for row in rows] == ["recent_overflow"]
    assert store.last_retrieval_audit["retrieval_failed"] is True
    assert store.last_retrieval_audit["retrieval_failure_reason"] == "recent_exhausted_budget"
    _assert_audit(store, rows)


def test_independent_2048_token_older_pool_is_unchanged_by_recent_usage() -> None:
    older = _record("older", "older context " + "detail " * 4000)
    outputs = []
    recent_usages = []
    for recent_content in ("recent short note", "recent overflow " + "filler " * 1000):
        store = _store(token_budget=2048, recent_token_budget=120)
        store.write([older, _record("recent", recent_content)], vectors=[[1.0, 0.0], [0.0, 1.0]])
        rows = store.retrieve("visible query", 2)
        assert [row["task_id"] for row in rows] == ["recent", "older"]
        assert store.last_retrieval_audit["retrieval_failed"] is False
        assert store.last_retrieval_audit["retrieval_failure_reason"] is None
        assert store.last_retrieval_audit["total_token_budget"] == 2168
        _assert_audit(store, rows)
        outputs.append(rows[1])
        recent_usages.append(store.last_retrieval_audit["recent_used_tokens"])
    expected_turns, expected_tokens = store._budget_turns(older["source_turns"], 2048)
    assert outputs[0] == outputs[1]
    assert outputs[0]["source_turns"] == expected_turns
    assert _turn_tokens(outputs[0]["source_turns"]) == expected_tokens
    assert expected_tokens > 2000
    assert recent_usages[0] < recent_usages[1]


def test_independent_pools_do_not_borrow_unused_capacity() -> None:
    older = _record("older", "older context " + "detail " * 400)
    recent = _record("recent", "recent overflow " + "filler " * 400)
    for records in ([older, _record("recent", "short")], [_record("older", "short"), recent]):
        store = _store(token_budget=120, recent_token_budget=80)
        store.write(records, vectors=[[1.0, 0.0], [0.0, 1.0]])
        rows = store.retrieve("visible query", 2)
        for row, original, budget in zip(rows, reversed(records), (80, 120)):
            expected, _ = store._budget_turns(original["source_turns"], budget)
            assert row["source_turns"] == expected
        _assert_audit(store, rows)


def test_separate_mode_preserves_similarity_ties_ranks_and_visible_projection() -> None:
    store = _store(token_budget=2048, recent_token_budget=80)
    records = [_record(task_id, f"note from {task_id}") for task_id in ("tie_first", "best", "tie_later", "worst", "recent")]
    before = deepcopy(records)
    vectors = [[0.8, 0.6], [1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [-1.0, 0.0]]
    assert store.write(records, vectors=vectors) == vectors

    rows = store.retrieve("visible query", 2)

    assert [row["task_id"] for row in rows] == ["recent", "best", "tie_later", "tie_first", "worst"]
    assert [row["rank"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["retrieval_kind"] for row in rows] == ["recent", "rag", "rag", "rag", "rag"]
    assert [row["retrieval_score"] for row in rows] == [None, 1.0, 0.8, 0.8, 0.0]
    assert store.last_retrieval_audit["selected_older_task_count"] == 4
    assert store.last_retrieval_audit["candidate_count"] == 4
    assert [row["task_id"] for row in store.last_retrieval_audit["selected"]] == [row["task_id"] for row in rows]
    assert store.client.calls == [["visible query"]]
    assert all("private_goal" not in row and "need_exact" not in row for row in rows)
    assert records == before
    _assert_audit(store, rows)


def test_both_parts_keep_whole_turns_and_truncate_only_the_overflow_turn() -> None:
    store = _store(token_budget=120, recent_token_budget=80)
    records = []
    for task_id in ("older", "recent"):
        record = _record(task_id, f"first whole turn from {task_id}")
        record["source_turns"].extend([
            {"role": "assistant", "content": "overflow " + "detail " * 400},
            {"role": "user", "content": "must not appear after overflow"},
        ])
        records.append(record)
    before = deepcopy(records)
    store.write(records, vectors=[[1.0, 0.0], [0.0, 1.0]])

    rows = store.retrieve("visible query", 2)

    for row, original, budget in zip(rows, reversed(records), (80, 120)):
        turns = row["source_turns"]
        assert len(turns) == 2
        assert turns[0] == original["source_turns"][0]
        assert turns[1]["role"] == "assistant"
        assert turns[1]["content"].startswith("overflow ")
        assert original["source_turns"][1]["content"].startswith(turns[1]["content"])
        assert len(turns[1]["content"]) < len(original["source_turns"][1]["content"])
        assert turns == store._budget_turns(original["source_turns"], budget)[0]
    assert all(row["truncated"] for row in store.last_retrieval_audit["selected"])
    assert store.last_retrieval_audit["decisions"][0]["selection"] == "selected_truncated"
    assert records == before
    assert [item.record for item in store._records] == before
    _assert_audit(store, rows)


@pytest.mark.parametrize("case", ["empty", "disabled", "one_record", "recent_only"])
@pytest.mark.parametrize("recent_budget", [None, 80])
def test_all_early_returns_audit_the_budget_mode_and_usage(case: str, recent_budget: int | None) -> None:
    store = _store(token_budget=120, recent_token_budget=recent_budget)
    if case != "empty":
        records = [_record("recent", "recent short note")]
        if case in {"disabled", "recent_only"}:
            records.insert(0, _record("older", "older short note"))
        store.write(records, vectors=[[1.0, 0.0] for _ in records])
    limit = 0 if case == "disabled" else (1 if case == "recent_only" else 2)

    rows = store.retrieve("visible query", limit)

    assert [row["task_id"] for row in rows] == ([] if case in {"empty", "disabled"} else ["recent"])
    assert store.client.calls == []
    _assert_audit(store, rows)


def test_separate_mode_failure_does_not_blame_recent_usage() -> None:
    store = _store(token_budget=1, recent_token_budget=120)
    store.write([_record("older", "older context"), _record("recent", "recent short note")], vectors=[[1.0, 0.0], [0.0, 1.0]])
    rows = store.retrieve("visible query", 2)
    assert [row["task_id"] for row in rows] == ["recent"]
    assert store.last_retrieval_audit["retrieval_failed"] is True
    assert store.last_retrieval_audit["retrieval_failure_reason"] == "older_budget_exhausted"
    _assert_audit(store, rows)

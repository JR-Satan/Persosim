from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from integration.bridge import DualWriteStore
from integration.contracts import MemoryCandidate, TaskMemoryRecord, WriteReceipt
from integration.ledger import TaskLedger


def _record(task_id: str = "task_001", task_index: int = 1) -> TaskMemoryRecord:
    return TaskMemoryRecord(
        run_id="run_001",
        setting="lifelong",
        memory_system="fixture",
        persona_id="apu_001",
        task_id=task_id,
        task_index=task_index,
        period_id="period_01",
        source_turns=(
            {"role": "user", "content": f"request {task_id}"},
            {"role": "assistant", "content": f"answer {task_id}"},
        ),
        interaction_success=True,
    )


class FixtureTranscriptStore:
    def __init__(self) -> None:
        self.writes: list[list[dict[str, Any]]] = []

    def write(self, records, *, vectors=None):
        self.writes.append(records)
        return [[0.1, 0.2] for _ in records]

    def retrieve(self, query: str, memory_count_limit: int):
        return [{"query": query, "limit": memory_count_limit}]


class FixtureNativeAdapter:
    memory_system = "fixture"
    persona_id = "apu_001"

    def __init__(self) -> None:
        self.records: list[TaskMemoryRecord] = []
        self.updates: list[tuple[int, str]] = []

    def write_task(self, record: TaskMemoryRecord) -> WriteReceipt:
        self.records.append(record)
        return WriteReceipt(
            task_id=record.task_id,
            native_memory_ids=(f"m-{record.task_id}",),
            native_memory_count=1,
        )

    def retrieve_self(self, query: str, limit: int) -> list[MemoryCandidate]:
        return []

    def periodic_update(self, task_index: int, period_id: str) -> dict[str, Any]:
        self.updates.append((task_index, period_id))
        return {"performed": True}

    def checkpoint(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        return None


def test_task_ledger_round_trips_records_and_rejects_duplicates(tmp_path: Path) -> None:
    ledger = TaskLedger(tmp_path / "task_ledger.jsonl")
    ledger.append(_record())

    reopened = TaskLedger(tmp_path / "task_ledger.jsonl")
    assert reopened.get("task_001") == _record()
    assert reopened.completed_task_ids == ("task_001",)

    with pytest.raises(ValueError, match="duplicate"):
        reopened.append(_record())


def test_dual_write_store_delegates_continuity_and_writes_native_task(tmp_path: Path) -> None:
    transcript = FixtureTranscriptStore()
    native = FixtureNativeAdapter()
    bridge = DualWriteStore(
        transcript_store=transcript,
        native_adapter=native,
        ledger=TaskLedger(tmp_path / "task_ledger.jsonl"),
        run_id="run_001",
        setting="lifelong",
        memory_system="fixture",
        persona_id="apu_001",
        task_metadata={"task_001": {"period_id": "period_01"}},
        receipt_path=tmp_path / "native_write_receipts.jsonl",
    )
    runtime_record = {
        "task_key": {"persona_id": "apu_001", "task_id": "task_001"},
        "task_id": "task_001",
        "task_index": 1,
        "source_turns": [
            {"role": "user", "content": "request task_001"},
            {"role": "assistant", "content": "answer task_001"},
        ],
        "interaction_success": True,
    }

    vectors = bridge.write([runtime_record])

    assert vectors == [[0.1, 0.2]]
    assert native.records == [_record()]
    assert bridge.retrieve("query", 2) == [{"query": "query", "limit": 2}]
    assert bridge.ledger.completed_task_ids == ("task_001",)
    assert "m-task_001" in (tmp_path / "native_write_receipts.jsonl").read_text(encoding="utf-8")


def test_dual_write_store_rejects_cross_persona_and_multi_record_writes(tmp_path: Path) -> None:
    bridge = DualWriteStore(
        transcript_store=FixtureTranscriptStore(),
        native_adapter=FixtureNativeAdapter(),
        ledger=TaskLedger(tmp_path / "ledger.jsonl"),
        run_id="run_001",
        setting="lifelong",
        memory_system="fixture",
        persona_id="apu_001",
        task_metadata={"task_001": {"period_id": "period_01"}},
        receipt_path=tmp_path / "receipts.jsonl",
    )
    valid = {
        "task_key": {"persona_id": "apu_001", "task_id": "task_001"},
        "task_id": "task_001",
        "task_index": 1,
        "source_turns": [{"role": "user", "content": "request"}],
        "interaction_success": True,
    }
    foreign = {**valid, "task_key": {"persona_id": "apu_002", "task_id": "task_001"}}

    with pytest.raises(ValueError, match="only for resume"):
        bridge.write([valid, valid])
    with pytest.raises(ValueError, match="persona"):
        bridge.write([foreign])


def test_dual_write_store_restores_transcript_without_rewriting_native_memory(tmp_path: Path) -> None:
    transcript = FixtureTranscriptStore()
    native = FixtureNativeAdapter()
    bridge = DualWriteStore(
        transcript_store=transcript,
        native_adapter=native,
        ledger=TaskLedger(tmp_path / "ledger.jsonl"),
        run_id="run_001",
        setting="lifelong",
        memory_system="fixture",
        persona_id="apu_001",
        task_metadata={
            "task_001": {
                "task_index": 1,
                "period_id": "period_01",
                "period_end": False,
            }
        },
        receipt_path=tmp_path / "receipts.jsonl",
    )
    record = {
        "task_key": {"persona_id": "apu_001", "task_id": "task_001"},
        "task_id": "task_001",
        "task_index": 1,
        "source_turns": [{"role": "user", "content": "request"}],
        "interaction_success": True,
    }
    bridge.write([record])

    restored = bridge.write([record], vectors=[[0.4, 0.5]])

    assert restored == [[0.1, 0.2]]
    assert len(native.records) == 1
    assert len(transcript.writes) == 2


def test_dual_write_store_restores_multiple_completed_tasks_in_one_batch(
    tmp_path: Path,
) -> None:
    transcript = FixtureTranscriptStore()
    native = FixtureNativeAdapter()
    bridge = DualWriteStore(
        transcript_store=transcript,
        native_adapter=native,
        ledger=TaskLedger(tmp_path / "ledger.jsonl"),
        run_id="run_001",
        setting="lifelong",
        memory_system="fixture",
        persona_id="apu_001",
        task_metadata={
            "task_001": {"task_index": 1, "period_id": "period_01"},
            "task_002": {"task_index": 2, "period_id": "period_01"},
        },
        receipt_path=tmp_path / "receipts.jsonl",
    )
    records = [
        {
            "task_key": {"persona_id": "apu_001", "task_id": task_id},
            "task_id": task_id,
            "task_index": index,
            "source_turns": [{"role": "user", "content": task_id}],
            "interaction_success": True,
        }
        for index, task_id in enumerate(("task_001", "task_002"), start=1)
    ]
    bridge.write([records[0]])
    bridge.write([records[1]])

    restored = bridge.write(records, vectors=[[0.3, 0.4], [0.5, 0.6]])

    assert restored == [[0.1, 0.2], [0.1, 0.2]]
    assert [record.task_id for record in native.records] == ["task_001", "task_002"]
    assert bridge.ledger.completed_task_ids == ("task_001", "task_002")


def test_dual_write_store_runs_periodic_update_once_at_true_period_boundary(tmp_path: Path) -> None:
    native = FixtureNativeAdapter()
    bridge = DualWriteStore(
        transcript_store=FixtureTranscriptStore(),
        native_adapter=native,
        ledger=TaskLedger(tmp_path / "ledger.jsonl"),
        run_id="run_001",
        setting="lifelong",
        memory_system="fixture",
        persona_id="apu_001",
        task_metadata={
            "task_010": {
                "task_index": 10,
                "period_id": "period_01",
                "period_end": True,
            }
        },
        receipt_path=tmp_path / "receipts.jsonl",
    )
    record = {
        "task_key": {"persona_id": "apu_001", "task_id": "task_010"},
        "task_id": "task_010",
        "task_index": 10,
        "source_turns": [{"role": "user", "content": "request"}],
        "interaction_success": True,
    }

    bridge.write([record])
    bridge.write([record], vectors=[[0.4, 0.5]])

    assert native.updates == [(10, "period_01")]
    assert (tmp_path / "native_update_events.jsonl").is_file()

from __future__ import annotations

import json
from pathlib import Path

import pytest

from integration.bridge import DualWriteStore
from integration.contracts import WriteReceipt
from integration.ledger import TaskLedger


class Transcript:
    def __init__(self) -> None:
        self.vectors = []

    def write(self, records, *, vectors=None):
        self.vectors.append(vectors)
        return [[0.1, 0.2] for _ in records]


class BoundaryAdapter:
    memory_system = "fixture"
    persona_id = "synthetic_persona"

    def __init__(self) -> None:
        self.writes = []
        self.updates = []
        self.partial_updates = 0

    def write_task(self, record):
        self.writes.append(record)
        return WriteReceipt(record.task_id, ("synthetic_memory",), 1)

    def periodic_update(self, task_index, period_id):
        self.updates.append((task_index, period_id))
        if len(self.updates) == 1:
            # A failure can occur after backend side effects. Recovery retries
            # maintenance, not an exactly-once transaction in the backend.
            self.partial_updates += 1
            raise RuntimeError("synthetic boundary failure")
        return {"performed": True, "task_index": task_index, "period_id": period_id}


def runtime_record():
    return {
        "task_key": {"persona_id": "synthetic_persona", "task_id": "synthetic_task"},
        "task_id": "synthetic_task",
        "task_index": 10,
        "source_turns": [{"role": "user", "content": "Synthetic request"}],
        "interaction_success": True,
    }


def bridge_at(root: Path, adapter: BoundaryAdapter, *, period_end=True):
    return DualWriteStore(
        transcript_store=Transcript(),
        native_adapter=adapter,
        ledger=TaskLedger(root / "ledger.jsonl"),
        run_id="synthetic_run",
        setting="lifelong",
        memory_system=adapter.memory_system,
        persona_id=adapter.persona_id,
        task_metadata={
            "synthetic_task": {
                "task_index": 10,
                "period_id": "synthetic_period",
                "period_end": period_end,
            }
        },
        receipt_path=root / "receipts.jsonl",
        maintenance_path=root / "maintenance.jsonl",
    )


@pytest.mark.parametrize("replay_vectors", [None, [[0.3, 0.4]]])
def test_failed_boundary_is_recovered_by_completed_ledger_replay(
    tmp_path: Path, replay_vectors
) -> None:
    adapter = BoundaryAdapter()
    first = bridge_at(tmp_path, adapter)
    record = runtime_record()
    with pytest.raises(RuntimeError, match="synthetic boundary failure"):
        first.write([record])

    assert first.ledger.completed_task_ids == ("synthetic_task",)
    assert not (tmp_path / "maintenance.jsonl").exists()
    assert adapter.partial_updates == 1

    # Only the ledger/receipt survived; no saved transcript vectors are needed.
    resumed = bridge_at(tmp_path, adapter)
    assert resumed.write([record], vectors=replay_vectors) == [[0.1, 0.2]]
    resumed.write([record])
    resumed.write([record], vectors=[[0.5, 0.6]])
    bridge_at(tmp_path, adapter).write([record])

    assert len(adapter.writes) == 1
    assert adapter.updates == [(10, "synthetic_period"), (10, "synthetic_period")]
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 1
    assert len((tmp_path / "receipts.jsonl").read_text().splitlines()) == 1
    rows = [json.loads(line) for line in (tmp_path / "maintenance.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["task_id"] == "synthetic_task"
    assert rows[0]["performed"] is True


def test_completed_nonboundary_replay_never_runs_maintenance(tmp_path: Path) -> None:
    adapter = BoundaryAdapter()
    bridge = bridge_at(tmp_path, adapter, period_end=False)
    record = runtime_record()
    bridge.write([record])
    bridge.write([record])
    bridge_at(tmp_path, adapter, period_end=False).write([record])

    assert len(adapter.writes) == 1
    assert adapter.updates == []
    assert not (tmp_path / "maintenance.jsonl").exists()

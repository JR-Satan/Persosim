from __future__ import annotations

from pathlib import Path

import pytest

from integration.adapters.mem0_adapter import Mem0Adapter
from integration.contracts import TaskMemoryRecord


DATA_DIR = Path(__file__).resolve().parents[3] / "data"


class FakeMem0Client:
    def __init__(self, *, normal_ids: list[str], raw_ids: list[str]) -> None:
        self.normal_ids = normal_ids
        self.raw_ids = raw_ids
        self.calls = []

    def add(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        ids = self.raw_ids if kwargs.get("infer") is False else self.normal_ids
        return {"results": [{"id": value} for value in ids]}


def make_adapter(client: FakeMem0Client) -> Mem0Adapter:
    adapter = Mem0Adapter.__new__(Mem0Adapter)
    adapter.read_only = False
    adapter.persona_id = "cap_015"
    adapter.run_id = "mem0-coverage-test"
    adapter.setting = "lifelong"
    adapter.client = client
    return adapter


def record() -> TaskMemoryRecord:
    return TaskMemoryRecord(
        run_id="mem0-coverage-test",
        setting="lifelong",
        memory_system="mem0",
        persona_id="cap_015",
        task_id="task_001",
        task_index=1,
        period_id="period_01",
        source_turns=(
            {"role": "user", "content": "Keep the $37 budget and private reason hidden."},
            {"role": "assistant", "content": "Understood."},
        ),
        interaction_success=True,
    )


def test_mem0_normal_write_does_not_fallback() -> None:
    client = FakeMem0Client(normal_ids=["normal-1"], raw_ids=["raw-1"])
    receipt = make_adapter(client).write_task(record())
    assert receipt.native_memory_ids == ("normal-1",)
    assert len(client.calls) == 1
    assert "infer" not in client.calls[0]


def test_mem0_empty_extraction_uses_raw_fallback() -> None:
    client = FakeMem0Client(normal_ids=[], raw_ids=["raw-1", "raw-2"])
    adapter = make_adapter(client)
    receipt = adapter.write_task(record())
    assert receipt.native_memory_ids == ("raw-1", "raw-2")
    assert len(client.calls) == 2
    assert client.calls[1]["infer"] is False
    assert client.calls[1]["metadata"]["task_id"] == "task_001"
    assert adapter.last_coverage_repair["mode"] == "raw_fallback"
    assert adapter.last_coverage_repair["fallback_used"] is True


def test_mem0_persistent_empty_write_is_an_error() -> None:
    client = FakeMem0Client(normal_ids=[], raw_ids=[])
    with pytest.raises(RuntimeError, match="coverage fallback produced no memories"):
        make_adapter(client).write_task(record())
    assert len(client.calls) == 2

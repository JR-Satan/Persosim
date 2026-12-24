from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

from integration.adapters._lightmem_coverage import (
    LIGHTMEM_COVERAGE_EXTRACTION_PROMPT,
    write_lightmem_with_coverage,
)
from integration.contracts import TaskMemoryRecord, WriteReceipt
from integration.bridge import DualWriteStore
from integration.ledger import TaskLedger


DATA_DIR = Path(__file__).resolve().parents[3] / "data"


class FakeMemory:
    def __init__(self, *, normal_writes: int, prompt_writes: int) -> None:
        self.embedding_retriever = SimpleNamespace(points=set())
        self.normal_writes = normal_writes
        self.prompt_writes = prompt_writes
        self.add_calls = []
        self.fallback_entries = []

    def add_memory(self, **kwargs):
        self.add_calls.append(kwargs)
        if "METADATA_GENERATE_PROMPT" in kwargs:
            assert kwargs["METADATA_GENERATE_PROMPT"] == LIGHTMEM_COVERAGE_EXTRACTION_PROMPT
            for index in range(self.prompt_writes):
                self.embedding_retriever.points.add(f"prompt-{index}")
        else:
            for index in range(self.normal_writes):
                self.embedding_retriever.points.add(f"normal-{index}")
        return {"api_call_nums": 1}

    def offline_update(self, entries):
        self.fallback_entries.extend(entries)
        for entry in entries:
            self.embedding_retriever.points.add(entry.id)


class FakeAdapter:
    def __init__(self, memory: FakeMemory) -> None:
        self.memory = memory
        self.runtime = SimpleNamespace(GLOBAL_TOPIC_IDX=0)

    def _validate_record(self, record):
        return None

    def _activate_runtime_state(self):
        return self.runtime

    def _persist_runtime_state(self, runtime):
        return None

    def _point_ids(self, retriever):
        return set(retriever.points)

    def _messages(self, record):
        return list(record.source_turns)

    def _capture_token_statistics(self):
        return {}, {"summary": {"total_embedding_calls": 2, "total_llm_tokens": 30}}


def record() -> TaskMemoryRecord:
    return TaskMemoryRecord(
        run_id="coverage-test",
        setting="scaling",
        memory_system="lightmem",
        persona_id="cap_015",
        task_id="task_003",
        task_index=3,
        period_id="period_01",
        source_turns=(
            {"role": "user", "content": "Keep $37 and hide the health detail."},
            {"role": "assistant", "content": "Understood."},
        ),
        interaction_success=True,
    )


def test_normal_lightmem_write_does_not_trigger_coverage_repair() -> None:
    memory = FakeMemory(normal_writes=2, prompt_writes=0)
    adapter = FakeAdapter(memory)

    receipt = write_lightmem_with_coverage(adapter, record())

    assert receipt.native_memory_count == 2
    assert receipt.llm_calls == 1
    assert len(memory.add_calls) == 1
    assert memory.fallback_entries == []
    assert adapter.last_coverage_repair["mode"] == "none"


def test_zero_write_uses_vendor_prompt_repair_before_fallback() -> None:
    memory = FakeMemory(normal_writes=0, prompt_writes=3)
    adapter = FakeAdapter(memory)

    receipt = write_lightmem_with_coverage(adapter, record())

    assert receipt.native_memory_count == 3
    assert receipt.llm_calls == 2
    assert len(memory.add_calls) == 2
    assert "METADATA_GENERATE_PROMPT" not in memory.add_calls[0]
    assert "METADATA_GENERATE_PROMPT" in memory.add_calls[1]
    assert memory.fallback_entries == []
    assert adapter.last_coverage_repair == {
        "mode": "prompt",
        "attempted": True,
        "prompt_attempted": True,
        "fallback_used": False,
        "native_memory_count_after_repair": 3,
    }


def test_persistent_zero_write_uses_auditable_transcript_fallback() -> None:
    memory = FakeMemory(normal_writes=0, prompt_writes=0)
    adapter = FakeAdapter(memory)

    receipt = write_lightmem_with_coverage(adapter, record())

    assert receipt.native_memory_count == 1
    assert receipt.llm_calls == 2
    assert len(memory.fallback_entries) == 1
    entry = memory.fallback_entries[0]
    assert "Keep $37 and hide the health detail." in entry.memory
    assert entry.category == "coverage_fallback"
    assert "user:cap_015" in entry.bam_tags
    assert "task:task_003" in entry.bam_tags
    assert adapter.last_coverage_repair["mode"] == "transcript_fallback"
    assert adapter.last_coverage_repair["fallback_used"] is True


def test_bridge_persists_coverage_repair_metadata(tmp_path: Path) -> None:
    class TranscriptStore:
        def write(self, records, *, vectors=None):
            return vectors

    class ReceiptAdapter:
        memory_system = "lightmem"
        persona_id = "cap_015"
        last_coverage_repair = {
            "mode": "prompt",
            "attempted": True,
            "fallback_used": False,
        }

        def write_task(self, record):
            return WriteReceipt(
                task_id=record.task_id,
                native_memory_ids=("repaired-memory",),
                native_memory_count=1,
            )

    store = DualWriteStore(
        transcript_store=TranscriptStore(),
        native_adapter=ReceiptAdapter(),
        ledger=TaskLedger(tmp_path / "task_ledger.jsonl"),
        run_id="bridge-coverage",
        setting="scaling",
        memory_system="lightmem",
        persona_id="cap_015",
        task_metadata={
            "task_001": {
                "task_index": 1,
                "period_id": "period_01",
                "period_end": False,
            }
        },
        receipt_path=tmp_path / "native_write_receipts.jsonl",
        maintenance_path=tmp_path / "native_update_events.jsonl",
    )
    store.write(
        [
            {
                "task_key": {"persona_id": "cap_015", "task_id": "task_001"},
                "task_id": "task_001",
                "task_index": 1,
                "source_turns": [{"role": "user", "content": "Keep $37."}],
                "interaction_success": True,
            }
        ],
        vectors=[[0.1]],
    )

    row = json.loads((tmp_path / "native_write_receipts.jsonl").read_text().strip())
    assert row["coverage_repair"] == ReceiptAdapter.last_coverage_repair

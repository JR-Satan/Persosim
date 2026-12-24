from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.adapters.structmem_adapter import StructMemAdapter
from integration.contracts import TaskMemoryRecord


class FixtureEmbedder:
    def embed(self, text: str):
        return [0.2, 0.3]


class FixtureEntryRetriever:
    def __init__(self) -> None:
        self.points = [
            {
                "id": "e1",
                "payload": {
                    "memory": "first event",
                    "bam_tags": ["personsim", "user:apu_001", "task:task_003"],
                    "entry_type": "factual",
                },
            },
            {
                "id": "e2",
                "payload": {
                    "memory": "second event",
                    "bam_tags": ["personsim", "user:apu_001", "task:task_011"],
                    "entry_type": "relational",
                },
            },
        ]

    def update(self, *, vector_id, payload):
        point = next(row for row in self.points if row["id"] == vector_id)
        point["payload"] = dict(payload)

    def get_all(self, with_vectors=True, with_payload=True):
        return list(self.points)

    def search(self, *, query_vector, limit, filters=None, return_full=False):
        return [
            {"id": "e2", "score": 0.80, "payload": self.points[1]["payload"]}
        ][:limit]


class FixtureSummaryRetriever:
    def search(self, *, query_vector, limit, filters=None, return_full=False):
        return [
            {
                "id": "s1",
                "score": 0.95,
                "payload": {
                    "summary": "The meal plan evolved across two tasks.",
                    "covered_entry_ids": ["e1", "e2"],
                    "seed_entry_ids": [],
                },
            }
        ][:limit]


class FixtureStructMemory:
    def __init__(self) -> None:
        self.embedding_retriever = FixtureEntryRetriever()
        self.summary_retriever = FixtureSummaryRetriever()
        self.text_embedder = FixtureEmbedder()
        self.add_calls = []
        self.summarize_calls = []

    def add_memory(self, *, messages, force_segment, force_extract, boundmem_tags):
        self.add_calls.append(boundmem_tags)
        self.embedding_retriever.points.append(
            {"id": "e3", "payload": {"memory": "new", "bam_tags": boundmem_tags}}
        )
        return {"api_call_nums": 2}

    def summarize(self, **kwargs):
        self.summarize_calls.append(kwargs)
        return {"total_summaries": 1, "total_entries": 3}

    def get_token_statistics(self):
        return {"summary": {"total_llm_calls": 3, "total_tokens": 500}}


def _record() -> TaskMemoryRecord:
    return TaskMemoryRecord(
        run_id="structmem_lifelong_001",
        setting="lifelong",
        memory_system="structmem",
        persona_id="apu_001",
        task_id="task_015",
        task_index=15,
        period_id="period_02",
        source_turns=(
            {"role": "user", "content": "Update the plan."},
            {"role": "assistant", "content": "Updated."},
        ),
        interaction_success=True,
    )


def test_structmem_writes_event_memories_with_task_tags(tmp_path: Path) -> None:
    memory = FixtureStructMemory()
    adapter = StructMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="structmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=memory,
    )
    adapter._summary_runtime = lambda: SimpleNamespace(
        GLOBAL_TOPIC_IDX=0,
        GLOBAL_LAST_SUMMARY_TIME=None,
    )

    receipt = adapter.write_task(_record())

    assert receipt.native_memory_ids == ("e3",)
    assert receipt.llm_calls == 2
    assert "task:task_015" in memory.add_calls[0]
    assert "success:true" in memory.add_calls[0]


def test_structmem_merges_summary_and_entry_with_full_provenance(tmp_path: Path) -> None:
    adapter = StructMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="structmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=FixtureStructMemory(),
    )

    candidates = adapter.retrieve_self("meal plan", limit=2)

    assert [candidate.memory_id for candidate in candidates] == ["s1", "e2"]
    assert candidates[0].representation_type == "summary"
    assert candidates[0].source_task_ids == ("task_003", "task_011")
    assert candidates[0].ranking_score == 0.95
    assert candidates[1].representation_type == "relational"


def test_structmem_periodic_update_runs_consolidation(tmp_path: Path) -> None:
    memory = FixtureStructMemory()
    adapter = StructMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="structmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=memory,
    )
    adapter._summary_runtime = lambda: SimpleNamespace(
        GLOBAL_TOPIC_IDX=0,
        GLOBAL_LAST_SUMMARY_TIME=None,
    )

    event = adapter.periodic_update(task_index=20, period_id="period_02")

    assert event["performed"] is True
    assert event["operation"] == "consolidation"
    assert memory.summarize_calls[0]["process_all"] is True
    assert memory.summarize_calls[0]["enable_cross_event"] is True


def test_structmem_runtime_state_is_per_store_and_persistent(tmp_path: Path) -> None:
    runtime = SimpleNamespace(GLOBAL_TOPIC_IDX=99, GLOBAL_LAST_SUMMARY_TIME=None)

    class StatefulAdapter(StructMemAdapter):
        def _summary_runtime(self):
            return runtime

    memory = FixtureStructMemory()
    original_summarize = memory.summarize

    def summarize(**kwargs):
        runtime.GLOBAL_TOPIC_IDX = 7
        runtime.GLOBAL_LAST_SUMMARY_TIME = 1769947200.0
        return original_summarize(**kwargs)

    memory.summarize = summarize
    adapter = StatefulAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="structmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=memory,
    )

    adapter.periodic_update(20, "period_02")
    runtime.GLOBAL_TOPIC_IDX = 500
    runtime.GLOBAL_LAST_SUMMARY_TIME = None
    adapter._activate_runtime_state()

    assert runtime.GLOBAL_TOPIC_IDX == 7
    assert runtime.GLOBAL_LAST_SUMMARY_TIME == 1769947200.0
    assert (tmp_path / "structmem_state.json").is_file()


def test_structmem_frozen_shard_rejects_consolidation(tmp_path: Path) -> None:
    adapter = StructMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="structmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=FixtureStructMemory(),
        read_only=True,
    )

    with pytest.raises(PermissionError, match="frozen"):
        adapter.periodic_update(20, "period_02")
    assert adapter.retrieve("plan", 1)[0].memory_id == "s1"

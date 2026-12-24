from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.adapters.lightmem_adapter import LightMemAdapter
from integration.contracts import TaskMemoryRecord


class FixtureEmbedder:
    def embed(self, text: str):
        assert text
        return [0.1, 0.2]


class FixtureRetriever:
    def __init__(self) -> None:
        self.points = [
            {
                "id": "old",
                "payload": {
                    "memory": '[[BAM_TAGS:["personsim","user:apu_001","task:task_001"]]] old fact',
                    "bam_tags": ["personsim", "user:apu_001", "task:task_001"],
                },
            }
        ]

    def get_all(self, with_vectors=True, with_payload=True):
        return list(self.points)

    def search(self, *, query_vector, limit, filters=None, return_full=False):
        assert query_vector == [0.1, 0.2]
        return [
            {
                "id": "new",
                "score": 0.88,
                "payload": {
                    "memory": '[[BAM_TAGS:["personsim","user:apu_001","task:task_003"]]] User budget is $80.',
                    "bam_tags": ["personsim", "user:apu_001", "task:task_003"],
                    "time_stamp": "2026-01-03T09:00:00.000",
                },
            }
        ][:limit]


class FixtureLightMemory:
    def __init__(self) -> None:
        self.embedding_retriever = FixtureRetriever()
        self.text_embedder = FixtureEmbedder()
        self.add_calls = []
        self.queue_calls = 0
        self.update_calls = 0

    def add_memory(self, *, messages, force_segment, force_extract, boundmem_tags):
        self.add_calls.append(
            {
                "messages": messages,
                "force_segment": force_segment,
                "force_extract": force_extract,
                "boundmem_tags": boundmem_tags,
            }
        )
        self.embedding_retriever.points.append(
            {
                "id": "new",
                "payload": {"memory": "new fact", "bam_tags": boundmem_tags},
            }
        )
        return {"api_call_nums": 1}

    def construct_update_queue_all_entries(self):
        self.queue_calls += 1

    def offline_update_all_entries(self):
        self.update_calls += 1

    def get_token_statistics(self):
        return {"summary": {"total_llm_calls": 1, "total_tokens": 123}}


def _record(setting: str = "lifelong") -> TaskMemoryRecord:
    return TaskMemoryRecord(
        run_id=f"lightmem_{setting}_001",
        setting=setting,
        memory_system="lightmem",
        persona_id="apu_001",
        task_id="task_003",
        task_index=3,
        period_id="period_01",
        source_turns=(
            {"role": "user", "content": "My budget is $80."},
            {"role": "assistant", "content": "Here is a plan."},
        ),
        interaction_success=True,
    )


def test_lightmem_writes_task_and_reports_new_native_ids(tmp_path: Path) -> None:
    memory = FixtureLightMemory()
    adapter = LightMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="lightmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=memory,
    )

    receipt = adapter.write_task(_record())

    assert receipt.native_memory_ids == ("new",)
    assert receipt.llm_calls == 1
    call = memory.add_calls[0]
    assert call["boundmem_tags"] == [
        "personsim",
        "user:apu_001",
        "task:task_003",
        "success:true",
    ]
    assert all(message["task_id"] == "task_003" for message in call["messages"])


def test_lightmem_returns_raw_score_and_task_provenance(tmp_path: Path) -> None:
    adapter = LightMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="lightmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=FixtureLightMemory(),
    )

    candidate = adapter.retrieve_self("meal budget", limit=1)[0]

    assert candidate.memory_system == "lightmem"
    assert candidate.memory_id == "new"
    assert candidate.text == "User budget is $80."
    assert candidate.source_task_ids == ("task_003",)
    assert candidate.ranking_score == 0.88


def test_lightmem_periodic_update_runs_queue_and_offline_update(tmp_path: Path) -> None:
    memory = FixtureLightMemory()
    adapter = LightMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="lightmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=memory,
    )

    event = adapter.periodic_update(task_index=10, period_id="period_01")

    assert memory.queue_calls == 1
    assert memory.update_calls == 1
    assert event["performed"] is True
    assert event["task_index"] == 10
    assert "queue_result" in event
    assert "update_result" in event


def test_lightmem_frozen_shard_is_query_only(tmp_path: Path) -> None:
    adapter = LightMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="lightmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=FixtureLightMemory(),
        read_only=True,
    )

    with pytest.raises(PermissionError, match="frozen"):
        adapter.write_task(_record())
    with pytest.raises(PermissionError, match="frozen"):
        adapter.periodic_update(10, "period_01")
    assert adapter.retrieve("budget", 1)


def test_lightmem_topic_counter_is_restored_per_store(tmp_path: Path) -> None:
    runtime = SimpleNamespace(GLOBAL_TOPIC_IDX=99)
    memory = FixtureLightMemory()
    original_add = memory.add_memory

    def add_memory(**kwargs):
        runtime.GLOBAL_TOPIC_IDX += 1
        return original_add(**kwargs)

    memory.add_memory = add_memory
    adapter = LightMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="lightmem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        memory=memory,
    )
    adapter._injected_runtime = runtime

    adapter.write_task(_record())
    runtime.GLOBAL_TOPIC_IDX = 500
    adapter._activate_runtime_state()

    assert runtime.GLOBAL_TOPIC_IDX == 1
    assert (tmp_path / "lightmem_state.json").is_file()

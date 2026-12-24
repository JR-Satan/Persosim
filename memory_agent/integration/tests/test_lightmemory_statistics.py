from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

from integration.adapters._lightmem_common import LightMemoryNativeAdapter
from integration.contracts import TaskMemoryRecord


class FakeRetriever:
    def __init__(self) -> None:
        self.points: list[dict] = []

    def get_all(self, **kwargs):
        return list(self.points)


class FakeMemory:
    def __init__(self) -> None:
        self.embedding_retriever = FakeRetriever()
        self.text_embedder = SimpleNamespace(embed=lambda value: [0.1])
        self.calls = 0
        self.tokens = 0

    def add_memory(self, **kwargs):
        self.calls += 1
        self.tokens += 125
        self.embedding_retriever.points.append(
            {"id": f"memory-{self.calls}", "payload": {}}
        )
        return {"api_call_nums": 1}

    def get_token_statistics(self):
        return {
            "summary": {
                "total_llm_calls": self.calls,
                "total_llm_tokens": self.tokens,
                "total_embedding_calls": self.calls * 2,
                "total_embedding_tokens": 0,
            },
            "llm": {
                "add_memory": {
                    "calls": self.calls,
                    "prompt_tokens": self.tokens - self.calls * 25,
                    "completion_tokens": self.calls * 25,
                    "total_tokens": self.tokens,
                }
            },
        }

    def construct_update_queue_all_entries(self):
        return None

    def offline_update_all_entries(self):
        return None


def _record(task_id: str, task_index: int) -> TaskMemoryRecord:
    return TaskMemoryRecord(
        run_id="run_001",
        setting="lifelong",
        memory_system="lightmem",
        persona_id="apu_001",
        task_id=task_id,
        task_index=task_index,
        period_id="period_01",
        source_turns=(
            {"role": "user", "content": "request"},
            {"role": "assistant", "content": "answer"},
        ),
        interaction_success=True,
    )


def test_lightmemory_receipts_and_checkpoint_keep_cumulative_tokens_across_resume(
    tmp_path: Path,
) -> None:
    first_backend = FakeMemory()
    first = LightMemoryNativeAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="run_001",
        setting="lifelong",
        api_key="test-0",
        memory=first_backend,
    )

    first_receipt = first.write_task(_record("task_001", 1))
    second_receipt = first.write_task(_record("task_002", 2))
    checkpoint = first.checkpoint()

    assert first_receipt.token_usage == {"total_tokens": 125}
    assert second_receipt.token_usage == {"total_tokens": 125}
    assert first_receipt.embedding_calls == 2
    assert checkpoint["token_statistics"]["summary"]["total_llm_tokens"] == 250

    resumed_backend = FakeMemory()
    resumed_backend.embedding_retriever.points = list(
        first_backend.embedding_retriever.points
    )
    resumed = LightMemoryNativeAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="run_001",
        setting="lifelong",
        api_key="test-0",
        memory=resumed_backend,
    )

    assert resumed.checkpoint()["token_statistics"]["summary"][
        "total_llm_tokens"
    ] == 250
    state = json.loads((tmp_path / "lightmem_state.json").read_text(encoding="utf-8"))
    assert state["global_topic_idx"] == 0
    assert not (tmp_path / "lightmem_state.json.tmp").exists()

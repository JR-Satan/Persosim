from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.adapters.a_mem_adapter import AMemAdapter
from integration.contracts import TaskMemoryRecord


class FixtureNote:
    def __init__(self, content: str, note_id: str) -> None:
        self.content = content
        self.id = note_id
        self.keywords = ["budget"]
        self.links = []
        self.retrieval_count = 0
        self.timestamp = "202601030900"
        self.last_accessed = "202601030900"
        self.context = "meal planning"
        self.evolution_history = []
        self.category = "Personsim dialogue"
        self.tags = ["meal"]


class FixtureAMemSystem:
    def __init__(self) -> None:
        self.memories = {}
        self.evo_cnt = 2
        self.evo_threshold = 10
        self.added = []

    def analyze_content(self, content: str):
        return {"keywords": ["budget"], "context": "meal planning", "tags": ["meal"]}

    def add_note(self, content: str, **kwargs):
        self.added.append({"content": content, "kwargs": kwargs})
        note = FixtureNote(content, "note-1")
        self.memories[note.id] = note
        self.evo_cnt = 3
        return note.id

    def consolidate_memories(self):
        # The adapter re-indexes after every write so retrieval sees the same
        # graph state that is checkpointed (see AMemAdapter.write_task).
        self.consolidations = getattr(self, "consolidations", 0) + 1

    def search_agentic(self, query: str, k: int):
        return [
            {
                "id": "note-1",
                "content": self.memories.get("note-1", FixtureNote(
                    "[persona_id=apu_001][task_id=task_003][task_index=3]\n"
                    "user: My budget is $80.\n"
                    "assistant: Here is a plan.",
                    "note-1",
                )).content,
                "context": "meal planning",
                "keywords": ["budget"],
                "tags": ["meal"],
                "timestamp": "202601030900",
                "category": "Personsim dialogue",
                "score": 0.25,
                "is_neighbor": False,
            }
        ][:k]


def _record() -> TaskMemoryRecord:
    return TaskMemoryRecord(
        run_id="a_mem_lifelong_001",
        setting="lifelong",
        memory_system="a_mem",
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


def test_a_mem_writes_task_note_and_persists_complete_state(tmp_path: Path) -> None:
    system = FixtureAMemSystem()
    adapter = AMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="a_mem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        system=system,
    )

    receipt = adapter.write_task(_record())

    assert receipt.native_memory_ids == ("note-1",)
    assert system.consolidations == 1
    assert "[persona_id=apu_001]" in system.added[0]["content"]
    assert "[task_id=task_003]" in system.added[0]["content"]
    assert "[interaction_success=true]" in system.added[0]["content"]
    state = json.loads((tmp_path / "a_mem_state.json").read_text(encoding="utf-8"))
    assert state["evo_threshold"] == 10
    assert state["evo_cnt"] == 3
    assert state["memories"][0]["id"] == "note-1"
    assert "test-1" not in (tmp_path / "a_mem_state.json").read_text(encoding="utf-8")


def test_a_mem_maps_chroma_distance_to_higher_is_better_ranking(tmp_path: Path) -> None:
    adapter = AMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="a_mem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        system=FixtureAMemSystem(),
    )

    candidate = adapter.retrieve_self("budget", limit=1)[0]

    assert candidate.source_task_ids == ("task_003",)
    # Only the earlier user's stated constraints reach the tested agent.
    assert candidate.text == "User: My budget is $80."
    assert candidate.raw_score == 0.25
    assert candidate.score_kind == "distance"
    assert candidate.ranking_score == -0.25


def test_a_mem_uses_threshold_ten_and_has_no_periodic_rebuild(tmp_path: Path) -> None:
    system = FixtureAMemSystem()
    adapter = AMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="a_mem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        system=system,
    )

    event = adapter.periodic_update(10, "period_01")

    assert system.evo_threshold == 10
    assert event == {"performed": False, "reason": "a_mem_evolves_during_write"}


def test_a_mem_frozen_shard_rejects_writes(tmp_path: Path) -> None:
    adapter = AMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="a_mem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        system=FixtureAMemSystem(),
        read_only=True,
    )

    with pytest.raises(PermissionError, match="frozen"):
        adapter.write_task(_record())
    assert adapter.retrieve("budget", 1)


def test_a_mem_read_only_backend_uses_disposable_chroma_copy(tmp_path: Path) -> None:
    online = AMemAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="a_mem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        system=FixtureAMemSystem(),
    )
    online.close()
    chroma = tmp_path / "chroma"
    chroma.mkdir()
    original = chroma / "chroma.sqlite3"
    original.write_bytes(b"frozen")

    class MutatingOpenAdapter(AMemAdapter):
        def _create_system(self, api_key: str):
            (self._chroma_dir / "chroma.sqlite3").write_bytes(b"opened")
            return FixtureAMemSystem()

    frozen = MutatingOpenAdapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="a_mem_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        read_only=True,
    )

    assert original.read_bytes() == b"frozen"
    frozen.close()

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


MEMORY_AGENT_ROOT = Path(__file__).resolve().parents[2]
if str(MEMORY_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(MEMORY_AGENT_ROOT))

from integration.contracts import TaskMemoryRecord
from integration.adapters.mem0_adapter import Mem0Adapter


class FixtureMem0:
    def __init__(self) -> None:
        self.add_calls = []
        self.search_calls = []

    def add(self, messages, *, user_id, metadata):
        self.add_calls.append(
            {"messages": messages, "user_id": user_id, "metadata": metadata}
        )
        return {
            "results": [
                {"id": "m1", "memory": "User has an $80 weekly meal budget.", "event": "ADD"}
            ]
        }

    def search(self, *, query, top_k, filters):
        self.search_calls.append(
            {"query": query, "top_k": top_k, "filters": filters}
        )
        return {
            "results": [
                {
                    "id": "m1",
                    "memory": "User has an $80 weekly meal budget.",
                    "score": 0.91,
                    "user_id": "apu_001",
                    "metadata": {
                        "persona_id": "apu_001",
                        "task_id": "task_003",
                        "task_index": 3,
                        "period_id": "period_01",
                        "interaction_success": True,
                    },
                }
            ]
        }


def _record() -> TaskMemoryRecord:
    return TaskMemoryRecord(
        run_id="mem0_lifelong_001",
        setting="lifelong",
        memory_system="mem0",
        persona_id="apu_001",
        task_id="task_003",
        task_index=3,
        period_id="period_01",
        source_turns=(
            {"role": "user", "content": "My budget is $80."},
            {"role": "assistant", "content": "Here is the plan."},
            {"role": "user", "content": "That works."},
        ),
        interaction_success=True,
    )


def test_mem0_adapter_writes_one_complete_task_with_provenance(tmp_path: Path) -> None:
    client = FixtureMem0()
    adapter = Mem0Adapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="mem0_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        client=client,
    )

    receipt = adapter.write_task(_record())

    assert receipt.native_memory_ids == ("m1",)
    assert client.add_calls[0]["user_id"] == "apu_001"
    assert [row["role"] for row in client.add_calls[0]["messages"]] == [
        "user",
        "assistant",
        "user",
    ]
    assert client.add_calls[0]["metadata"]["task_id"] == "task_003"
    config_text = (tmp_path / "adapter_config.json").read_text(encoding="utf-8")
    assert "test-1" not in config_text


def test_mem0_adapter_maps_native_search_to_common_candidate(tmp_path: Path) -> None:
    client = FixtureMem0()
    adapter = Mem0Adapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="mem0_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        client=client,
    )

    candidates = adapter.retrieve_self("weekly meal budget", limit=1)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.memory_system == "mem0"
    assert candidate.source_user_id == "apu_001"
    assert candidate.source_task_ids == ("task_003",)
    assert candidate.ranking_score == 0.91
    assert client.search_calls[0]["filters"] == {"user_id": "apu_001"}


def test_mem0_frozen_adapter_rejects_writes_but_allows_search(tmp_path: Path) -> None:
    adapter = Mem0Adapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="mem0_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        client=FixtureMem0(),
        read_only=True,
    )

    with pytest.raises(PermissionError, match="frozen"):
        adapter.write_task(_record())
    assert adapter.retrieve("budget", limit=1)[0].memory_id == "m1"


def test_mem0_adapter_rejects_identity_mismatch(tmp_path: Path) -> None:
    adapter = Mem0Adapter(
        store_dir=tmp_path,
        persona_id="apu_002",
        run_id="mem0_lifelong_001",
        setting="lifelong",
        api_key="test-1",
        client=FixtureMem0(),
    )

    with pytest.raises(ValueError, match="persona"):
        adapter.write_task(_record())


def test_mem0_config_is_valid_json_without_secret(tmp_path: Path) -> None:
    Mem0Adapter(
        store_dir=tmp_path,
        persona_id="apu_001",
        run_id="run_001",
        setting="scaling",
        api_key="test-1",
        client=FixtureMem0(),
    )
    config = json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["setting"] == "scaling"
    assert "api_key" not in config

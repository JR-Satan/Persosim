from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from integration.runtime_factory import (
    ConditionResources,
    build_condition_resources,
    build_task_metadata,
)
from integration.scripts.freeze_population import freeze_population


from personsim_eval.paths import DATA_DIR


def test_task_metadata_marks_synthetic_period_boundaries_and_final_task() -> None:
    metadata = build_task_metadata(DATA_DIR, "cap_002")

    assert len(metadata) == 50
    assert metadata["task_001"]["period_end"] is False
    assert metadata["task_003"]["period_end"] is True
    assert metadata["task_010"]["period_end"] is True
    assert metadata["task_020"]["period_end"] is False
    assert metadata["task_050"]["period_end"] is True


def test_freeze_population_requires_complete_ledgers_and_never_reingests(tmp_path: Path) -> None:
    source_root = tmp_path / "runs" / "users"
    for persona_id in ("apu_001", "apu_002"):
        user_root = source_root / persona_id
        (user_root / "native_store").mkdir(parents=True)
        (user_root / "native_store" / "db.bin").write_bytes(persona_id.encode())
        (user_root / "audit").mkdir()
        rows = [json.dumps({"task_id": f"task_{index:03d}"}) for index in range(1, 3)]
        (user_root / "audit" / "task_ledger.jsonl").write_text(
            "\n".join(rows) + "\n",
            encoding="utf-8",
        )

    manifest = freeze_population(
        memory_system="mem0",
        source_users_root=source_root,
        pool_root=tmp_path / "pool",
        source_run_id="mem0_lifelong_001",
        persona_ids=("apu_001", "apu_002"),
        required_task_count=2,
    )

    assert manifest["user_count"] == 2
    assert (tmp_path / "pool" / "users" / "apu_001" / "native_store" / "db.bin").is_file()


def test_freeze_population_rejects_incomplete_lifelong_user(tmp_path: Path) -> None:
    user_root = tmp_path / "users" / "apu_001"
    (user_root / "native_store").mkdir(parents=True)
    (user_root / "native_store" / "db.bin").write_bytes(b"x")
    (user_root / "audit").mkdir()
    (user_root / "audit" / "task_ledger.jsonl").write_text(
        '{"task_id":"task_001"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="expected 50"):
        freeze_population(
            memory_system="mem0",
            source_users_root=tmp_path / "users",
            pool_root=tmp_path / "pool",
            source_run_id="mem0_lifelong_001",
            persona_ids=("apu_001",),
        )


def test_fresh_condition_rejects_preexisting_native_store(tmp_path: Path) -> None:
    native = tmp_path / "native"
    native.mkdir()

    with pytest.raises(FileExistsError, match="fresh condition"):
        build_condition_resources(
            memory_system="mem0",
            setting="lifelong",
            data_dir=DATA_DIR,
            runtime_output_root=tmp_path / "runtime",
            native_store_dir=native,
            audit_dir=tmp_path / "audit",
            run_id="mem0_lifelong_test",
            persona_id="cap_002",
            task_ids=("task_001",),
            api_key="test-1",
        )


def test_condition_resources_materializes_native_retrieval_audit(tmp_path: Path) -> None:
    class Runner:
        output_dir = tmp_path / "runtime"
        config = SimpleNamespace(run_id="run_001", setting="scaling")

        def run(self):
            self.output_dir.mkdir()
            (self.output_dir / "interaction_results.jsonl").write_text(
                json.dumps(
                    {
                        "task_key": {"persona_id": "apu_001", "task_id": "task_001"},
                        "native_retrievals_by_turn": [
                            {"turn_index": 1, "query": "q", "self": [], "peer": []}
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            return {"status": "complete"}

    class Adapter:
        memory_system = "fixture"
        closed = False

        def checkpoint(self):
            return {"native_memory_count": 3}

        def close(self):
            self.closed = True

    adapter = Adapter()
    resources = ConditionResources(
        runner=Runner(),
        native_adapter=adapter,
        peer_pool=None,
        audit_dir=tmp_path / "audit",
    )

    assert resources.run()["status"] == "complete"
    assert adapter.closed is True
    assert (tmp_path / "audit" / "native_retrievals.jsonl").is_file()
    stats = json.loads(
        (tmp_path / "audit" / "memory_statistics.json").read_text(encoding="utf-8")
    )
    assert stats["native_memory_count"] == 3

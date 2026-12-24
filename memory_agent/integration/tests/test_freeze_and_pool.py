from __future__ import annotations

import json
from pathlib import Path

import pytest

from integration.contracts import MemoryCandidate
from integration.tests.native_source_fixtures import write_source_runtime
from integration.freeze import (
    freeze_store,
    verify_frozen_store,
    verify_population_manifest,
    write_population_manifest,
)
from integration.pool_manager import PopulationPoolManager
from integration.qualification import (
    build_qualified_population_manifest,
    qualified_task_ids_by_user,
    verify_qualified_population_manifest,
)


class FixtureShard:
    memory_system = "fixture"

    def __init__(self, persona_id: str, candidates: list[MemoryCandidate]) -> None:
        self.persona_id = persona_id
        self.candidates = candidates
        self.closed = False

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        assert query
        return self.candidates[:limit]

    def close(self) -> None:
        self.closed = True


def _candidate(user: str, memory_id: str, score: float) -> MemoryCandidate:
    return MemoryCandidate(
        memory_system="fixture",
        memory_id=memory_id,
        text=f"memory {memory_id}",
        source_user_id=user,
        source_task_ids=("task_001",),
        representation_type="fact",
        raw_score=score,
        score_kind="similarity",
        ranking_score=score,
        metadata={},
    )


def test_freeze_store_copies_canonical_files_and_verifies_hash(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "db").mkdir(parents=True)
    (source / "db" / "storage.sqlite").write_bytes(b"native-memory")
    (source / "state.json").write_text('{"evo_cnt": 3}', encoding="utf-8")
    (source / ".lock").write_text("transient", encoding="utf-8")
    (source / "logs").mkdir()
    (source / "logs" / "run.log").write_text("transient", encoding="utf-8")

    frozen = tmp_path / "pool" / "users" / "apu_001"
    manifest = freeze_store(
        source_dir=source,
        frozen_dir=frozen,
        memory_system="a_mem",
        persona_id="apu_001",
        source_run_id="lifelong_001",
        completed_task_count=50,
    )

    assert (frozen / "native_store" / "db" / "storage.sqlite").read_bytes() == b"native-memory"
    assert not (frozen / "native_store" / ".lock").exists()
    assert not (frozen / "native_store" / "logs").exists()
    assert manifest["completed_task_count"] == 50
    assert verify_frozen_store(frozen / "shard_manifest.json") == manifest

    stored = json.loads((frozen / "shard_manifest.json").read_text(encoding="utf-8"))
    assert stored["canonical_store_sha256"].startswith("sha256:")


def test_frozen_store_verification_detects_mutation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "store.bin").write_bytes(b"before")
    frozen = tmp_path / "frozen"
    freeze_store(
        source_dir=source,
        frozen_dir=frozen,
        memory_system="mem0",
        persona_id="apu_001",
        source_run_id="lifelong_001",
        completed_task_count=50,
    )
    (frozen / "native_store" / "store.bin").write_bytes(b"after")

    with pytest.raises(ValueError, match="hash"):
        verify_frozen_store(frozen / "shard_manifest.json")


def test_population_pool_queries_top_one_per_user_then_global_top_k() -> None:
    shards = {
        "apu_001": FixtureShard("apu_001", [_candidate("apu_001", "target", 0.99)]),
        "apu_002": FixtureShard(
            "apu_002",
            [_candidate("apu_002", "u2-best", 0.90), _candidate("apu_002", "u2-extra", 0.80)],
        ),
        "apu_003": FixtureShard("apu_003", [_candidate("apu_003", "u3", 0.85)]),
    }
    pool = PopulationPoolManager(
        memory_system="fixture",
        shards=shards,
        eligible_task_ids_by_user={
            "apu_001": frozenset({"task_001"}),
            "apu_002": frozenset({"task_001"}),
            "apu_003": frozenset({"task_001"}),
        },
        eligibility_filter_id="evaluator_pass_true_only_v1",
    )

    selected = pool.retrieve_peers(
        query="meal budget",
        target_user_id="apu_001",
        candidate_user_ids=("apu_002", "apu_003"),
        k=2,
    )

    assert [item.memory_id for item in selected] == ["u2-best", "u3"]
    assert pool.audit[-1]["queried_source_users"] == ["apu_002", "apu_003"]
    pool.close()
    assert all(shard.closed for shard in shards.values())


def test_population_pool_rejects_cross_system_candidate() -> None:
    wrong = MemoryCandidate(
        memory_system="other",
        memory_id="m1",
        text="wrong system",
        source_user_id="apu_002",
        source_task_ids=("task_001",),
        representation_type="fact",
        raw_score=0.9,
        score_kind="similarity",
        ranking_score=0.9,
        metadata={},
    )
    pool = PopulationPoolManager(
        memory_system="fixture",
        shards={"apu_002": FixtureShard("apu_002", [wrong])},
        eligible_task_ids_by_user={"apu_002": frozenset({"task_001"})},
        eligibility_filter_id="evaluator_pass_true_only_v1",
    )

    with pytest.raises(ValueError, match="another memory system"):
        pool.retrieve_peers(
            query="query",
            target_user_id="apu_001",
            candidate_user_ids=("apu_002",),
            k=1,
        )


def test_population_manifest_binds_same_system_lifelong_shards(tmp_path: Path) -> None:
    pool_root = tmp_path / "pool"
    for persona_id in ("apu_001", "apu_002"):
        source = tmp_path / f"source-{persona_id}"
        source.mkdir()
        (source / "store.bin").write_bytes(persona_id.encode("utf-8"))
        freeze_store(
            source_dir=source,
            frozen_dir=pool_root / "users" / persona_id,
            memory_system="mem0",
            persona_id=persona_id,
            source_run_id="mem0_lifelong_001",
            completed_task_count=50,
        )

    manifest = write_population_manifest(
        pool_root=pool_root,
        memory_system="mem0",
        source_run_id="mem0_lifelong_001",
        expected_user_ids=("apu_001", "apu_002"),
        vendor_version="mem0ai==2.0.12",
        adapter_version="test-adapter-v1",
        llm_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
    )

    assert manifest["user_count"] == 2
    assert manifest["tasks_per_persona"] == 50
    assert [row["persona_id"] for row in manifest["users"]] == ["apu_001", "apu_002"]
    assert verify_population_manifest(pool_root / "population_manifest.json") == manifest


def test_population_pool_excludes_current_task_before_per_user_top_one() -> None:
    current = MemoryCandidate(
        memory_system="fixture",
        memory_id="current",
        text="current task",
        source_user_id="apu_002",
        source_task_ids=("task_011",),
        representation_type="fact",
        raw_score=0.99,
        score_kind="similarity",
        ranking_score=0.99,
        metadata={},
    )
    prior = _candidate("apu_002", "prior", 0.80)
    pool = PopulationPoolManager(
        memory_system="fixture",
        shards={"apu_002": FixtureShard("apu_002", [current, prior])},
        eligible_task_ids_by_user={"apu_002": frozenset({"task_001"})},
        eligibility_filter_id="evaluator_pass_true_only_v1",
    )

    selected = pool.retrieve_peers(
        query="query",
        target_user_id="apu_001",
        candidate_user_ids=("apu_002",),
        k=1,
        excluded_task_id="task_011",
    )

    assert [row.memory_id for row in selected] == ["prior"]


def test_qualified_pool_filters_failed_task_provenance_before_global_selection(
    tmp_path: Path,
) -> None:
    pool_root = tmp_path / "frozen"
    run_root = tmp_path / "lifelong"
    for persona_id in ("apu_001", "apu_002"):
        source = tmp_path / f"native-{persona_id}"
        source.mkdir()
        (source / "store.bin").write_bytes(persona_id.encode("utf-8"))
        freeze_store(
            source_dir=source,
            frozen_dir=pool_root / "users" / persona_id,
            memory_system="fixture",
            persona_id=persona_id,
            source_run_id="run_001",
            completed_task_count=2,
        )
        runtime = run_root / "users" / persona_id / "runtime" / "run_001"
        runtime.mkdir(parents=True)
        write_source_runtime(runtime, persona_id=persona_id, run_id="run_001",
                             verdicts={"task_001": [True], "task_002": [True]},
                             successes={"task_001": True, "task_002": False})
    write_population_manifest(
        pool_root=pool_root,
        memory_system="fixture",
        source_run_id="run_001",
        expected_user_ids=("apu_001", "apu_002"),
        vendor_version="fixture-v1",
        adapter_version="fixture-adapter-v1",
        llm_model="fixture-llm",
        embedding_model="fixture-embedding",
    )
    qualified = build_qualified_population_manifest(
        frozen_population_manifest_path=pool_root / "population_manifest.json",
        lifelong_run_root=run_root,
        output_path=tmp_path / "qualified_population_manifest.json",
        required_task_count=2,
    )
    assert qualified["eligible_task_count"] == 2
    verified = verify_qualified_population_manifest(
        tmp_path / "qualified_population_manifest.json"
    )
    pool = PopulationPoolManager(
        memory_system="fixture",
        shards={
            "apu_002": FixtureShard(
                "apu_002",
                [
                    MemoryCandidate(
                        memory_system="fixture", memory_id="failed", text="failed",
                        source_user_id="apu_002", source_task_ids=("task_002",),
                        representation_type="fact", raw_score=0.99, score_kind="similarity",
                        ranking_score=0.99, metadata={},
                    ),
                    _candidate("apu_002", "qualified", 0.80),
                ],
            )
        },
        eligible_task_ids_by_user=qualified_task_ids_by_user(verified),
        eligibility_filter_id="evaluator_pass_true_only_v1",
    )
    selected = pool.retrieve_peers(
        query="query", target_user_id="apu_001", candidate_user_ids=("apu_002",), k=1
    )
    assert [row.memory_id for row in selected] == ["qualified"]
    assert pool.audit[-1]["qualified_candidate_counts_by_source_user"] == {"apu_002": 1}

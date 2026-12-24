from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import integration.freeze as freeze
import integration.runtime_factory as factory
from personsim_eval.models import RoleSettings


class OwnedResource:
    memory_system = "mem0"
    persona_id = "synthetic_target"

    def __init__(self, *, close_error=None) -> None:
        self.close_count = 0
        self.close_error = close_error

    def close(self):
        self.close_count += 1
        if self.close_error is not None:
            raise self.close_error


@pytest.fixture
def construction(monkeypatch, tmp_path: Path):
    adapter = OwnedResource()
    creations = []

    def create(*args, **kwargs):
        creations.append((args, kwargs))
        return adapter

    monkeypatch.setattr(factory, "create_adapter", create)
    monkeypatch.setattr(factory, "build_task_metadata", lambda *_: {
        "synthetic_task": {"task_index": 1, "period_id": "synthetic_period", "period_end": True}
    })
    monkeypatch.setattr(factory, "EmbeddingTranscriptMemoryStore", lambda **_: object())
    monkeypatch.setattr(factory, "NativeLifelineRunner", lambda config, **kwargs: SimpleNamespace(config=config, **kwargs))
    monkeypatch.setattr(factory, "NativeScalingRunner", lambda config, **kwargs: SimpleNamespace(config=config, **kwargs))
    roles = {
        "tested_agent": RoleSettings(role="tested_agent", model="synthetic_model"),
        "evaluator": RoleSettings(role="evaluator", model="synthetic_model"),
    }
    kwargs = {
        "memory_system": "mem0",
        "setting": "lifelong",
        "data_dir": tmp_path / "synthetic_inputs",
        "runtime_output_root": tmp_path / "runtime",
        "native_store_dir": tmp_path / "native",
        "audit_dir": tmp_path / "audit",
        "run_id": "synthetic_run",
        "persona_id": "synthetic_target",
        "task_ids": ("synthetic_task",),
        "api_key": "test-0",
        "client": object(),
        "embedding_client": object(),
        "role_settings": roles,
        "embedding_settings": object(),
    }
    return adapter, creations, kwargs


def test_invalid_runtime_metadata_opens_zero_adapters(monkeypatch, construction) -> None:
    adapter, creations, kwargs = construction
    # Exercise the real metadata builder with constructed, malformed source.
    monkeypatch.setattr(factory, "build_task_metadata", build_task_metadata)
    monkeypatch.setattr(factory, "load_aggregate_runtime", lambda *_: SimpleNamespace(
        _runtime_tasks={("synthetic_target", "synthetic_task"): {"task_index": 1}}
    ))
    with pytest.raises(KeyError):
        factory.build_condition_resources(**kwargs)
    assert creations == []
    assert adapter.close_count == 0


# Keep a reference before the per-test fixture patches the module attribute.
build_task_metadata = factory.build_task_metadata


@pytest.mark.parametrize("stage", [
    "TaskLedger", "DualWriteStore", "OpenAICompatibleClient", "replace",
    "AggregateRunConfig", "NativeLifelineRunner", "ConditionResources",
])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_every_post_adapter_lifelong_failure_closes_once_and_keeps_original(
    monkeypatch, construction, stage, cleanup_fails
) -> None:
    adapter, creations, kwargs = construction
    original = RuntimeError("synthetic construction failure")
    if cleanup_fails:
        adapter.close_error = RuntimeError("synthetic cleanup failure")

    def fail(*args, **kw):
        raise original

    monkeypatch.setattr(factory, stage, fail)
    if stage == "OpenAICompatibleClient":
        kwargs["client"] = None
    if stage == "replace":
        kwargs.update(evaluation_strategy="2plus1", secondary_evaluator_model="synthetic_secondary")
    with pytest.raises(RuntimeError) as captured:
        factory.build_condition_resources(**kwargs)
    assert captured.value is original
    assert len(creations) == 1
    assert adapter.close_count == 1


@pytest.mark.parametrize("stage", [
    "NativeScalingRunConfig", "NativeScalingRunner", "ConditionResources",
])
def test_scaling_construction_failure_closes_adapter_and_pool_despite_cleanup_errors(
    monkeypatch, construction, stage
) -> None:
    adapter, creations, kwargs = construction
    adapter.close_error = RuntimeError("synthetic adapter cleanup failure")
    pool = OwnedResource(close_error=RuntimeError("synthetic pool cleanup failure"))
    monkeypatch.setattr(factory, "open_population_pool", lambda **_: (
        pool, ("synthetic_peer",), "synthetic_source_run"
    ))
    original = ValueError("synthetic scaling construction failure")

    def fail(*args, **kw):
        raise original

    monkeypatch.setattr(factory, stage, fail)
    kwargs.update(setting="scaling", pool_manifest_path=kwargs["data_dir"] / "synthetic_pool.json")
    with pytest.raises(ValueError) as captured:
        factory.build_condition_resources(**kwargs)
    assert captured.value is original
    assert len(creations) == 1
    assert adapter.close_count == pool.close_count == 1


def test_pool_open_failure_closes_target_adapter(monkeypatch, construction) -> None:
    adapter, _, kwargs = construction
    original = ValueError("synthetic invalid frozen pool")

    def fail(**kw):
        raise original

    adapter.close_error = RuntimeError("synthetic cleanup failure")
    monkeypatch.setattr(factory, "open_population_pool", fail)
    kwargs.update(setting="scaling", pool_manifest_path=kwargs["data_dir"] / "synthetic_pool.json")
    with pytest.raises(ValueError) as captured:
        factory.build_condition_resources(**kwargs)
    assert captured.value is original
    assert adapter.close_count == 1


@pytest.mark.parametrize("setting", ["lifelong", "scaling"])
def test_successful_resource_construction_transfers_ownership_without_closing(
    monkeypatch, construction, setting
) -> None:
    adapter, _, kwargs = construction
    pool = OwnedResource()
    if setting == "scaling":
        monkeypatch.setattr(factory, "open_population_pool", lambda **_: (
            pool, ("synthetic_peer",), "synthetic_source_run"
        ))
        kwargs.update(setting=setting, pool_manifest_path=kwargs["data_dir"] / "synthetic_pool.json")
    resources = factory.build_condition_resources(**kwargs)
    assert resources.native_adapter is adapter
    assert resources.peer_pool is (pool if setting == "scaling" else None)
    assert resources.runner.memory_store.native_adapter is adapter
    assert adapter.close_count == pool.close_count == 0


@pytest.mark.parametrize("stage", ["later_shard", "manager", "eligibility"])
def test_pool_construction_failures_close_all_already_opened_shards(
    monkeypatch, tmp_path: Path, stage
) -> None:
    manifest_path = tmp_path / "frozen_population.json"
    manifest = {
        "memory_system": "mem0", "adapter_version": factory.ADAPTER_VERSION,
        **factory.SYSTEM_RELEASES["mem0"],
        "source_run_id": "synthetic_source_run",
        "users": [{"persona_id": persona, "completed_task_count": 50} for persona in (
            "synthetic_target", "synthetic_peer_a", "synthetic_peer_b", "synthetic_peer_c"
        )],
    }
    monkeypatch.setattr(factory, "verify_qualified_population_manifest", lambda *_: {
        "frozen_population_manifest": {"path": str(manifest_path)}
    })
    monkeypatch.setattr(freeze, "verify_population_manifest", lambda *_: manifest)
    monkeypatch.setattr(factory, "qualified_task_ids_by_user", lambda *_: {
        row["persona_id"]: frozenset({"synthetic_task"}) for row in manifest["users"]
    })
    original = RuntimeError("synthetic pool construction failure")
    opened = []

    def create(*args, **kwargs):
        if stage == "later_shard" and len(opened) == 2:
            raise original
        shard = OwnedResource(close_error=RuntimeError("synthetic shard cleanup failure"))
        shard.persona_id = kwargs["persona_id"]
        opened.append(shard)
        return shard

    def fail(*args, **kwargs):
        raise original

    monkeypatch.setattr(factory, "create_adapter", create)
    if stage == "manager":
        monkeypatch.setattr(factory, "PopulationPoolManager", fail)
    if stage == "eligibility":
        monkeypatch.setattr(factory, "qualified_task_ids_by_user", fail)
    with pytest.raises(RuntimeError) as captured:
        factory.open_population_pool(
            pool_manifest_path=tmp_path / "qualified_population.json",
            memory_system="mem0", target_user_id="synthetic_target",
            api_key="test-0", require_user_count=None,
        )
    assert captured.value is original
    assert len(opened) == {"later_shard": 2, "manager": 3, "eligibility": 0}[stage]
    assert all(shard.close_count == 1 for shard in opened)

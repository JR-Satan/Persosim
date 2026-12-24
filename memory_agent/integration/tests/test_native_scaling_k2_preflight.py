from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import integration.runtime_factory as factory
import integration.scaling_preflight as preflight_module
import integration.scripts.prepare_scaling_k2 as prepare_script
import integration.scripts.run_campaign as campaign_script
import integration.scripts.run_condition as condition_script
from integration.native_runner import (
    NativeLifelineRunner,
    NativeScalingRunConfig,
    NativeScalingRunner,
)
from integration.scaling_preflight import (
    NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
    NATIVE_SCALING_PREFLIGHT_STATUS,
    native_scaling_execution_contract,
    scaling_preflight_sha256,
    validate_scaling_preflight,
)
from personsim_eval.aggregate_runner import AggregateLifelineRunner
from personsim_eval.fair_memory_protocol import LONG_TERM_MEMORY_TOKEN_BUDGET
from personsim_eval.models import EmbeddingSettings, RoleSettings


PERSONAS = ("synthetic_target", "synthetic_peer_a", "synthetic_peer_b")


def _qualified(personas: tuple[str, ...] = PERSONAS) -> dict:
    return {
        "memory_system": "mem0",
        "source_run_id": "synthetic_lifelong_source",
        "eligible_task_count": len(personas),
        "source_task_count": len(personas),
        "users": [
            {
                "persona_id": persona_id,
                "source_task_count": 1,
                "eligible_task_count": 1,
                "eligible_task_ids": ["synthetic_task"],
            }
            for persona_id in personas
        ],
    }


def _roles() -> dict[str, RoleSettings]:
    return {
        role: RoleSettings(
            role=role,
            model=f"synthetic-{role}-model",
            base_url=f"https://{role}.invalid/v1",
        )
        for role in ("tested_agent", "user_simulator", "evaluator")
    }


def _embedding() -> EmbeddingSettings:
    return EmbeddingSettings(
        model="synthetic-embedding-model",
        base_url="https://embedding.invalid/v1",
    )


def _write_preflight(
    tmp_path: Path,
    *,
    qualified: dict | None = None,
    roles: dict[str, RoleSettings] | None = None,
) -> tuple[Path, Path]:
    qualified = qualified or _qualified()
    roles = roles or _roles()
    pool_path = tmp_path / "qualified_pool.json"
    pool_path.write_text(json.dumps(qualified), encoding="utf-8")
    preflight = {
        "schema_version": NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        "status": NATIVE_SCALING_PREFLIGHT_STATUS,
        "memory_system": qualified["memory_system"],
        "source_run_id": qualified["source_run_id"],
        "qualified_pool_manifest": {
            "path": str(pool_path.resolve()),
            "sha256": scaling_preflight_sha256(pool_path),
            "eligibility_filter_id": "interaction_success_and_evaluator_pass_true_v1",
            "candidate_provenance_policy_id": "all_source_task_ids_evaluator_pass_true_v1",
            "eligible_task_count": qualified["eligible_task_count"],
        },
        **native_scaling_execution_contract(
            role_settings=roles,
            embedding_settings=_embedding(),
            memory_base_url="https://native-memory.invalid/v1",
            evaluation_strategy="2plus1",
            secondary_evaluator_model="synthetic-secondary-model",
        ),
        "condition": {
            "condition_id": "all_user_k_2",
            "candidate_mode": "all_user",
            "peer_k": 2,
            "target_persona_ids": list(PERSONAS),
            "candidate_user_ids": {
                target: [peer for peer in PERSONAS if peer != target]
                for target in PERSONAS
            },
        },
        "self_memory": {
            "initial_state": "empty per target and condition",
            "writes": "new Scaling on-policy dialogue only",
            "recent_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
            "older_native_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
            "token_budget": 2 * LONG_TERM_MEMORY_TOKEN_BUDGET,
            "budget_scope": "recent transcript plus independent native older-memory pool",
            "must_not_copy_lifelong_native_store": True,
        },
        "peer_memory": {
            "token_budget_per_selected_source_user": LONG_TERM_MEMORY_TOKEN_BUDGET,
            "total_token_budget": 2 * LONG_TERM_MEMORY_TOKEN_BUDGET,
            "packing_strategy": prepare_script.PEER_MEMORY_PACKING_STRATEGY,
            "same_task_id_excluded": prepare_script.SCALING_PEER_SAME_TASK_ID_EXCLUDED,
            "target_task_index_future_filter": False,
            "authority": "non_authoritative_evaluator_qualified_hints_only",
            "policy_id": prepare_script.SCALING_PEER_MEMORY_POLICY_ID,
            "prompt_sha256": prepare_script.SCALING_PEER_MEMORY_PROMPT_SHA256,
            "target_shard_excluded": True,
            "distinct_user_required": True,
            "retrieval_scope": prepare_script.SCALING_PEER_RETRIEVAL_SCOPE,
            "retrieval_schedule_id": prepare_script.SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
            "query_builder_id": prepare_script.SCALING_PEER_QUERY_BUILDER_ID,
            "query_builder_sha256": prepare_script.SCALING_PEER_QUERY_BUILDER_SHA256,
            "stages": ["opening", "clarification", "frozen_reuse"],
        },
    }
    preflight_path = tmp_path / "scaling_preflight.json"
    preflight_path.write_text(json.dumps(preflight), encoding="utf-8")
    return pool_path, preflight_path


class _FakeAdapter:
    memory_system = "mem0"
    persona_id = "synthetic_target"

    def __init__(self) -> None:
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


@pytest.fixture
def native_fakes(monkeypatch, tmp_path: Path):
    qualified = _qualified()
    pool_path, preflight_path = _write_preflight(tmp_path, qualified=qualified)
    adapter = _FakeAdapter()
    adapter_creations = []
    pool_opens = []

    def create_adapter(*args, **kwargs):
        adapter_creations.append((args, kwargs))
        return adapter

    pool = SimpleNamespace(close=lambda: None)

    def open_pool(**kwargs):
        pool_opens.append(kwargs)
        return pool, PERSONAS[1:], qualified["source_run_id"]

    monkeypatch.setattr(factory, "create_adapter", create_adapter)
    monkeypatch.setattr(factory, "open_population_pool", open_pool)
    monkeypatch.setattr(
        factory,
        "build_task_metadata",
        lambda *_: {
            "synthetic_task": {
                "task_index": 1,
                "period_id": "synthetic_period",
                "period_end": True,
            }
        },
    )
    monkeypatch.setattr(factory, "EmbeddingTranscriptMemoryStore", lambda **_: object())
    monkeypatch.setattr(
        factory,
        "NativeScalingRunner",
        lambda config, **kwargs: SimpleNamespace(config=config, **kwargs),
    )
    monkeypatch.setattr(
        preflight_module,
        "verify_qualified_population_manifest",
        lambda path: qualified,
    )
    kwargs = {
        "memory_system": "mem0",
        "setting": "scaling",
        "data_dir": tmp_path / "synthetic_inputs",
        "runtime_output_root": tmp_path / "runtime",
        "native_store_dir": tmp_path / "native",
        "audit_dir": tmp_path / "audit",
        "run_id": "synthetic_scaling",
        "persona_id": PERSONAS[0],
        "task_ids": ("synthetic_task",),
        "api_key": "test-1",
        "client": object(),
        "embedding_client": object(),
        "role_settings": _roles(),
        "embedding_settings": _embedding(),
        "memory_base_url": "https://native-memory.invalid/v1",
        "pool_manifest_path": pool_path,
        "scaling_preflight_path": preflight_path,
        "peer_k": 2,
        "require_complete_pool": False,
        "live": False,
        "evaluation_strategy": "2plus1",
        "secondary_evaluator_model": "synthetic-secondary-model",
    }
    return SimpleNamespace(
        kwargs=kwargs,
        qualified=qualified,
        pool_path=pool_path,
        preflight_path=preflight_path,
        adapter=adapter,
        adapter_creations=adapter_creations,
        pool_opens=pool_opens,
    )


def test_valid_k2_preflight_is_consumed_before_successful_fake_construction(
    native_fakes,
) -> None:
    resources = factory.build_condition_resources(**native_fakes.kwargs)

    config = resources.runner.config
    assert len(native_fakes.adapter_creations) == 1
    assert len(native_fakes.pool_opens) == 1
    assert config.peer_k == 2
    assert config.candidate_user_ids == PERSONAS[1:]
    assert config.scaling_preflight_schema_version == NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION
    assert config.scaling_preflight_sha256 == scaling_preflight_sha256(
        native_fakes.preflight_path
    )


@pytest.mark.parametrize(
    ("section", "field", "invalid"),
    [
        ("self_memory", "token_budget", LONG_TERM_MEMORY_TOKEN_BUDGET),
        ("self_memory", "older_native_token_budget", 1024),
        ("peer_memory", "total_token_budget", LONG_TERM_MEMORY_TOKEN_BUDGET),
        ("peer_memory", "policy_id", "stale-peer-policy"),
    ],
)
def test_k2_rejects_memory_budget_drift_before_backend_creation(
    native_fakes, section, field, invalid,
) -> None:
    document = json.loads(native_fakes.preflight_path.read_text(encoding="utf-8"))
    document[section][field] = invalid
    native_fakes.preflight_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="memory drift|self-memory drift"):
        factory.build_condition_resources(**native_fakes.kwargs)
    assert native_fakes.adapter_creations == []
    assert native_fakes.pool_opens == []


def test_direct_k2_config_requires_a_preflight_identity(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires a validated preflight identity"):
        NativeScalingRunConfig(
            data_dir=tmp_path,
            output_root=tmp_path,
            run_id="unbound_k2",
            persona_id=PERSONAS[0],
            condition_id="all_user_k_2",
            candidate_user_ids=PERSONAS[1:],
            peer_k=2,
        )


def test_k2_missing_preflight_opens_no_native_backend(native_fakes) -> None:
    native_fakes.kwargs["scaling_preflight_path"] = None

    with pytest.raises(ValueError, match="K=2 requires"):
        factory.build_condition_resources(**native_fakes.kwargs)

    assert native_fakes.adapter_creations == []
    assert native_fakes.pool_opens == []


def test_supplied_preflight_rejects_non_k2_execution(native_fakes) -> None:
    native_fakes.kwargs["peer_k"] = 1

    with pytest.raises(ValueError, match="requires peer_k=2"):
        factory.build_condition_resources(**native_fakes.kwargs)

    assert native_fakes.adapter_creations == []


def test_preflight_with_wrong_k_opens_no_native_backend(native_fakes) -> None:
    document = json.loads(native_fakes.preflight_path.read_text(encoding="utf-8"))
    document["condition"]["peer_k"] = 1
    native_fakes.preflight_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly K=2"):
        factory.build_condition_resources(**native_fakes.kwargs)

    assert native_fakes.adapter_creations == []
    assert native_fakes.pool_opens == []


def test_wrong_pool_hash_opens_no_native_backend(native_fakes) -> None:
    native_fakes.pool_path.write_text('{"changed": true}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="qualified-pool SHA256 mismatch"):
        factory.build_condition_resources(**native_fakes.kwargs)

    assert native_fakes.adapter_creations == []
    assert native_fakes.pool_opens == []


@pytest.mark.parametrize(
    "drift",
    [
        "agent_model",
        "simulator_model",
        "secondary_model",
        "evaluation_strategy",
        "agent_route",
        "simulator_route",
        "evaluator_route",
        "native_memory_route",
    ],
)
def test_model_route_and_evaluation_drift_open_no_native_backend(
    native_fakes, drift: str
) -> None:
    roles = native_fakes.kwargs["role_settings"]
    if drift == "agent_model":
        roles["tested_agent"] = replace(roles["tested_agent"], model="drifted-model")
    elif drift == "simulator_model":
        roles["user_simulator"] = replace(roles["user_simulator"], model="drifted-model")
    elif drift == "secondary_model":
        native_fakes.kwargs["secondary_evaluator_model"] = "drifted-secondary-model"
    elif drift == "evaluation_strategy":
        native_fakes.kwargs["evaluation_strategy"] = "single"
    elif drift == "agent_route":
        roles["tested_agent"] = replace(
            roles["tested_agent"], base_url="https://drifted-agent.invalid/v1"
        )
    elif drift == "simulator_route":
        roles["user_simulator"] = replace(
            roles["user_simulator"], base_url="https://drifted-simulator.invalid/v1"
        )
    elif drift == "evaluator_route":
        roles["evaluator"] = replace(
            roles["evaluator"], base_url="https://drifted-evaluator.invalid/v1"
        )
    elif drift == "native_memory_route":
        native_fakes.kwargs["memory_base_url"] = "https://drifted-memory.invalid/v1"

    with pytest.raises(ValueError, match="execution drift"):
        factory.build_condition_resources(**native_fakes.kwargs)

    assert native_fakes.adapter_creations == []
    assert native_fakes.pool_opens == []


def test_candidate_or_target_inventory_drift_opens_no_native_backend(native_fakes) -> None:
    document = json.loads(native_fakes.preflight_path.read_text(encoding="utf-8"))
    document["condition"]["candidate_user_ids"][PERSONAS[0]] = [
        PERSONAS[0],
        PERSONAS[1],
    ]
    native_fakes.preflight_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="distinct non-target"):
        factory.build_condition_resources(**native_fakes.kwargs)

    assert native_fakes.adapter_creations == []
    assert native_fakes.pool_opens == []


def test_k1_synthetic_smoke_still_needs_no_formal_preflight(native_fakes) -> None:
    native_fakes.kwargs.update(peer_k=1, scaling_preflight_path=None)

    resources = factory.build_condition_resources(**native_fakes.kwargs)

    assert resources.runner.config.peer_k == 1
    assert resources.runner.config.scaling_preflight_sha256 is None
    assert len(native_fakes.adapter_creations) == 1


def test_native_run_config_binds_preflight_digest_and_resume_rejects_drift(
    monkeypatch, tmp_path: Path
) -> None:
    private_path = tmp_path / "private" / "scaling_preflight.json"
    config = NativeScalingRunConfig(
        data_dir=tmp_path / "data",
        output_root=tmp_path / "output",
        run_id="synthetic_scaling",
        persona_id=PERSONAS[0],
        task_ids=("synthetic_task",),
        condition_id="synthetic_all_user_k2",
        candidate_user_ids=PERSONAS[1:],
        peer_k=2,
        scaling_preflight_schema_version=NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        scaling_preflight_sha256="sha256:" + "a" * 64,
    )
    runner = object.__new__(NativeScalingRunner)
    runner.config = config
    runner.native_adapter = SimpleNamespace(memory_system="mem0")
    runner.embedding_settings = _embedding()
    monkeypatch.setattr(
        AggregateLifelineRunner,
        "_run_config_record",
        lambda self, selected: {"schema_version": "personsim_run_config_v2"},
    )

    record = runner._run_config_record([])

    assert record["scaling_preflight_schema_version"] == NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION
    assert record["scaling_preflight_sha256"] == "sha256:" + "a" * 64
    assert record["embedding_model"] == "synthetic-embedding-model"
    assert str(private_path) not in json.dumps(record)
    assert record["recent_memory_token_budget"] == LONG_TERM_MEMORY_TOKEN_BUDGET
    assert record["older_memory_token_budget"] == LONG_TERM_MEMORY_TOKEN_BUDGET
    assert record["memory_token_budget"] == 2 * LONG_TERM_MEMORY_TOKEN_BUDGET
    changed = {**record, "scaling_preflight_sha256": "sha256:" + "b" * 64}
    with pytest.raises(ValueError, match="scaling_preflight_sha256"):
        NativeLifelineRunner._validate_resume_config(existing=record, current=changed)


def test_native_clis_reject_k2_before_loading_private_configuration(tmp_path: Path) -> None:
    common = [
        "--system", "mem0",
        "--setting", "scaling",
        "--data-dir", str(tmp_path / "absent_data"),
        "--output-root", str(tmp_path / "output"),
        "--run-id", "synthetic_scaling",
        "--pool-manifest", str(tmp_path / "absent_pool.json"),
        "--peer-k", "2",
    ]
    with pytest.raises(ValueError, match="--scaling-preflight"):
        condition_script.main(common + ["--persona-id", PERSONAS[0]])
    with pytest.raises(ValueError, match="--scaling-preflight"):
        campaign_script.main(common)

    parsed = condition_script._parser().parse_args(
        common + [
            "--persona-id", PERSONAS[0],
            "--scaling-preflight", str(tmp_path / "preflight.json"),
        ]
    )
    assert parsed.scaling_preflight == tmp_path / "preflight.json"


def test_native_clis_pass_preflight_without_publishing_its_path(
    monkeypatch, native_fakes, tmp_path: Path
) -> None:
    routing = SimpleNamespace(
        memory_api_key="test-1",
        role_settings=_roles(),
        embedding_settings=_embedding(),
        memory_base_url="https://native-memory.invalid/v1",
        audit_record=lambda: {"schema_version": "synthetic_routing"},
    )
    condition_calls = []

    def condition_build(**kwargs):
        condition_calls.append(kwargs)
        return SimpleNamespace(run=lambda: {"status": "complete"})

    monkeypatch.setattr(condition_script, "load_api_routing", lambda *args, **kwargs: routing)
    monkeypatch.setattr(
        condition_script,
        "build_task_metadata",
        lambda *_: {"synthetic_task": {"task_index": 1}},
    )
    monkeypatch.setattr(condition_script, "build_condition_resources", condition_build)
    common = [
        "--system", "mem0",
        "--setting", "scaling",
        "--data-dir", str(tmp_path / "synthetic_data"),
        "--run-id", "synthetic_scaling",
        "--pool-manifest", str(native_fakes.pool_path),
        "--scaling-preflight", str(native_fakes.preflight_path),
        "--peer-k", "2",
        "--task-limit", "1",
    ]
    assert condition_script.main(common + [
        "--output-root", str(tmp_path / "condition_output"),
        "--persona-id", PERSONAS[0],
    ]) == 0
    assert condition_calls[0]["scaling_preflight_path"] == native_fakes.preflight_path

    campaign_calls = []
    routing_calls = []

    def campaign_build(**kwargs):
        campaign_calls.append(kwargs)
        return SimpleNamespace(run=lambda: {"status": "complete"})

    def campaign_routing(*args, **kwargs):
        routing_calls.append(kwargs)
        return routing

    monkeypatch.setattr(
        campaign_script,
        "load_aggregate_runtime",
        lambda *_: SimpleNamespace(persona_ids=PERSONAS[:1]),
    )
    monkeypatch.setattr(
        campaign_script,
        "build_task_metadata",
        lambda *_: {"synthetic_task": {"task_index": 1}},
    )
    monkeypatch.setattr(campaign_script, "load_api_routing", campaign_routing)
    monkeypatch.setattr(campaign_script, "build_condition_resources", campaign_build)
    campaign_root = tmp_path / "campaign_output"
    assert campaign_script.main(common + [
        "--output-root", str(campaign_root),
        "--user-simulator-model", "explicit-simulator-model",
    ]) == 0
    assert campaign_calls[0]["scaling_preflight_path"] == native_fakes.preflight_path
    assert routing_calls[0]["user_simulator_model"] == "explicit-simulator-model"
    manifest_path = (
        campaign_root / "mem0" / "scaling" / "synthetic_scaling" / "campaign_manifest.json"
    )
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    assert manifest["scaling_preflight_sha256"] == scaling_preflight_sha256(
        native_fakes.preflight_path
    )
    assert str(native_fakes.preflight_path) not in manifest_text


def _api_config(path: Path) -> None:
    path.write_text(
        """
[chatanywhere_pool]
base_url = https://private-agent.invalid/internal/v1
key_01 = test-2

[deepseek]
base_url = https://private-evaluator.invalid/internal/v1
api_key = test-2

[user_simulator]
base_url = https://private-simulator.invalid/internal/v1
api_key = test-2

[memory_agent]
base_url = https://private-memory.invalid/internal/v1
api_key = test-2

[embedding]
base_url = https://private-embedding.invalid/internal/v1
api_key = test-2
model = fixture-embedding-model
""".strip() + "\n",
        encoding="utf-8",
    )


def test_prepare_k2_uses_explicit_routing_and_hides_credentials_and_routes(
    monkeypatch, tmp_path: Path
) -> None:
    personas = tuple(f"synthetic_user_{index:02d}" for index in range(20))
    qualified = _qualified(personas)
    for row in qualified["users"]:
        row["source_task_count"] = 50
    qualified["source_task_count"] = 1000
    pool_path = tmp_path / "qualified_pool.json"
    pool_path.write_text(json.dumps(qualified), encoding="utf-8")
    api_config = tmp_path / "api.md"
    _api_config(api_config)
    monkeypatch.setattr(
        prepare_script, "verify_qualified_population_manifest", lambda path: qualified
    )
    output = tmp_path / "preflight.json"

    assert prepare_script.main([
        "--qualified-pool-manifest", str(pool_path),
        "--output", str(output),
        "--api-config", str(api_config),
        "--agent-model", "explicit-agent-model",
        "--user-simulator-model", "explicit-simulator-model",
        "--evaluator-model", "explicit-evaluator-model",
        "--secondary-evaluator-model", "explicit-secondary-model",
        "--evaluation-strategy", "2plus1",
    ]) == 0

    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["models"]["tested_agent"] == "explicit-agent-model"
    assert document["models"]["user_simulator"] == "explicit-simulator-model"
    assert document["models"]["evaluator"] == "explicit-evaluator-model"
    assert document["models"]["evaluator_secondary"] == "explicit-secondary-model"
    assert document["evaluation_strategy"] == "2plus1"
    assert document["planned_task_runs"] == 1000
    assert document["self_memory"]["recent_token_budget"] == 2048
    assert document["self_memory"]["older_native_token_budget"] == 2048
    assert document["self_memory"]["token_budget"] == 4096
    assert len(document["condition"]["candidate_user_ids"][personas[0]]) == 19
    assert all(
        value is None or value.startswith("route-sha256:")
        for value in document["route_fingerprints"].values()
    )
    serialized = json.dumps(document)
    assert "test-2" not in serialized
    assert "private-agent.invalid" not in serialized
    assert "/internal/v1" not in serialized

    from integration.api_routing import load_api_routing

    routing = load_api_routing(
        api_config,
        relay_slot=1,
        agent_model="explicit-agent-model",
        user_simulator_model="explicit-simulator-model",
        evaluator_model="explicit-evaluator-model",
    )
    monkeypatch.setattr(
        preflight_module, "verify_qualified_population_manifest", lambda path: qualified
    )
    binding = validate_scaling_preflight(
        scaling_preflight_path=output,
        pool_manifest_path=pool_path,
        memory_system="mem0",
        target_user_id=personas[0],
        peer_k=2,
        role_settings=routing.role_settings,
        embedding_settings=routing.embedding_settings,
        memory_base_url=routing.memory_base_url,
        evaluation_strategy="2plus1",
        secondary_evaluator_model="explicit-secondary-model",
    )
    assert binding.candidate_user_ids == personas[1:]
    assert binding.sha256 == scaling_preflight_sha256(output)

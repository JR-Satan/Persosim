from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from personsim_eval.aggregate_runner import AggregateLifelineRunner
from personsim_eval.models import EmbeddingSettings, RoleSettings
from personsim_eval.posthoc import (
    _NATIVE_EVALUATION_POLICIES,
    _validate_native_k2_routes,
    native_k2_judging_binding,
)
from integration.freeze import freeze_store, write_population_manifest
from integration.native_runner import NativeScalingRunConfig, NativeScalingRunner
from integration.qualification import build_qualified_population_manifest
from integration.scaling_preflight import (
    NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
    NATIVE_SCALING_PREFLIGHT_STATUS,
    canonical_route_fingerprint,
    native_scaling_execution_contract,
    scaling_preflight_sha256,
)
from integration.scripts import run_campaign, run_parallel_lifelong, summarize_scaling_run
from integration.tests.native_source_fixtures import write_source_runtime


RUN_ID = "synthetic-native-k2"
PERSONA = "synthetic_user"
PREFLIGHT_SHA256 = "sha256:" + "a" * 64
EVALUATOR_URL = "https://evaluator.invalid/v1"


def _roles() -> dict[str, RoleSettings]:
    return {
        role: RoleSettings(
            role=role,
            model=f"synthetic-{role}-model",
            base_url=f"https://{role}.invalid/v1",
        )
        for role in ("tested_agent", "user_simulator", "evaluator")
    }


def _config(
    run_id: str = RUN_ID,
    persona_id: str = PERSONA,
    system: str = "mem0",
    *,
    preflight_sha256: str = PREFLIGHT_SHA256,
    candidate_user_ids: tuple[str, ...] = ("synthetic_peer_a", "synthetic_peer_b"),
) -> dict:
    execution = native_scaling_execution_contract(
        role_settings=_roles(),
        embedding_settings=EmbeddingSettings(
            model="synthetic-embedding",
            base_url="https://embedding.invalid/v1",
        ),
        memory_base_url="https://native-memory.invalid/v1",
        evaluation_strategy="single",
        secondary_evaluator_model=None,
    )
    return {
        "schema_version": "personsim_run_config_v2",
        "run_id": run_id,
        "setting": "scaling",
        "persona_id": persona_id,
        "memory_system": system,
        "native_protocol": "memory_vs_naiverag_fair_v3",
        "task_ids": ["task_001"],
        "condition_id": "synthetic_all_user_k2",
        "candidate_user_ids": list(candidate_user_ids),
        "peer_k": 2,
        "scaling_preflight_schema_version": NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        "scaling_preflight_sha256": preflight_sha256,
        "evaluation_deferred": True,
        "evaluation_strategy": execution["evaluation_strategy"],
        "models": {
            role: execution["models"][role]
            for role in ("tested_agent", "user_simulator", "evaluator")
        },
        "evaluator_secondary_model": execution["models"]["evaluator_secondary"],
        "embedding_model": execution["models"]["embedding"],
        "route_fingerprints": execution["route_fingerprints"],
        "evaluation_policy": _NATIVE_EVALUATION_POLICIES["single"],
        "evaluator_route_fingerprints": {
            "evaluator": execution["route_fingerprints"]["evaluator"],
            "evaluator_secondary": None,
        },
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_preflight_bundle(
    tmp_path: Path,
    system: str,
    *,
    personas: tuple[str, ...] = (PERSONA, "synthetic_peer_a", "synthetic_peer_b"),
) -> tuple[Path, Path]:
    """Create a real qualified pool and matching native preflight for a system."""
    source_pool = tmp_path / "source_pool" / system
    source_runs = tmp_path / "source_runs" / system
    for persona_id in personas:
        source_native = tmp_path / "source_native" / system / persona_id
        source_native.mkdir(parents=True)
        (source_native / "store.bin").write_bytes(f"synthetic:{system}:{persona_id}".encode())
        freeze_store(
            source_dir=source_native,
            frozen_dir=source_pool / "users" / persona_id,
            memory_system=system,
            persona_id=persona_id,
            source_run_id="synthetic_lifelong_source",
            completed_task_count=1,
        )
        runtime = source_runs / "users" / persona_id / "runtime" / "synthetic_lifelong_source"
        write_source_runtime(
            runtime,
            persona_id=persona_id,
            run_id="synthetic_lifelong_source",
            verdicts={"task_001": [True]},
        )
    write_population_manifest(
        pool_root=source_pool,
        memory_system=system,
        source_run_id="synthetic_lifelong_source",
        expected_user_ids=personas,
        vendor_version="synthetic",
        adapter_version="synthetic",
        llm_model="synthetic",
        embedding_model="synthetic",
    )
    qualified_path = source_pool / "qualified_population_manifest.json"
    qualified = build_qualified_population_manifest(
        frozen_population_manifest_path=source_pool / "population_manifest.json",
        lifelong_run_root=source_runs,
        output_path=qualified_path,
        required_task_count=1,
    )
    execution = native_scaling_execution_contract(
        role_settings=_roles(),
        embedding_settings=EmbeddingSettings(
            model="synthetic-embedding",
            base_url="https://embedding.invalid/v1",
        ),
        memory_base_url="https://native-memory.invalid/v1",
        evaluation_strategy="single",
        secondary_evaluator_model=None,
    )
    from integration.scripts import prepare_scaling_k2 as prepare_script

    preflight = {
        "schema_version": NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        "status": NATIVE_SCALING_PREFLIGHT_STATUS,
        "memory_system": system,
        "source_run_id": qualified["source_run_id"],
        "qualified_pool_manifest": {
            "path": str(qualified_path.resolve()),
            "sha256": scaling_preflight_sha256(qualified_path),
            "eligibility_filter_id": "interaction_success_and_evaluator_pass_true_v1",
            "candidate_provenance_policy_id": "all_source_task_ids_evaluator_pass_true_v1",
            "eligible_task_count": qualified["eligible_task_count"],
        },
        **execution,
        "condition": {
            "condition_id": "all_user_k_2",
            "candidate_mode": "all_user",
            "peer_k": 2,
            "target_persona_ids": list(personas),
            "candidate_user_ids": {
                target: [peer for peer in personas if peer != target]
                for target in personas
            },
        },
        "self_memory": {
            "initial_state": "empty per target and condition",
            "writes": "new Scaling on-policy dialogue only",
            "recent_token_budget": 2048,
            "older_native_token_budget": 2048,
            "token_budget": 4096,
            "budget_scope": "recent transcript plus independent native older-memory pool",
            "must_not_copy_lifelong_native_store": True,
        },
        "peer_memory": {
            "token_budget_per_selected_source_user": 2048,
            "total_token_budget": 4096,
            "packing_strategy": prepare_script.PEER_MEMORY_PACKING_STRATEGY,
            "same_task_id_excluded": True,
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
    preflight_path = tmp_path / system / "scaling_preflight.json"
    preflight_path.parent.mkdir(parents=True, exist_ok=True)
    preflight_path.write_text(json.dumps(preflight, sort_keys=True), encoding="utf-8")
    return qualified_path, preflight_path


def _write_valid_user(
    output_root: Path,
    system: str,
    *,
    unresolved: bool = False,
    preflight_path: Path | None = None,
    pool_path: Path | None = None,
) -> dict:
    if preflight_path is not None:
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        preflight_sha = scaling_preflight_sha256(preflight_path)
        candidates = tuple(
            preflight["condition"]["candidate_user_ids"][PERSONA]
        )
    else:
        preflight_sha = PREFLIGHT_SHA256
        candidates = ("synthetic_peer_a", "synthetic_peer_b")
    config = _config(
        system=system,
        preflight_sha256=preflight_sha,
        candidate_user_ids=candidates,
    )
    runtime = output_root / system / "scaling" / RUN_ID / "users" / PERSONA / "runtime" / RUN_ID
    runtime.mkdir(parents=True)
    _write_json(runtime / "run_config.json", config)
    frozen = {
        "persona_id": PERSONA,
        "task_id": "task_001",
        "task_index": 1,
        "current_transcript": [{"role": "user", "content": "synthetic request"}],
        "checks": [],
        "retrieval_diagnostics": {"memory_checks": {}},
    }
    input_hash = AggregateLifelineRunner._json_sha256(frozen)
    _write_jsonl(runtime / "evaluation_inputs.jsonl", [{
        "schema_version": "personsim_frozen_evaluator_input_v1",
        "run_id": RUN_ID,
        "task_key": {"persona_id": PERSONA, "task_id": "task_001"},
        "task_index": 1,
        "evaluator_input": frozen,
        "evaluator_input_sha256": input_hash,
    }])
    _write_jsonl(runtime / "interaction_results.jsonl", [{
        "schema_version": "personsim_task_run_v1",
        "run_id": RUN_ID,
        "task_key": {"persona_id": PERSONA, "task_id": "task_001"},
        "task_index": 1,
        "interaction_success": True,
        "transcript": frozen["current_transcript"],
    }])
    judging = {
        "schema_version": "personsim_posthoc_judging_v1",
        "strategy": "single",
        "primary": {"model": config["models"]["evaluator"]},
        "secondary": None,
    }
    judging.update(native_k2_judging_binding(config, strategy="single"))
    judging_hash = AggregateLifelineRunner._json_sha256(judging)
    evaluations = []
    for pass_value in (False, None if unresolved else True):
        evaluations.append({
            "schema_version": "personsim_async_evaluation_v1",
            "run_id": RUN_ID,
            "task_key": {"persona_id": PERSONA, "task_id": "task_001"},
            "task_index": 1,
            "evaluator_input_sha256": input_hash,
            "posthoc_judging": judging,
            "posthoc_judging_sha256": judging_hash,
            "evaluation": {"pass": pass_value, "failures": {}},
            "evaluation_voting": None,
        })
    _write_jsonl(runtime / "evaluation_results.jsonl", evaluations)
    latest = evaluations[-1]
    _write_jsonl(runtime / "task_results.jsonl", [{
        "schema_version": "personsim_task_run_v1",
        "run_id": RUN_ID,
        "task_key": {"persona_id": PERSONA, "task_id": "task_001"},
        "task_index": 1,
        "interaction_success": True,
        "evaluation": latest["evaluation"],
        "evaluation_voting": None,
    }])
    _write_json(runtime / "posthoc_summary.json", {
        "schema_version": "personsim_lifelong_summary_v1",
        "run_id": RUN_ID,
        "persona_id": PERSONA,
        "setting": "scaling",
        "status": "complete",
        "selected_task_count": 1,
        "completed_task_count": 1,
        "interaction_completed_task_count": 1,
        "evaluated_task_count": 1,
        "degraded_task_count": 0,
        "evaluation_deferred": False,
        "unresolved_tasks": 0,
        "failed_task_ids": [],
        "missing_input_task_ids": [],
        "missing_interaction_task_ids": [],
        "posthoc_judging": judging,
        "posthoc_judging_sha256": judging_hash,
    })
    return {
        "runtime": runtime,
        "preflight_path": preflight_path,
        "pool_path": pool_path,
    }


def test_direct_k2_rejects_metadata_only_preflight_identity(tmp_path: Path) -> None:
    config = _config()
    run_config = NativeScalingRunConfig(
        data_dir=tmp_path,
        output_root=tmp_path,
        run_id=RUN_ID,
        persona_id=PERSONA,
        task_ids=("task_001",),
        condition_id="all_user_k_2",
        candidate_user_ids=("synthetic_a", "synthetic_b"),
        peer_k=2,
        scaling_preflight_schema_version=NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        scaling_preflight_sha256=PREFLIGHT_SHA256,
        evaluation_strategy="single",
    )
    adapter = SimpleNamespace(
        memory_system="mem0", persona_id=PERSONA,
        base_url="https://native-memory.invalid/v1", close_count=0,
    )
    adapter.close = lambda: setattr(adapter, "close_count", adapter.close_count + 1)
    pool = SimpleNamespace(memory_system="mem0", close_count=0)
    pool.close = lambda: setattr(pool, "close_count", pool.close_count + 1)
    with pytest.raises(ValueError, match="ValidatedScalingPreflight"):
        NativeScalingRunner(
            run_config,
            peer_pool=pool,
            client=object(),
            role_settings=_roles(),
            embedding_settings=EmbeddingSettings(model="synthetic-embedding"),
            memory_store=SimpleNamespace(native_adapter=adapter),
        )
    assert adapter.close_count == 1
    assert pool.close_count == 1


def test_completed_campaign_user_cannot_downgrade_k_or_preflight(tmp_path: Path) -> None:
    user_root = tmp_path / "user"
    runtime = user_root / "runtime" / RUN_ID
    config = _config()
    config.update({
        "recent_memory_token_budget": run_campaign.NATIVE_RECENT_MEMORY_TOKEN_BUDGET,
        "older_memory_token_budget": run_campaign.NATIVE_OLDER_MEMORY_TOKEN_BUDGET,
        "memory_token_budget": run_campaign.NATIVE_MEMORY_TOKEN_BUDGET,
        "memory_budget_scope": run_campaign.NATIVE_MEMORY_BUDGET_SCOPE,
    })
    _write_json(runtime / "run_config.json", config)

    with pytest.raises(ValueError, match="peer_k|scaling_preflight"):
        run_campaign._verify_completed_user_run_config(
            user_root,
            run_id=RUN_ID,
            setting="scaling",
            peer_k=1,
            scaling_preflight_schema_version=None,
            scaling_preflight_sha256=None,
        )


def test_native_k2_posthoc_rejects_evaluator_route_drift() -> None:
    config = _config()
    primary = RoleSettings(
        role="evaluator", model="synthetic-evaluator-model",
        base_url="https://wrong-route.invalid/v1",
    )
    with pytest.raises(ValueError, match="evaluator route drift"):
        _validate_native_k2_routes(
            config,
            primary=primary,
            secondary=None,
            strategy="single",
        )


def test_parallel_launcher_requires_k2_preflights_and_forbids_k1_preflight(tmp_path: Path) -> None:
    preflight = tmp_path / "preflight.json"
    _write_json(preflight, {
        "schema_version": NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        "status": NATIVE_SCALING_PREFLIGHT_STATUS,
        "memory_system": "mem0",
        "condition": {"peer_k": 2, "candidate_mode": "all_user"},
    })
    parsed = run_parallel_lifelong._scaling_preflights(
        [f"mem0={preflight}"], systems=["mem0"], setting="scaling", peer_k=2,
    )
    assert parsed["mem0"]["sha256"].startswith("sha256:")
    with pytest.raises(ValueError, match="requires one --scaling-preflight"):
        run_parallel_lifelong._scaling_preflights(
            [], systems=["mem0"], setting="scaling", peer_k=2,
        )
    with pytest.raises(ValueError, match="forbidden"):
        run_parallel_lifelong._scaling_preflights(
            [f"mem0={preflight}"], systems=["mem0"], setting="scaling", peer_k=1,
        )


def test_native_summary_accepts_deferred_retry_history(tmp_path: Path) -> None:
    preflights = {}
    pools = {}
    for system in summarize_scaling_run.SYSTEMS:
        pool, preflight = _write_preflight_bundle(tmp_path, system)
        _write_valid_user(
            tmp_path,
            system,
            preflight_path=preflight,
            pool_path=pool,
        )
        preflights[system] = preflight
        pools[system] = pool

    summary = summarize_scaling_run.summarize_run(
        output_root=tmp_path,
        run_id=RUN_ID,
        scaling_preflights=preflights,
        pool_manifests=pools,
    )
    assert set(summary) == set(summarize_scaling_run.SYSTEMS)
    for row in summary.values():
        assert row["completed_users"] == row["expected_user_count"] == 1
        assert row["task_count"] == row["evaluated_task_count"] == 1
        assert row["pass_rate"] == 1.0
        assert row["interaction_success_rate"] == 1.0


def test_native_summary_rejects_unresolved_latest_verdict(tmp_path: Path) -> None:
    pool, preflight = _write_preflight_bundle(tmp_path, "mem0")
    context = _write_valid_user(
        tmp_path,
        "mem0",
        unresolved=True,
        preflight_path=preflight,
        pool_path=pool,
    )

    with pytest.raises(ValueError, match="current, resolved, bound verdict"):
        summarize_scaling_run._validate_user(
            runtime=context["runtime"],
            system="mem0",
            run_id=RUN_ID,
            persona_id=PERSONA,
            scaling_preflight_path=preflight,
            pool_manifest_path=pool,
        )


def test_native_summary_rejects_smoke_k1(tmp_path: Path) -> None:
    pool, preflight = _write_preflight_bundle(tmp_path, "mem0")
    context = _write_valid_user(
        tmp_path,
        "mem0",
        preflight_path=preflight,
        pool_path=pool,
    )
    config_path = context["runtime"] / "run_config.json"
    config = json.loads(config_path.read_text())
    config["peer_k"] = 1
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="refuses smoke"):
        summarize_scaling_run._validate_user(
            runtime=config_path.parent,
            system="mem0",
            run_id=RUN_ID,
            persona_id=PERSONA,
            scaling_preflight_path=preflight,
            pool_manifest_path=pool,
        )


def test_native_posthoc_rejects_forged_preflight_digest_without_history(tmp_path: Path, monkeypatch) -> None:
    from personsim_eval import posthoc

    pool, preflight = _write_preflight_bundle(tmp_path, "mem0")
    context = _write_valid_user(
        tmp_path,
        "mem0",
        preflight_path=preflight,
        pool_path=pool,
    )
    runtime = context["runtime"]
    config_path = runtime / "run_config.json"
    config = json.loads(config_path.read_text())
    config["scaling_preflight_sha256"] = "sha256:" + "b" * 64
    config_path.write_text(json.dumps(config), encoding="utf-8")
    (runtime / "evaluation_results.jsonl").unlink()
    (runtime / "posthoc_summary.json").unlink()
    def forbidden(**kwargs):
        pytest.fail("forged native preflight must be rejected before constructing a judge")
    monkeypatch.setattr(posthoc, "OpenAICompatibleClient", forbidden)
    with pytest.raises(ValueError, match="preflight SHA256 mismatch"):
        posthoc.evaluate_persona(
            persona_dir=runtime,
            api_config=runtime / "nonexistent-api-config.md",
            concurrency=1,
            max_rounds=1,
            offline=True,
            scaling_preflight_path=preflight,
            pool_manifest_path=pool,
        )
    assert not (runtime / "posthoc_summary.json").exists()


def test_native_posthoc_requires_explicit_preflight_and_pool(tmp_path: Path) -> None:
    from personsim_eval import posthoc

    pool, preflight = _write_preflight_bundle(tmp_path, "mem0")
    context = _write_valid_user(
        tmp_path,
        "mem0",
        preflight_path=preflight,
        pool_path=pool,
    )
    with pytest.raises(ValueError, match="requires --scaling-preflight and --pool-manifest"):
        posthoc.evaluate_persona(
            persona_dir=context["runtime"],
            api_config=context["runtime"] / "nonexistent-api-config.md",
            concurrency=1,
            max_rounds=1,
            offline=True,
        )


def test_native_summary_rejects_forged_preflight_digest(tmp_path: Path) -> None:
    pool, preflight = _write_preflight_bundle(tmp_path, "mem0")
    context = _write_valid_user(
        tmp_path,
        "mem0",
        preflight_path=preflight,
        pool_path=pool,
    )
    config_path = context["runtime"] / "run_config.json"
    config = json.loads(config_path.read_text())
    config["scaling_preflight_sha256"] = "sha256:" + "c" * 64
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="preflight SHA256 mismatch"):
        summarize_scaling_run._validate_user(
            runtime=context["runtime"],
            system="mem0",
            run_id=RUN_ID,
            persona_id=PERSONA,
            scaling_preflight_path=preflight,
            pool_manifest_path=pool,
        )


def test_native_posthoc_accepts_valid_preflight_and_rebuilds_summary(tmp_path: Path, monkeypatch) -> None:
    from personsim_eval import posthoc

    pool, preflight = _write_preflight_bundle(tmp_path, "mem0")
    context = _write_valid_user(
        tmp_path,
        "mem0",
        preflight_path=preflight,
        pool_path=pool,
    )
    runtime = context["runtime"]
    (runtime / "evaluation_results.jsonl").unlink()
    (runtime / "posthoc_summary.json").unlink()
    approved = RoleSettings(
        role="evaluator",
        model="synthetic-evaluator-model",
        base_url="https://evaluator.invalid/v1",
    )
    monkeypatch.setattr(posthoc, "_evaluator_roles", lambda **kwargs: (approved, None))
    first = posthoc.evaluate_persona(
        persona_dir=runtime,
        api_config=runtime / "nonexistent-api-config.md",
        concurrency=1,
        max_rounds=1,
        offline=True,
        scaling_preflight_path=preflight,
        pool_manifest_path=pool,
    )
    assert first["status"] == "complete"
    summary_path = runtime / "posthoc_summary.json"
    stale = json.loads(summary_path.read_text(encoding="utf-8"))
    stale["run_id"] = "wrong-run"
    stale["evaluated_task_count"] = 0
    summary_path.write_text(json.dumps(stale), encoding="utf-8")
    def forbidden(**kwargs):
        pytest.fail("valid cached native post-hoc must not construct a judge")
    monkeypatch.setattr(posthoc, "OpenAICompatibleClient", forbidden)

    result = posthoc.evaluate_persona(
        persona_dir=runtime,
        api_config=runtime / "nonexistent-api-config.md",
        concurrency=1,
        max_rounds=1,
        offline=True,
        scaling_preflight_path=preflight,
        pool_manifest_path=pool,
    )

    assert result["status"] == "complete"
    assert result["skipped_complete"] is True
    assert result["evaluator_calls"] == 0
    repaired = json.loads(summary_path.read_text(encoding="utf-8"))
    assert repaired["run_id"] == RUN_ID
    assert repaired["evaluated_task_count"] == 1
    assert repaired["unresolved_tasks"] == 0
    assert repaired["posthoc_judging"]["native_scaling_preflight_sha256"] == scaling_preflight_sha256(preflight)


def test_native_posthoc_rejects_pool_drift_with_valid_preflight(tmp_path: Path) -> None:
    from personsim_eval import posthoc

    pool, preflight = _write_preflight_bundle(tmp_path, "mem0")
    context = _write_valid_user(
        tmp_path,
        "mem0",
        preflight_path=preflight,
        pool_path=pool,
    )
    pool.write_text(pool.read_text(encoding="utf-8") + " ", encoding="utf-8")

    with pytest.raises(ValueError, match="qualified-pool SHA256 mismatch"):
        posthoc.evaluate_persona(
            persona_dir=context["runtime"],
            api_config=context["runtime"] / "nonexistent-api-config.md",
            concurrency=1,
            max_rounds=1,
            offline=True,
            scaling_preflight_path=preflight,
            pool_manifest_path=pool,
        )

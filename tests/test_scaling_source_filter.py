from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from personsim_eval.models import EmbeddingSettings, RoleSettings
from personsim_eval.population_experience import (
    ELIGIBILITY_FILTER,
    UNFILTERED_FILTER,
    build_evaluator_pass_source,
    build_scaling_source,
)
from personsim_eval.runtime_memory import render_source_turns
from personsim_eval.runtime_prompts import scaling_peer_policy_for_filter
from personsim_eval.scaling_runtime import (
    ScalingLifelineRunner,
    ScalingPeerMemoryIndex,
    ScalingRunConfig,
)
from personsim_eval.scaling_preflight import build_scaling_preflight


FAMILIES = ("cap", "pbg", "apu", "sed", "gds")
PERSONAS = tuple(f"{family}_{index:03d}" for family in FAMILIES for index in range(1, 5))
TASKS = tuple(f"task_{index:03d}" for index in range(1, 51))


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _json_digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _current_judging(config: dict) -> dict:
    return {
        "schema_version": "personsim_posthoc_judging_v1",
        "strategy": "2plus1",
        "primary": {"model": config["models"]["evaluator"]},
        "secondary": {"model": config["evaluator_secondary_model"]},
        "offline": True,
        "seed": 0,
    }


def _write_current_judgments(
    persona_dir: Path,
    *,
    config: dict,
    run_summary: dict,
    task_rows: list[dict],
) -> None:
    judging = _current_judging(config)
    judging_hash = _json_digest(judging)
    inputs = []
    evaluations = []
    for row in task_rows:
        task_id = row["task_key"]["task_id"]
        frozen = {
            "persona_id": persona_dir.name,
            "task_id": task_id,
            "task_index": row["task_index"],
            "synthetic_frozen_input": True,
        }
        input_hash = _json_digest(frozen)
        inputs.append({
            "schema_version": "personsim_frozen_evaluator_input_v1",
            "run_id": config["run_id"],
            "task_key": row["task_key"],
            "task_index": row["task_index"],
            "evaluator_input": frozen,
            "evaluator_input_sha256": input_hash,
        })
        evaluations.append({
            "schema_version": "personsim_async_evaluation_v1",
            "run_id": config["run_id"],
            "task_key": row["task_key"],
            "task_index": row["task_index"],
            "evaluator_input_sha256": input_hash,
            "posthoc_judging": judging,
            "posthoc_judging_sha256": judging_hash,
            "evaluation": row["evaluation"],
            "evaluation_voting": row["evaluation_voting"],
        })
    _write_jsonl(persona_dir / "evaluation_inputs.jsonl", inputs)
    _write_jsonl(persona_dir / "evaluation_results.jsonl", evaluations)
    _write_json(
        persona_dir / "posthoc_summary.json",
        {
            **run_summary,
            "status": "complete",
            "evaluation_deferred": False,
            "evaluated_task_count": 50,
            "evaluator_pass_rate": sum(row["evaluation"]["pass"] is True for row in task_rows) / len(task_rows),
            "unresolved_tasks": 0,
            "failed_task_ids": [],
            "missing_input_task_ids": [],
            "missing_interaction_task_ids": [],
            "posthoc_judging": judging,
            "posthoc_judging_sha256": judging_hash,
        },
    )


def _make_source(root: Path, *, with_posthoc: bool = True) -> tuple[Path, Path]:
    phase = root / "lifelong"
    source = phase / "models" / "fixture"
    source.mkdir(parents=True)
    protocol = {
        "user_simulator_model": "fixture-user",
        "evaluator_model": "fixture-evaluator",
        "secondary_evaluator_model": "fixture-secondary",
        "evaluation_strategy": "2plus1",
        "tested_models": {"fixture": "fixture-tested"},
        "persona_order": list(PERSONAS),
        "recent_memory_token_budget": 2048,
        "older_memory_token_budget": 2048,
        "tested_agent_max_output_tokens": 4096,
        "common_prompt_sha256": "sha256:fixture-common-prompt",
        "protocol_sha256": "sha256:fixture-protocol",
    }
    protocol_path = phase / "formal_protocol.json"
    _write_json(protocol_path, protocol)
    _write_json(
        source / "model_manifest.json",
        {
            "tested_agent_model": "fixture-tested",
            "status": "complete" if with_posthoc else "run_complete",
            "personas": {persona_id: {"status": "complete"} for persona_id in PERSONAS},
        },
    )
    models = {
        "user_simulator": "fixture-user",
        "tested_agent": "fixture-tested",
        "evaluator": "fixture-evaluator",
    }
    for persona_id in PERSONAS:
        persona_dir = source / persona_id
        persona_dir.mkdir()
        run_id = f"fixture-run-{persona_id}"
        config = {
            "schema_version": "personsim_run_config_v2",
            "run_id": run_id,
            "setting": "lifelong",
            "persona_id": persona_id,
            "task_ids": list(TASKS),
            "models": models,
            "evaluation_strategy": "2plus1",
            "evaluator_secondary_model": "fixture-secondary",
            "evaluation_deferred": True,
            "live": False,
        }
        _write_json(persona_dir / "run_config.json", config)
        run_summary = {
            "schema_version": "personsim_lifelong_summary_v1",
            "run_id": run_id,
            "setting": "lifelong",
            "status": "run_complete",
            "persona_id": persona_id,
            "selected_task_count": 50,
            "completed_task_count": 50,
            "interaction_completed_task_count": 50,
            "degraded_task_count": 0,
            "evaluation_deferred": True,
        }
        _write_json(persona_dir / "summary.json", run_summary)
        interactions = []
        task_results = []
        memories = []
        embeddings = []
        for task_index, task_id in enumerate(TASKS, start=1):
            interaction_success = task_index % 4 in {1, 2}
            evaluator_pass = task_index % 4 in {0, 2}
            task_key = {"persona_id": persona_id, "task_id": task_id}
            interaction = {
                "run_id": run_id,
                "task_key": task_key,
                "task_index": task_index,
                "interaction_success": interaction_success,
                "evaluation": {},
            }
            interactions.append(interaction)
            if with_posthoc:
                task_results.append({
                    **interaction,
                    "evaluation": {"pass": evaluator_pass, "failures": {}},
                    "evaluation_voting": {
                        "strategy": "2plus1",
                        "primary_model": "fixture-evaluator",
                        "secondary_model": "fixture-secondary",
                    },
                })
            memory = {
                "task_key": task_key,
                "task_index": task_index,
                "interaction_success": interaction_success,
                "source_turns": [{"role": "user", "content": "frozen synthetic turn"}],
            }
            memories.append(memory)
            embeddings.append({
                "task_key": task_key,
                "embedding_model": "offline-fixture-embedding",
                "embedding_dimensions": 2,
                "memory_text_sha256": "sha256:" + hashlib.sha256(
                    render_source_turns(memory).encode("utf-8")
                ).hexdigest(),
                "vector": [1.0, (task_index % 5) / 10],
            })
        _write_jsonl(persona_dir / "interaction_results.jsonl", interactions)
        _write_jsonl(persona_dir / "task_results.jsonl", task_results)
        _write_jsonl(persona_dir / "memory_records.jsonl", memories)
        _write_jsonl(persona_dir / "memory_embeddings.jsonl", embeddings)
        if with_posthoc:
            _write_current_judgments(
                persona_dir,
                config=config,
                run_summary=run_summary,
                task_rows=task_results,
            )
    return source, protocol_path


def test_explicit_source_filters_qualification_labeling_and_provenance(tmp_path: Path) -> None:
    source, protocol_path = _make_source(tmp_path)
    evaluator_root = tmp_path / "banks" / "evaluator"
    unfiltered_root = tmp_path / "banks" / "unfiltered"

    evaluator = build_scaling_source(
        source_model_dir=source,
        output_root=evaluator_root,
        filter_choice="evaluator-pass",
    )
    unfiltered = build_scaling_source(
        source_model_dir=source,
        output_root=unfiltered_root,
        filter_choice="unfiltered",
    )

    assert evaluator["peer_memory_eligibility_filter"] == ELIGIBILITY_FILTER
    assert evaluator["source_task_count"] == 1000
    assert evaluator["record_count"] == 260
    assert evaluator["ineligible_record_count"] == 740
    evaluator_bank = json.loads((evaluator_root / "memory_bank.json").read_text(encoding="utf-8"))
    assert all(
        row["interaction_success"] is True and row["evaluator_pass"] is True
        for row in evaluator_bank["records"]
    )

    assert unfiltered["filter_choice"] == "none"
    assert unfiltered["peer_memory_eligibility_filter"] == UNFILTERED_FILTER
    assert unfiltered["record_count"] == unfiltered["eligible_record_count"] == 1000
    assert unfiltered["ineligible_record_count"] == 0
    unfiltered_bank = json.loads((unfiltered_root / "memory_bank.json").read_text(encoding="utf-8"))
    assert any(row["interaction_success"] is False for row in unfiltered_bank["records"])
    assert any(row["evaluator_pass"] is False for row in unfiltered_bank["records"])
    overview = (unfiltered_root / "results_overview.md").read_text(encoding="utf-8")
    assert "Unfiltered Scaling peer source" in overview
    assert UNFILTERED_FILTER in overview
    assert "deliberately different experiment" in overview

    provenance = unfiltered_bank["source_provenance"]
    assert provenance["source_model_dir"] == str(source.resolve())
    assert provenance["model_manifest_sha256"] == _sha256(source / "model_manifest.json")
    assert provenance["protocol_file_sha256"] == _sha256(protocol_path)
    assert provenance["protocol_sha256"] == "sha256:fixture-protocol"
    artifacts = {row["path"]: row for row in provenance["artifacts"]}
    interaction_path = str((source / PERSONAS[0] / "interaction_results.jsonl").resolve())
    embedding_path = str((source / PERSONAS[0] / "memory_embeddings.jsonl").resolve())
    assert artifacts[interaction_path]["sha256"] == _sha256(Path(interaction_path))
    assert artifacts[embedding_path]["sha256"] == _sha256(Path(embedding_path))
    index = ScalingPeerMemoryIndex.from_sqlite(unfiltered_root / "memory_index.sqlite3")
    assert index.metadata["peer_memory_eligibility_filter"] == UNFILTERED_FILTER
    assert index.metadata["source_provenance"] == provenance
    assert len(index.records) == 1000
    assert "unfiltered" in index.peer_policy["policy_id"]
    assert "unfiltered historical examples" in index.peer_policy["system_prompt"]
    assert "evaluator-qualified examples" not in index.peer_policy["system_prompt"]

    resumed = build_scaling_source(
        source_model_dir=source,
        output_root=evaluator_root,
        filter_choice="evaluator-pass",
    )
    assert resumed["peer_memory_eligibility_filter"] == ELIGIBILITY_FILTER
    compatible = build_evaluator_pass_source(
        source_model_dir=source,
        output_root=evaluator_root,
    )
    assert compatible["record_count"] == 260
    with pytest.raises(ValueError, match="different filter"):
        build_scaling_source(
            source_model_dir=source,
            output_root=evaluator_root,
            filter_choice="none",
        )


def test_unfiltered_needs_complete_interactions_but_not_posthoc_judgments(tmp_path: Path) -> None:
    source, _ = _make_source(tmp_path, with_posthoc=False)
    result = build_scaling_source(
        source_model_dir=source,
        output_root=tmp_path / "none",
        filter_choice="none",
    )
    assert result["record_count"] == 1000
    assert result["source_evaluator_pass_count"] == 0
    bank = json.loads((tmp_path / "none" / "memory_bank.json").read_text(encoding="utf-8"))
    assert {row["evaluator_pass"] for row in bank["records"]} == {None}

    with pytest.raises(ValueError, match="current judgments"):
        build_scaling_source(
            source_model_dir=source,
            output_root=tmp_path / "evaluator",
            filter_choice="evaluator-pass",
        )

    summary_path = source / PERSONAS[0] / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update({"status": "failed", "completed_task_count": 49})
    _write_json(summary_path, summary)
    with pytest.raises(ValueError, match="not complete for 50 tasks"):
        build_scaling_source(
            source_model_dir=source,
            output_root=tmp_path / "incomplete",
            filter_choice="none",
        )


def test_filter_cli_defaults_to_evaluator_pass_and_accepts_none(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from scripts import filter_scaling_source

    calls = []

    def fake_builder(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"filter_choice": kwargs["filter_choice"]}

    monkeypatch.setattr(filter_scaling_source, "build_scaling_source", fake_builder)
    assert filter_scaling_source.main([
        "--source-model-dir", str(tmp_path / "source"),
        "--output-root", str(tmp_path / "default"),
    ]) == 0
    assert filter_scaling_source.main([
        "--source-model-dir", str(tmp_path / "source"),
        "--output-root", str(tmp_path / "none"),
        "--filter", "none",
    ]) == 0
    assert [call["filter_choice"] for call in calls] == ["evaluator-pass", "none"]
    capsys.readouterr()


def _metadata_runner(
    tmp_path: Path,
    *,
    evaluation_strategy: str,
    recent_token_budget: int | None,
    source_filter: str,
) -> tuple[ScalingLifelineRunner, dict[str, object]]:
    peer_index = ScalingPeerMemoryIndex(
        records=[{
            "persona_id": "cap_001",
            "family_id": "cap",
            "task_id": "task_001",
            "task_index": 1,
            "interaction_success": False,
            "source_turns": [{"role": "user", "content": "synthetic peer"}],
            "embedding": [1.0, 0.0],
        }],
        persona_order=["cap_001", "cap_002"],
        metadata={"peer_memory_eligibility_filter": source_filter},
    )
    runner = ScalingLifelineRunner(
        ScalingRunConfig(
            data_dir=tmp_path,
            output_root=tmp_path / "output",
            run_id="metadata-fixture",
            persona_id="cap_002",
            task_ids=("task_001",),
            evaluation_strategy=evaluation_strategy,
            evaluator_secondary_model=(
                "fixture-secondary" if evaluation_strategy == "2plus1" else None
            ),
            defer_evaluation=True,
            recent_token_budget=recent_token_budget,
            condition_id="similar_family_k_1",
            candidate_mode="similar_family",
            peer_k=1,
            candidate_persona_ids=("cap_001",),
            source_memory_sha256="sha256:fixture-bank",
        ),
        peer_index=peer_index,
        client=object(),
        role_settings={
            role: RoleSettings(role=role, model=f"fixture-{role}")
            for role in ("user_simulator", "tested_agent", "evaluator")
        },
        embedding_client=object(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding", dimensions=2),
        memory_store=object(),
    )
    runtime_path = tmp_path / "runtime.json"
    evaluator_path = tmp_path / "evaluator.json"
    _write_json(runtime_path, {"synthetic": True})
    _write_json(evaluator_path, {"synthetic": True})
    runner._dataset_paths = lambda: (runtime_path, evaluator_path)
    record = runner._run_config_record([("cap_002", "task_001")])
    return runner, record


@pytest.mark.parametrize("recent_token_budget", [None, 2048])
@pytest.mark.parametrize(
    "source_filter",
    [ELIGIBILITY_FILTER, UNFILTERED_FILTER, "evaluator_pass_true_only_v1"],
)
def test_2plus1_metadata_is_unconditional_and_records_actual_filter_and_budget(
    tmp_path: Path,
    recent_token_budget: int | None,
    source_filter: str,
) -> None:
    _, record = _metadata_runner(
        tmp_path,
        evaluation_strategy="2plus1",
        recent_token_budget=recent_token_budget,
        source_filter=source_filter,
    )
    version = "v4" if recent_token_budget is not None else "v3"
    assert record["evaluation_strategy"] == "2plus1"
    assert record["evaluation_policy"] == "independent_ds_kimi_votes_ds_tiebreak_v1"
    assert record["protocol"] == f"fresh_self_memory_two_stage_peer_top_k_async_2plus1_{version}"
    assert record["peer_source_record_filter"] == source_filter
    assert record["failed_peer_interaction_handling"] == (
        "not_present_after_source_filter"
        if source_filter == ELIGIBILITY_FILTER
        else "retrievable_not_successful_template"
    )
    if recent_token_budget is None:
        assert record["memory_token_budget"] == 2048
        assert "recent_memory_token_budget" not in record
    else:
        assert record["recent_memory_token_budget"] == 2048
        assert record["older_memory_token_budget"] == 2048
        assert record["memory_token_budget"] == 4096


def test_single_evaluation_with_recent_budget_does_not_claim_2plus1(tmp_path: Path) -> None:
    _, record = _metadata_runner(
        tmp_path,
        evaluation_strategy="single",
        recent_token_budget=2048,
        source_filter=ELIGIBILITY_FILTER,
    )
    assert record["evaluation_policy"] == "single_call_no_adjudication_v1"
    assert record["protocol"] == "fresh_self_memory_two_stage_peer_top_k_single_evaluation_v4"


@pytest.mark.parametrize(
    "field",
    ["protocol", "evaluation_policy", "peer_source_record_filter", "failed_peer_interaction_handling"],
)
def test_scaling_resume_rejects_frozen_metadata_drift(tmp_path: Path, field: str) -> None:
    runner, record = _metadata_runner(
        tmp_path,
        evaluation_strategy="2plus1",
        recent_token_budget=None,
        source_filter=UNFILTERED_FILTER,
    )
    runner._validate_resume_config(existing=record, current=record)
    existing = {**record, field: "drift"}
    with pytest.raises(ValueError, match=field):
        runner._validate_resume_config(existing=existing, current=record)


def test_population_preflight_propagates_selected_filter_and_memory_policy(tmp_path: Path) -> None:
    from scripts import prepare_population_k2_scaling

    source, protocol_path = _make_source(tmp_path)
    bank_root = tmp_path / "bank"
    build_scaling_source(
        source_model_dir=source,
        output_root=bank_root,
        filter_choice="evaluator-pass",
    )
    output = tmp_path / "preflight.json"
    assert prepare_population_k2_scaling.main([
        "--offline",
        "--model-dir", str(bank_root),
        "--source-protocol", str(protocol_path),
        "--output", str(output),
    ]) == 0
    preflight = json.loads(output.read_text(encoding="utf-8"))
    assert preflight["peer_source_record_filter"] == ELIGIBILITY_FILTER
    assert preflight["source_memory_bank"]["peer_source_record_filter"] == ELIGIBILITY_FILTER
    assert preflight["population_experience"]["filter_choice"] == "evaluator-pass"
    assert preflight["population_experience"]["policy_id"] == ELIGIBILITY_FILTER
    assert preflight["conditions"][0]["peer_source_record_filter"] == ELIGIBILITY_FILTER
    assert preflight["rapid_population_protocol"]["peer_source_record_filter"] == ELIGIBILITY_FILTER
    assert preflight["naiverag_execution"]["recent_memory_token_budget"] == 2048
    assert preflight["naiverag_execution"]["older_memory_token_budget"] == 2048
    assert preflight["evaluation_policy"]["semantic_evaluations_per_task"] == 2
    assert preflight["evaluation_policy"]["maximum_semantic_evaluations_per_task"] == 3
    assert preflight["evaluation_policy"]["double_evaluation"] is True
    assert preflight["evaluation_policy"]["disagreement_test"] is True

    unfiltered_root = tmp_path / "unfiltered-bank"
    build_scaling_source(
        source_model_dir=source,
        output_root=unfiltered_root,
        filter_choice="none",
    )
    unfiltered_output = tmp_path / "unfiltered-preflight.json"
    assert prepare_population_k2_scaling.main([
        "--offline",
        "--model-dir", str(unfiltered_root),
        "--source-protocol", str(protocol_path),
        "--output", str(unfiltered_output),
    ]) == 0
    unfiltered_preflight = json.loads(unfiltered_output.read_text(encoding="utf-8"))
    assert unfiltered_preflight["peer_source_record_filter"] == UNFILTERED_FILTER
    assert unfiltered_preflight["source_memory_bank"]["peer_source_record_filter"] == UNFILTERED_FILTER
    assert unfiltered_preflight["population_experience"]["filter_choice"] == "none"
    assert unfiltered_preflight["population_experience"]["policy_id"] == UNFILTERED_FILTER
    assert unfiltered_preflight["conditions"][0]["peer_source_record_filter"] == UNFILTERED_FILTER
    unfiltered_policy = scaling_peer_policy_for_filter(UNFILTERED_FILTER)
    assert unfiltered_preflight["peer_memory_authority"]["policy_id"] == unfiltered_policy["policy_id"]
    assert unfiltered_preflight["peer_memory_authority"]["tested_agent_prompt_sha256"] == unfiltered_policy["prompt_sha256"]


def test_unfiltered_preflight_still_requires_complete_baseline_judgments(tmp_path: Path) -> None:
    source, _ = _make_source(tmp_path, with_posthoc=False)
    bank_root = tmp_path / "unfiltered-before-posthoc"
    build_scaling_source(
        source_model_dir=source,
        output_root=bank_root,
        filter_choice="none",
    )

    with pytest.raises(ValueError, match="complete current baseline judgments"):
        build_scaling_preflight(model_dir=bank_root, offline=True)


def test_evaluator_pass_rejects_stale_posthoc_run_identity(tmp_path: Path) -> None:
    source, _ = _make_source(tmp_path)
    summary_path = source / PERSONAS[0] / "posthoc_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["run_id"] = "stale-run"
    _write_json(summary_path, summary)

    with pytest.raises(ValueError, match="judgment summary identity"):
        build_scaling_source(
            source_model_dir=source,
            output_root=tmp_path / "stale-bank",
            filter_choice="evaluator-pass",
        )


def test_evaluator_pass_rejects_incomplete_forced_history_despite_old_sidecar(tmp_path: Path) -> None:
    source, _ = _make_source(tmp_path)
    history_path = source / PERSONAS[0] / "evaluation_results.jsonl"
    history = [json.loads(line) for line in history_path.read_text().splitlines() if line]
    latest = dict(history[-1])
    latest["evaluation"] = {**latest["evaluation"], "pass": None}
    history.append(latest)
    _write_jsonl(history_path, history)

    with pytest.raises(ValueError, match="current verdict input or judge binding is stale"):
        build_scaling_source(
            source_model_dir=source,
            output_root=tmp_path / "forced-bank",
            filter_choice="evaluator-pass",
        )


def test_source_filter_rejects_interaction_success_mismatch(tmp_path: Path) -> None:
    source, _ = _make_source(tmp_path)
    memory_path = source / PERSONAS[0] / "memory_records.jsonl"
    rows = [json.loads(line) for line in memory_path.read_text().splitlines() if line]
    rows[0]["interaction_success"] = not rows[0]["interaction_success"]
    _write_jsonl(memory_path, rows)

    with pytest.raises(ValueError, match="interaction-success flags disagree"):
        build_scaling_source(
            source_model_dir=source,
            output_root=tmp_path / "mismatch-bank",
            filter_choice="evaluator-pass",
        )


def test_sparse_bank_fails_k_feasibility_before_execution(tmp_path: Path) -> None:
    source, _ = _make_source(tmp_path)
    for persona_id in PERSONAS[1:]:
        for name in ("interaction_results.jsonl", "task_results.jsonl", "memory_records.jsonl"):
            path = source / persona_id / name
            rows = [json.loads(line) for line in path.read_text().splitlines() if line]
            for row in rows:
                row["interaction_success"] = False
            _write_jsonl(path, rows)
    bank_root = tmp_path / "sparse-bank"
    build_scaling_source(
        source_model_dir=source,
        output_root=bank_root,
        filter_choice="evaluator-pass",
    )

    with pytest.raises(ValueError, match="sparse peer memory bank cannot satisfy distinct-user K"):
        build_scaling_preflight(model_dir=bank_root, offline=True)

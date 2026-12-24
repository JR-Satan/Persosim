from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from personsim_eval.runtime_prompts import (
    SCALING_PEER_MEMORY_POLICY_ID,
    SCALING_PEER_MEMORY_PROMPT_SHA256,
    scaling_peer_policy_for_filter,
)
from personsim_eval.scaling_campaign import (
    result_statistics,
    write_scaling_checkpoint,
    write_scaling_results,
)
from personsim_eval.scaling_preflight import (
    SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    SCALING_PEER_RETRIEVAL_SCOPE,
)
from scripts import run_scaling_k_campaign as campaign_cli


PERSONA = "cap_001"
CONDITION = {
    "condition_id": "all_user_k_2",
    "candidate_mode": "all_user",
    "peer_k": 2,
}
TASK_IDS = [f"task_{index:03d}" for index in range(1, 51)]
MODELS = {
    "tested_agent": "offline-tested-agent",
    "user_simulator": "gpt-4o-mini",
    "evaluator": "offline-judge",
}


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _judging(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "personsim_posthoc_judging_v1",
        "strategy": "single",
        "primary": {
            "model": config["models"]["evaluator"],
            "temperature": 0.0,
            "max_output_tokens": 32768,
            "timeout_seconds": 180,
            "max_retries": 3,
            "response_format_json": True,
            "route_sha256": _digest("offline://evaluator"),
        },
        "secondary": None,
        "offline": True,
        "seed": 0,
    }


def _summary(run_dir: Path, config: dict[str, Any], setting: str) -> dict[str, Any]:
    summary = {
        "schema_version": (
            "personsim_scaling_summary_v3"
            if setting == "scaling"
            else "personsim_lifelong_summary_v1"
        ),
        "run_id": config["run_id"],
        "setting": setting,
        "status": "run_complete",
        "persona_id": run_dir.name,
        "selected_task_count": 50,
        "completed_task_count": 50,
        "interaction_completed_task_count": 50,
        "evaluated_task_count": 0,
        "degraded_task_count": 0,
        "evaluation_deferred": True,
    }
    if setting == "scaling":
        summary.update({
            "condition_id": config["condition_id"],
            "candidate_mode": config["candidate_mode"],
            "peer_k": config["peer_k"],
            "peer_memory_policy_id": config["peer_memory_policy_id"],
            "peer_memory_prompt_sha256": config["peer_memory_prompt_sha256"],
            "peer_retrieval_scope": config["peer_retrieval_scope"],
            "peer_retrieval_schedule_id": config["peer_retrieval_schedule_id"],
        })
    return summary


def _task_rows(config: dict[str, Any], setting: str) -> list[dict[str, Any]]:
    rows = []
    for index, task_id in enumerate(TASK_IDS, 1):
        row = {
            "schema_version": "personsim_task_run_v1",
            "run_id": config["run_id"],
            "task_key": {"persona_id": config["persona_id"], "task_id": task_id},
            "task_index": index,
            "transcript": [
                {"role": "user", "content": "synthetic user request"},
                {"role": "assistant", "content": "synthetic interim answer"},
                {"role": "user", "content": "synthetic clarification"},
                {"role": "assistant", "content": "synthetic offline answer"},
            ],
            "interaction_success": True,
            "evaluation": {"pass": True, "failures": {}},
        }
        if setting == "scaling":
            row.update({
                "setting": "scaling",
                "condition_id": config["condition_id"],
                "candidate_mode": config["candidate_mode"],
                "peer_k": config["peer_k"],
                "peer_memory_policy_id": config["peer_memory_policy_id"],
                "peer_memory_prompt_sha256": config["peer_memory_prompt_sha256"],
                "peer_retrieval_scope": config["peer_retrieval_scope"],
                "peer_retrieval_schedule_id": config["peer_retrieval_schedule_id"],
            })
        rows.append(row)
    return rows


def _write_posthoc_artifacts(
    run_dir: Path,
    *,
    config: dict[str, Any],
    setting: str,
    run_summary: dict[str, Any],
    task_rows: list[dict[str, Any]],
) -> None:
    judging = _judging(config)
    judging_hash = _digest(judging)
    inputs = []
    evaluations = []
    for task_row in task_rows:
        task_id = task_row["task_key"]["task_id"]
        frozen = {
            "persona_id": run_dir.name,
            "task_id": task_id,
            "task_index": task_row["task_index"],
            "synthetic_offline_input": True,
        }
        if setting == "scaling":
            frozen["scaling_condition"] = {
                field: task_row.get(field)
                for field in (
                    "condition_id", "candidate_mode", "peer_k",
                    "peer_memory_policy_id", "peer_memory_prompt_sha256",
                    "peer_retrieval_scope", "peer_retrieval_schedule_id",
                )
            }
        input_hash = _digest(frozen)
        inputs.append({
            "schema_version": "personsim_frozen_evaluator_input_v1",
            "run_id": config["run_id"],
            "task_key": task_row["task_key"],
            "task_index": task_row["task_index"],
            "evaluator_input": frozen,
            "evaluator_input_sha256": input_hash,
        })
        evaluations.append({
            "schema_version": "personsim_async_evaluation_v1",
            "run_id": config["run_id"],
            "task_key": task_row["task_key"],
            "task_index": task_row["task_index"],
            "evaluator_input_sha256": input_hash,
            "posthoc_judging": judging,
            "posthoc_judging_sha256": judging_hash,
            "evaluation": task_row["evaluation"],
            "evaluation_voting": task_row.get("evaluation_voting"),
        })
    _write_jsonl(run_dir / "evaluation_inputs.jsonl", inputs)
    _write_jsonl(run_dir / "evaluation_results.jsonl", evaluations)
    posthoc = {
        **run_summary,
        "status": "complete",
        "evaluation_deferred": False,
        "evaluated_task_count": 50,
        "evaluator_pass_rate": 1.0,
        "failed_task_ids": [],
        "missing_input_task_ids": [],
        "missing_interaction_task_ids": [],
        "unresolved_tasks": 0,
        "posthoc_judging": judging,
        "posthoc_judging_sha256": judging_hash,
    }
    if setting == "scaling":
        # posthoc.evaluate_persona currently uses AggregateLifelineRunner for
        # both settings, then overrides only the setting on this base summary.
        posthoc["schema_version"] = "personsim_lifelong_summary_v1"
        for field in (
            "condition_id",
            "candidate_mode",
            "peer_k",
            "peer_memory_policy_id",
            "peer_retrieval_scope",
            "peer_retrieval_schedule_id",
        ):
            posthoc.pop(field, None)
    _write_json(run_dir / "posthoc_summary.json", posthoc)


def _config(run_dir: Path, *, setting: str) -> dict[str, Any]:
    config = {
        "schema_version": (
            "personsim_scaling_run_config_v3"
            if setting == "scaling"
            else "personsim_run_config_v2"
        ),
        "run_id": f"{setting}-{run_dir.name}",
        "setting": setting,
        "persona_id": run_dir.name,
        "task_ids": TASK_IDS,
        "models": MODELS,
        "embedding_model": "offline-embedding",
        "evaluation_strategy": "single",
        "evaluator_secondary_model": None,
        "evaluation_deferred": True,
        "live": False,
    }
    if setting == "scaling":
        config.update({
            **CONDITION,
            "candidate_persona_ids": ["cap_002", "cap_003"],
            "peer_memory_policy_id": SCALING_PEER_MEMORY_POLICY_ID,
            "peer_memory_prompt_sha256": SCALING_PEER_MEMORY_PROMPT_SHA256,
            "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
            "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
            "peer_source_record_filter": "interaction_success_and_evaluator_pass_true_v1",
            "source_memory_sha256": None,
        })
    return config


def _make_workspace(root: Path, *, baseline_posthoc: bool = True) -> Path:
    baseline_dir = root / "baseline_lifelong" / PERSONA
    condition_dir = root / "conditions" / CONDITION["condition_id"] / PERSONA
    baseline_dir.mkdir(parents=True)
    condition_dir.mkdir(parents=True)
    (root / "aggregate").mkdir()

    baseline_config = _config(baseline_dir, setting="lifelong")
    baseline_rows = _task_rows(baseline_config, "lifelong")
    baseline_summary = _summary(baseline_dir, baseline_config, "lifelong")
    _write_json(baseline_dir / "run_config.json", baseline_config)
    _write_json(baseline_dir / "summary.json", baseline_summary)
    _write_jsonl(baseline_dir / "task_results.jsonl", baseline_rows)
    _write_jsonl(
        baseline_dir / "interaction_results.jsonl",
        [{key: value for key, value in row.items() if key != "evaluation"} for row in baseline_rows],
    )
    if baseline_posthoc:
        _write_posthoc_artifacts(
            baseline_dir,
            config=baseline_config,
            setting="lifelong",
            run_summary=baseline_summary,
            task_rows=baseline_rows,
        )

    condition_config = _config(condition_dir, setting="scaling")
    source_hash = "sha256:" + hashlib.sha256(b"frozen-index").hexdigest()
    source_dir = root / "source_memory"
    source_dir.mkdir()
    (source_dir / "memory_index.sqlite3").write_bytes(b"frozen-index")
    condition_config["source_memory_sha256"] = source_hash
    condition_rows = _task_rows(condition_config, "scaling")
    condition_summary = _summary(condition_dir, condition_config, "scaling")
    _write_json(condition_dir / "run_config.json", condition_config)
    _write_json(condition_dir / "summary.json", condition_summary)
    _write_jsonl(condition_dir / "task_results.jsonl", condition_rows)
    _write_jsonl(
        condition_dir / "interaction_results.jsonl",
        [{key: value for key, value in row.items() if key != "evaluation"} for row in condition_rows],
    )
    _write_posthoc_artifacts(
        condition_dir,
        config=condition_config,
        setting="scaling",
        run_summary=condition_summary,
        task_rows=condition_rows,
    )
    selected = [
        {"persona_id": "cap_002", "task_id": "task_101"},
        {"persona_id": "cap_003", "task_id": "task_102"},
    ]
    audits = [
        {
            "schema_version": "personsim_scaling_peer_retrieval_audit_v3",
            "run_id": condition_config["run_id"],
            "condition_id": condition_config["condition_id"],
            "peer_memory_policy_id": condition_config["peer_memory_policy_id"],
            "peer_retrieval_scope": condition_config["peer_retrieval_scope"],
            "peer_retrieval_schedule_id": condition_config["peer_retrieval_schedule_id"],
            "task_key": row["task_key"],
            "task_index": row["task_index"],
            "retrievals_by_turn": [
                {
                    "retrieval_stage": stage,
                    "retrieval_executed": True,
                    "requested_peer_k": 2,
                    "target_user_turn_count": stage_index,
                    "query": (
                        "synthetic user request"
                        if stage_index == 1 else "synthetic clarification"
                    ),
                    "selected": selected,
                }
                for stage_index, stage in enumerate(("opening", "clarification"), start=1)
            ],
        }
        for row in condition_rows
    ]
    _write_jsonl(condition_dir / "peer_retrievals.jsonl", audits)
    _write_jsonl(
        condition_dir / "memory_records.jsonl",
        [{"task_key": row["task_key"]} for row in condition_rows],
    )
    _write_jsonl(
        condition_dir / "memory_embeddings.jsonl",
        [{"task_key": row["task_key"], "vector": [0.0, 1.0]} for row in condition_rows],
    )

    execution_models = {
        "user_simulator": MODELS["user_simulator"],
        "tested_agent": MODELS["tested_agent"],
        "evaluator": MODELS["evaluator"],
        "embedding": "offline-embedding",
    }
    preflight = {
        "schema_version": "personsim_scaling_k_preflight_v3",
        "status": "ready",
        "offline": True,
        "tested_agent_model": MODELS["tested_agent"],
        "execution_models": execution_models,
        "source_memory_bank": {
            "sqlite_sha256": source_hash,
            "peer_memory_eligibility_filter": condition_config["peer_source_record_filter"],
            "record_count": 2,
        },
        "selected_target_persona_ids": [PERSONA],
        "targets": [{
            "persona_id": PERSONA,
            "candidate_persona_ids": {"all_user": ["cap_002", "cap_003"]},
        }],
        "conditions": [CONDITION],
        "peer_memory_authority": {
            "policy_id": condition_config["peer_memory_policy_id"],
            "tested_agent_prompt_sha256": condition_config["peer_memory_prompt_sha256"],
        },
        "peer_retrieval_policy": {
            "scope": condition_config["peer_retrieval_scope"],
            "schedule_id": condition_config["peer_retrieval_schedule_id"],
        },
    }
    config_dir = root / "config"
    config_dir.mkdir()
    preflight_path = config_dir / "scaling_preflight.json"
    _write_json(preflight_path, preflight)
    preflight_hash = "sha256:" + hashlib.sha256(preflight_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "personsim_scaling_workspace_manifest_v3",
        "status": "run_complete",
        "tested_agent_model": MODELS["tested_agent"],
        "execution_models": execution_models,
        "peer_memory_policy_id": condition_config["peer_memory_policy_id"],
        "peer_memory_prompt_sha256": condition_config["peer_memory_prompt_sha256"],
        "peer_retrieval_policy": preflight["peer_retrieval_policy"],
        "source_memory": {
            "inventory": [{
                "name": "memory_index.sqlite3",
                "sha256": source_hash,
                "workspace_path": "source_memory/memory_index.sqlite3",
            }],
        },
        "preflight": {
            "relative_path": "config/scaling_preflight.json",
            "sha256": preflight_hash,
        },
        "target_persona_ids": [PERSONA],
        "conditions": [CONDITION],
    }
    _write_json(root / "workspace_manifest.json", manifest)
    return root


def _condition_dir(root: Path) -> Path:
    return root / "conditions" / CONDITION["condition_id"] / PERSONA


def _assert_no_complete_outputs(root: Path) -> None:
    assert list((root / "aggregate").iterdir()) == []
    manifest = json.loads((root / "workspace_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] != "complete"


def test_szs_final_scaling_accepts_valid_current_offline_artifacts(
    tmp_path: Path,
) -> None:
    root = _make_workspace(tmp_path / "workspace")

    overview = write_scaling_results(experiment_root=root)

    assert overview["status"] == "complete"
    assert overview["baseline"]["task_count"] == 50
    assert overview["baseline"]["evaluated_task_count"] == 50
    assert overview["conditions"][0]["task_count"] == 50
    assert overview["conditions"][0]["evaluated_task_count"] == 50
    assert (root / "aggregate" / "scaling_results_overview.json").is_file()
    assert (root / "aggregate" / "scaling_results_overview.md").is_file()
    assert len(_read_jsonl(root / "aggregate" / "peer_retrievals.jsonl")) == 50


def test_szs_final_scaling_requires_baseline_posthoc(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace", baseline_posthoc=False)

    with pytest.raises(OSError):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_szs_final_scaling_rejects_49_of_50_rows_without_outputs(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    task_path = _condition_dir(root) / "task_results.jsonl"
    _write_jsonl(task_path, _read_jsonl(task_path)[:49])

    with pytest.raises(ValueError, match="incomplete final task inventory"):
        write_scaling_results(experiment_root=root)

    _assert_no_complete_outputs(root)


def test_szs_final_scaling_rejects_all_null_verdicts_but_checkpoint_stats_remain_partial(
    tmp_path: Path,
) -> None:
    root = _make_workspace(tmp_path / "workspace")
    task_path = _condition_dir(root) / "task_results.jsonl"
    rows = _read_jsonl(task_path)
    for row in rows:
        row["evaluation"]["pass"] = None
    _write_jsonl(task_path, rows)

    partial = result_statistics(rows)
    assert partial["task_count"] == 50
    assert partial["evaluated_task_count"] == 0
    assert partial["evaluator_pass"]["rate"] is None
    with pytest.raises(ValueError, match="Boolean evaluation pass"):
        write_scaling_results(experiment_root=root)

    _assert_no_complete_outputs(root)


def test_szs_final_scaling_requires_scaling_posthoc_summary(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    (_condition_dir(root) / "posthoc_summary.json").unlink()

    with pytest.raises(OSError):
        write_scaling_results(experiment_root=root)

    _assert_no_complete_outputs(root)


@pytest.mark.parametrize("case", ["null", "malformed", "stale", "wrong_setting"])
def test_szs_final_scaling_rejects_invalid_posthoc_summaries(
    tmp_path: Path, case: str
) -> None:
    root = _make_workspace(tmp_path / "workspace")
    summary_path = _condition_dir(root) / "posthoc_summary.json"
    if case == "null":
        summary_path.write_text("null", encoding="utf-8")
    elif case == "malformed":
        summary_path.write_text("{not-json", encoding="utf-8")
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if case == "stale":
            summary["evaluated_task_count"] = 49
        else:
            summary["setting"] = "lifelong"
        _write_json(summary_path, summary)

    with pytest.raises(ValueError):
        write_scaling_results(experiment_root=root)

    _assert_no_complete_outputs(root)


def test_szs_final_scaling_rejects_wrong_judge_binding(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    summary_path = _condition_dir(root) / "posthoc_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["posthoc_judging"]["primary"]["model"] = "stale-judge"
    # Keep the digest internally valid so the run-config binding is what fails.
    summary["posthoc_judging_sha256"] = _digest(summary["posthoc_judging"])
    _write_json(summary_path, summary)

    with pytest.raises(ValueError, match="differs from the run configuration"):
        write_scaling_results(experiment_root=root)

    _assert_no_complete_outputs(root)


def test_szs_final_scaling_rejects_stale_input_binding(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    input_path = _condition_dir(root) / "evaluation_inputs.jsonl"
    rows = _read_jsonl(input_path)
    rows[0]["evaluator_input"]["synthetic_offline_input"] = False
    _write_jsonl(input_path, rows)

    with pytest.raises(ValueError, match="input digest mismatch"):
        write_scaling_results(experiment_root=root)

    _assert_no_complete_outputs(root)


def test_szs_no_work_items_cli_does_not_complete_workspace_with_unresolved_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _make_workspace(tmp_path / "workspace")
    task_path = _condition_dir(root) / "task_results.jsonl"
    rows = _read_jsonl(task_path)
    rows[0]["evaluation"]["pass"] = None
    _write_jsonl(task_path, rows)
    peer_index = SimpleNamespace(records=[], embedding_dimensions=2, metadata={})
    monkeypatch.setattr(
        campaign_cli.ScalingPeerMemoryIndex,
        "from_sqlite",
        classmethod(lambda cls, path: peer_index),
    )
    monkeypatch.setattr(campaign_cli, "_validate_guarded_workspace", lambda **kwargs: None)
    manifest_path = root / "workspace_manifest.json"
    before = manifest_path.read_bytes()

    with pytest.raises(ValueError, match="Boolean evaluation pass"):
        campaign_cli.main([
            "--experiment-root", str(root),
            "--offline",
            "--retry-cooldown", "0",
        ])

    assert manifest_path.read_bytes() == before
    _assert_no_complete_outputs(root)


def test_complete_uses_run_config_prompt_hash_not_summary_optionals(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    run_dir = _condition_dir(root)
    summary = json.loads((run_dir / "summary.json").read_text())
    summary.pop("peer_memory_prompt_sha256", None)
    _write_json(run_dir / "summary.json", summary)
    preflight = json.loads((root / "config" / "scaling_preflight.json").read_text())
    expected = campaign_cli._expected_run_contract(preflight, CONDITION, PERSONA)

    assert campaign_cli._complete(run_dir, expected=expected)


def test_no_work_items_rejects_mixed_policy_run_config(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    run_dir = _condition_dir(root)
    config = json.loads((run_dir / "run_config.json").read_text())
    unfiltered = scaling_peer_policy_for_filter("none_all_frozen_records")
    config.update({
        "peer_source_record_filter": "none_all_frozen_records",
        "peer_memory_policy_id": unfiltered["policy_id"],
        "peer_memory_prompt_sha256": unfiltered["prompt_sha256"],
    })
    _write_json(run_dir / "run_config.json", config)
    preflight = json.loads((root / "config" / "scaling_preflight.json").read_text())
    expected = campaign_cli._expected_run_contract(preflight, CONDITION, PERSONA)

    assert not campaign_cli._complete(run_dir, expected=expected)
    with pytest.raises(ValueError):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_final_aggregation_rejects_relabeled_condition_rows(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    path = _condition_dir(root) / "task_results.jsonl"
    rows = _read_jsonl(path)
    for row in rows:
        row["condition_id"] = "similar_family_k_1"
    _write_jsonl(path, rows)

    with pytest.raises(ValueError, match="task result condition binding mismatch"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_final_aggregation_rejects_relabeled_frozen_condition(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    input_path = _condition_dir(root) / "evaluation_inputs.jsonl"
    history_path = _condition_dir(root) / "evaluation_results.jsonl"
    inputs = _read_jsonl(input_path)
    history = _read_jsonl(history_path)
    updated_hashes = {}
    for row in inputs:
        frozen = row["evaluator_input"]
        frozen["scaling_condition"]["condition_id"] = "similar_family_k_1"
        updated_hashes[row["task_key"]["task_id"]] = _digest(frozen)
        row["evaluator_input_sha256"] = updated_hashes[row["task_key"]["task_id"]]
    for row in history:
        row["evaluator_input_sha256"] = updated_hashes[row["task_key"]["task_id"]]
    _write_jsonl(input_path, inputs)
    _write_jsonl(history_path, history)

    with pytest.raises(ValueError, match="frozen evaluator input condition binding mismatch"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_final_aggregation_rejects_relabeled_peer_audit(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    path = _condition_dir(root) / "peer_retrievals.jsonl"
    rows = _read_jsonl(path)
    rows[0]["condition_id"] = "similar_family_k_1"
    _write_jsonl(path, rows)

    with pytest.raises(ValueError, match="peer audit identity or condition binding mismatch"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_final_aggregation_rejects_target_in_peer_candidates(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    path = _condition_dir(root) / "peer_retrievals.jsonl"
    rows = _read_jsonl(path)
    rows[0]["retrievals_by_turn"][0]["selected"][0]["persona_id"] = PERSONA
    _write_jsonl(path, rows)

    with pytest.raises(ValueError, match="candidate or task exclusion mismatch"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_deferred_checkpoint_reports_interaction_only_without_none_rate_crash(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    (_condition_dir(root) / "task_results.jsonl").write_text("", encoding="utf-8")

    report = write_scaling_checkpoint(experiment_root=root, expected_task_count=50)

    assert report["status"] == "integrity_review_required"
    assert report["checkpoint_phase"] == "interaction_only"
    assert report["posthoc_judgments_complete"] is False
    assert report["statistics"]["evaluator_pass"]["rate"] is None
    assert "n/a" in (root / "aggregate" / "scaling_checkpoint_0200.md").read_text()


def test_final_aggregation_rejects_tested_agent_manifest_drift(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    manifest_path = root / "workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tested_agent_model"] = "not-the-frozen-tested-model"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="tested-agent model differ"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_final_aggregation_rejects_per_run_tested_agent_drift(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    config_path = _condition_dir(root) / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["models"]["tested_agent"] = "not-the-frozen-tested-model"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="run configuration model mismatch: tested_agent"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_final_aggregation_rejects_absolute_preflight_path(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    outside = tmp_path / "outside-preflight.json"
    original = root / "config" / "scaling_preflight.json"
    outside.write_bytes(original.read_bytes())
    manifest_path = root / "workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["preflight"]["relative_path"] = str(outside)
    manifest["preflight"]["sha256"] = "sha256:" + hashlib.sha256(
        outside.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="path must stay within the workspace"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_final_aggregation_rejects_traversal_preflight_path(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    manifest_path = root / "workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["preflight"]["relative_path"] = "../outside-preflight.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="path must stay within the workspace"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)


def test_final_aggregation_rejects_symlink_preflight_escape(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path / "workspace")
    outside = tmp_path / "outside-preflight.json"
    preflight_path = root / "config" / "scaling_preflight.json"
    outside.write_bytes(preflight_path.read_bytes())
    preflight_path.unlink()
    preflight_path.symlink_to(outside)
    manifest_path = root / "workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["preflight"]["sha256"] = "sha256:" + hashlib.sha256(
        outside.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="path must stay within the workspace"):
        write_scaling_results(experiment_root=root)
    _assert_no_complete_outputs(root)

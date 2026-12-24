from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts.run_scaling_k_campaign import (
    _run_with_retries,
    _select_checkpoint_work_items,
    _user_simulator_role_settings,
    _validate_guarded_workspace,
)
from personsim_eval.scaling_campaign import (
    _consistent_run_models,
    _run_model_transitions,
    peer_exposure_statistics,
    write_scaling_checkpoint,
)
from personsim_eval.runtime_prompts import (
    SCALING_PEER_MEMORY_POLICY_ID,
    SCALING_PEER_MEMORY_PROMPT_SHA256,
)


def test_gpt_4o_mini_user_simulator_uses_relay_route() -> None:
    settings = _user_simulator_role_settings(
        model="gpt-4o-mini",
        relay_api_key="test-2",
        relay_base_url="https://relay.example/v1",
        deepseek_api_key="test-1",
        deepseek_base_url="https://deepseek.example/v1",
    )

    assert settings.model == "gpt-4o-mini"
    assert settings.api_key == "test-2"
    assert settings.base_url == "https://relay.example/v1"


def test_consistent_run_models_preserves_simulator_identity(tmp_path) -> None:
    run_dirs = []
    for persona_id in ("cap_006", "pbg_012"):
        run_dir = tmp_path / persona_id
        run_dir.mkdir()
        (run_dir / "run_config.json").write_text(
            '{"models":{"user_simulator":"gpt-4o-mini",'
            '"tested_agent":"deepseek-v4-flash",'
            '"evaluator":"deepseek-v4-pro"}}',
            encoding="utf-8",
        )
        run_dirs.append(run_dir)

    assert _consistent_run_models(run_dirs) == {
        "evaluator": "deepseek-v4-pro",
        "tested_agent": "deepseek-v4-flash",
        "user_simulator": "gpt-4o-mini",
    }


def test_run_models_report_an_authorized_simulator_transition(tmp_path) -> None:
    models = ("deepseek-v4-pro", "gpt-4o-mini")
    run_dirs = []
    for index, model in enumerate(models):
        run_dir = tmp_path / f"persona_{index}"
        run_dir.mkdir()
        (run_dir / "run_config.json").write_text(
            '{"models":{"user_simulator":"'
            + model
            + '","tested_agent":"deepseek-v4-flash",'
            '"evaluator":"deepseek-v4-pro"}}',
            encoding="utf-8",
        )
        run_dirs.append(run_dir)

    assert _consistent_run_models(run_dirs)["user_simulator"] == [
        "deepseek-v4-pro",
        "gpt-4o-mini",
    ]


def test_run_model_transitions_include_persona_and_switch_task(tmp_path) -> None:
    run_dir = tmp_path / "gds_008"
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text(
        '{"persona_id":"gds_008","model_transitions":[{'
        '"role":"user_simulator","from_model":"deepseek-v4-pro",'
        '"to_model":"gpt-4o-mini","effective_from_task_id":"task_045"}]}',
        encoding="utf-8",
    )

    assert _run_model_transitions([run_dir]) == [
        {
            "persona_id": "gds_008",
            "role": "user_simulator",
            "from_model": "deepseek-v4-pro",
            "to_model": "gpt-4o-mini",
            "effective_from_task_id": "task_045",
        }
    ]


def test_peer_exposure_statistics_report_task_union_above_per_turn_k() -> None:
    audits = [
        {
            "retrievals_by_turn": [
                {"retrieval_stage": "opening", "retrieval_executed": True, "requested_peer_k": 1, "selected": [{"persona_id": "cap_001", "task_id": "task_010"}]},
                {"retrieval_stage": "clarification", "retrieval_executed": True, "requested_peer_k": 1, "selected": [{"persona_id": "cap_001", "task_id": "task_010"}]},
                {"retrieval_stage": "frozen_reuse", "retrieval_executed": False, "requested_peer_k": 1, "selected": [{"persona_id": "cap_001", "task_id": "task_010"}]},
            ]
        },
        {
            "retrievals_by_turn": [
                {"retrieval_stage": "opening", "retrieval_executed": True, "requested_peer_k": 1, "selected": [{"persona_id": "cap_001", "task_id": "task_010"}]},
                {"retrieval_stage": "clarification", "retrieval_executed": True, "requested_peer_k": 1, "selected": [{"persona_id": "cap_002", "task_id": "task_020"}]},
            ]
        },
    ]

    assert peer_exposure_statistics(audits, expected_k=1) == {
        "retrieval_scope": "two_stage_per_task",
        "retrieval_schedule_id": "two_stage_q_short_then_freeze_v2",
        "per_stage_k": 1,
        "task_count": 2,
        "retrieval_stage_count": 4,
        "unique_peer_memories_per_task": {
            "mean": 1.5,
            "minimum": 1,
            "maximum": 2,
        },
    }


def test_checkpoint_selects_only_the_four_frozen_pilot_lifelines() -> None:
    conditions = [
        {"condition_id": "similar_family_k_1"},
        {"condition_id": "similar_family_k_3"},
        {"condition_id": "all_user_k_1"},
        {"condition_id": "all_user_k_5"},
        {"condition_id": "all_user_k_3"},
    ]
    work_items = [
        (conditions[0], "cap_006"),
        (conditions[1], "pbg_012"),
        (conditions[2], "apu_003"),
        (conditions[3], "sed_003"),
        (conditions[4], "gds_008"),
    ]
    policy = {
        "first_pause_after_task_runs": 200,
        "pilot_lifelines": [
            {"condition_id": "similar_family_k_1", "persona_id": "cap_006"},
            {"condition_id": "similar_family_k_3", "persona_id": "pbg_012"},
            {"condition_id": "all_user_k_1", "persona_id": "apu_003"},
            {"condition_id": "all_user_k_5", "persona_id": "sed_003"},
        ],
    }

    selected, pause_after_batch = _select_checkpoint_work_items(
        work_items=work_items,
        checkpoint_policy=policy,
        completed_task_count=0,
        continue_after_checkpoint=False,
    )

    assert pause_after_batch is True
    assert [(row[0]["condition_id"], row[1]) for row in selected] == [
        ("similar_family_k_1", "cap_006"),
        ("similar_family_k_3", "pbg_012"),
        ("all_user_k_1", "apu_003"),
        ("all_user_k_5", "sed_003"),
    ]


def test_checkpoint_requires_explicit_continue_after_200_tasks() -> None:
    work_items = [({"condition_id": "all_user_k_2"}, "gds_008")]
    policy = {"first_pause_after_task_runs": 200, "pilot_lifelines": []}

    held, pause = _select_checkpoint_work_items(
        work_items=work_items,
        checkpoint_policy=policy,
        completed_task_count=200,
        continue_after_checkpoint=False,
    )
    continued, pause_after_continue = _select_checkpoint_work_items(
        work_items=work_items,
        checkpoint_policy=policy,
        completed_task_count=200,
        continue_after_checkpoint=True,
    )

    assert held == []
    assert pause is True
    assert continued == work_items
    assert pause_after_continue is False


def test_checkpoint_report_audits_queries_authority_and_metrics(tmp_path) -> None:
    condition_id = "similar_family_k_1"
    persona_id = "cap_006"
    run_dir = tmp_path / "conditions" / condition_id / persona_id
    aggregate_dir = tmp_path / "aggregate"
    run_dir.mkdir(parents=True)
    aggregate_dir.mkdir()
    (tmp_path / "workspace_manifest.json").write_text(
        json.dumps(
            {
                "target_persona_ids": [persona_id],
                "peer_memory_policy_id": SCALING_PEER_MEMORY_POLICY_ID,
                "conditions": [
                    {
                        "condition_id": condition_id,
                        "candidate_mode": "similar_family",
                        "peer_k": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    task_key = {"persona_id": persona_id, "task_id": "task_001"}
    transcript = [
        {"role": "user", "content": "opening need"},
        {"role": "assistant", "content": "first draft"},
        {"role": "user", "content": "clarification need"},
        {"role": "assistant", "content": "final draft"},
    ]
    selected = [{"persona_id": "cap_001", "task_id": "task_010"}]
    rows_by_file = {
        "task_results.jsonl": [
            {
                "task_key": task_key,
                "interaction_success": False,
                "evaluation": {
                    "pass": False,
                    "failures": {"unsupported_or_invented_fact": True},
                },
            }
        ],
        "interaction_results.jsonl": [{"task_key": task_key, "transcript": transcript}],
        "peer_retrievals.jsonl": [
            {
                "task_key": task_key,
                "retrievals_by_turn": [
                    {
                        "retrieval_stage": "opening",
                        "retrieval_executed": True,
                        "requested_peer_k": 1,
                        "target_user_turn_count": 1,
                        "query": "request\nopening need",
                        "selected": selected,
                    },
                    {
                        "retrieval_stage": "clarification",
                        "retrieval_executed": True,
                        "requested_peer_k": 1,
                        "target_user_turn_count": 2,
                        "query": "request\nclarification need",
                        "selected": selected,
                    },
                ],
            }
        ],
        "evaluation_inputs.jsonl": [
            {
                "task_key": task_key,
                "evaluator_input": {
                    "peer_memory_context": [
                        {
                            "memory_authority": "non_authoritative_peer_example",
                            "peer_memory_policy_id": SCALING_PEER_MEMORY_POLICY_ID,
                        }
                    ]
                },
            }
        ],
        "memory_records.jsonl": [{"task_key": task_key}],
        "memory_embeddings.jsonl": [{"task_key": task_key, "embedding": [0.1, 0.2]}],
    }
    for name, rows in rows_by_file.items():
        (run_dir / name).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "peer_k": 1,
                "candidate_persona_ids": ["cap_001"],
                "peer_memory_policy_id": SCALING_PEER_MEMORY_POLICY_ID,
                "peer_retrieval_scope": "two_stage_per_task",
                "peer_retrieval_schedule_id": "two_stage_q_short_then_freeze_v2",
            }
        ),
        encoding="utf-8",
    )

    report = write_scaling_checkpoint(
        experiment_root=tmp_path,
        expected_task_count=1,
    )

    assert report["status"] == "ready_for_review"
    assert report["integrity_issues"] == []
    assert report["statistics"]["task_count"] == 1
    assert report["statistics"]["failure_flags"]["unsupported_or_invented_fact"]["rate"] == 1.0
    assert (aggregate_dir / "scaling_checkpoint_0200.json").is_file()
    assert (aggregate_dir / "scaling_checkpoint_0200.md").is_file()


def test_run_with_retries_resumes_same_lifeline_and_accumulates_calls() -> None:
    attempt_rows = [
        {
            "success": False,
            "error_type": "APIConnectionError",
            "error_message": "Connection error.",
            "chat_calls": 4,
            "embedding_calls": 1,
            "retryable": True,
        },
        {
            "success": False,
            "error_type": "RuntimeError",
            "error_message": "single evaluator call returned an invalid result",
            "chat_calls": 2,
            "embedding_calls": 0,
            "retryable": True,
        },
        {
            "success": True,
            "summary": {"status": "complete", "evaluated_task_count": 50},
            "chat_calls": 9,
            "embedding_calls": 3,
        },
    ]
    observed_attempts: list[int] = []
    retry_events: list[dict[str, object]] = []
    sleeps: list[float] = []

    def run_attempt(attempt: int) -> dict[str, object]:
        observed_attempts.append(attempt)
        return attempt_rows[attempt - 1]

    result = _run_with_retries(
        run_attempt,
        max_attempts=5,
        retry_cooldown_seconds=0.25,
        on_retry=retry_events.append,
        sleep=sleeps.append,
    )

    assert result["success"] is True
    assert result["attempt_count"] == 3
    assert result["chat_calls"] == 15
    assert result["embedding_calls"] == 4
    assert observed_attempts == [1, 2, 3]
    assert [event["attempt"] for event in retry_events] == [1, 2]
    assert sleeps == [0.25, 0.25]


def test_run_with_retries_reports_last_failure_after_attempt_limit() -> None:
    attempts: list[int] = []

    def run_attempt(attempt: int) -> dict[str, object]:
        attempts.append(attempt)
        return {
            "success": False,
            "error_type": "RuntimeError",
            "error_message": f"failure {attempt}",
            "chat_calls": 1,
            "embedding_calls": 0,
            "retryable": True,
        }

    result = _run_with_retries(
        run_attempt,
        max_attempts=2,
        retry_cooldown_seconds=0,
        sleep=lambda _: None,
    )

    assert result["success"] is False
    assert result["attempt_count"] == 2
    assert result["error_message"] == "failure 2"
    assert result["chat_calls"] == 2
    assert attempts == [1, 2]


def test_run_with_retries_stops_immediately_for_configuration_error() -> None:
    attempts = []

    def run_attempt(attempt: int) -> dict[str, object]:
        attempts.append(attempt)
        return {
            "success": False,
            "retryable": False,
            "error_type": "ValueError",
            "error_message": "resume configuration mismatch",
            "chat_calls": 0,
            "embedding_calls": 0,
        }

    result = _run_with_retries(
        run_attempt,
        max_attempts=8,
        retry_cooldown_seconds=0,
        sleep=lambda _: None,
    )

    assert result["success"] is False
    assert result["attempt_count"] == 1
    assert attempts == [1]


def test_guarded_workspace_validation_checks_policy_and_source_hash(tmp_path) -> None:
    source = tmp_path / "source_memory"
    source.mkdir()
    sqlite_path = source / "memory_index.sqlite3"
    sqlite_path.write_bytes(b"frozen-index")
    digest = "sha256:" + hashlib.sha256(sqlite_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "personsim_scaling_workspace_manifest_v3",
        "peer_memory_policy_id": SCALING_PEER_MEMORY_POLICY_ID,
        "peer_memory_prompt_sha256": SCALING_PEER_MEMORY_PROMPT_SHA256,
        "target_persona_ids": ["cap_006"],
        "conditions": [{"condition_id": "similar_family_k_1"}],
        "execution_models": {"user_simulator": "gpt-4o-mini"},
        "peer_retrieval_policy": {
            "scope": "two_stage_per_task",
                "schedule_id": "two_stage_q_short_then_freeze_v2",
        },
        "source_memory": {
            "inventory": [{"name": "memory_index.sqlite3", "sha256": digest}]
        },
    }
    preflight = {
        "schema_version": "personsim_scaling_k_preflight_v3",
        "selected_target_persona_ids": ["cap_006"],
        "conditions": [{"condition_id": "similar_family_k_1"}],
        "execution_models": {"user_simulator": "gpt-4o-mini"},
        "peer_retrieval_policy": {
            "scope": "two_stage_per_task",
                "schedule_id": "two_stage_q_short_then_freeze_v2",
        },
        "peer_memory_authority": {
            "policy_id": SCALING_PEER_MEMORY_POLICY_ID,
            "tested_agent_prompt_sha256": SCALING_PEER_MEMORY_PROMPT_SHA256,
        },
        "source_memory_bank": {"record_count": 1000},
    }
    peer_index = SimpleNamespace(
        records=[None] * 1000,
        embedding_dimensions=1536,
        metadata={
            "peer_memory_eligibility_filter": "evaluator_pass_true_only_v1",
            "record_count": 1000,
        },
    )

    _validate_guarded_workspace(
        root=tmp_path,
        manifest=manifest,
        preflight=preflight,
        peer_index=peer_index,
    )
    sqlite_path.write_bytes(b"changed-index")
    with pytest.raises(ValueError, match="source memory hash"):
        _validate_guarded_workspace(
            root=tmp_path,
            manifest=manifest,
            preflight=preflight,
            peer_index=peer_index,
        )


def test_ds_flash_user_simulator_uses_the_evamux_route() -> None:
    settings = _user_simulator_role_settings(
        model="dashscope.deepseek-v4.1-flash-1017",
        relay_api_key="test-2",
        relay_base_url="https://relay.example/v1",
        deepseek_api_key="test-1",
        deepseek_base_url="https://deepseek.example/v1",
    )

    assert settings.max_retries == 1
    assert settings.temperature == 0.0
    assert settings.api_key == "test-1"
    assert settings.base_url == "https://deepseek.example/v1"

from __future__ import annotations

import json
from pathlib import Path

from personsim_eval import posthoc
from personsim_eval.aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from personsim_eval.models import LLMResponse, RoleSettings


class _FlakyJudge:
    """Fails task_001 and task_002, succeeds for the rest."""

    def __init__(self) -> None:
        self.calls = []

    def complete(self, role, messages, settings, metadata=None):
        task_id = (metadata or {}).get("task_id")
        self.calls.append(task_id)
        if task_id == "task_001":
            raise RuntimeError("simulated transport outage")
        if task_id == "task_002":
            return LLMResponse(
                content=json.dumps(
                    {
                        "schema_version": "personsim_evaluation_result_v1",
                        "task_id": "task_002",
                        "check_failures": {"check_01": False},
                        "global_failures": {},
                    }
                )
            )
        return LLMResponse(
            content=json.dumps(
                {
                    "schema_version": "personsim_evaluation_result_v1",
                    "task_id": task_id,
                    "check_failures": {"check_01": False},
                    "global_failures": {},
                }
            )
        )


def test_posthoc_continues_after_a_task_failure_and_records_it(
    tmp_path: Path, monkeypatch
) -> None:
    """One bad judge call must not abort the remaining tasks."""
    persona = tmp_path / "cap_002"
    persona.mkdir()
    run_config = {
        "schema_version": "personsim_run_config_v2",
        "run_id": "fixture",
        "persona_id": "cap_002",
        "task_ids": ["task_001", "task_002", "task_003"],
        "models": {
            "tested_agent": "fixture-agent",
            "user_simulator": "fixture-sim",
            "evaluator": "fixture-judge",
        },
        "evaluation_strategy": "single",
        "evaluator_secondary_model": None,
    }
    (persona / "run_config.json").write_text(json.dumps(run_config), encoding="utf-8")
    evaluation_inputs = []
    interactions = []
    for index, task_id in enumerate(run_config["task_ids"], start=1):
        task_key = {"persona_id": "cap_002", "task_id": task_id}
        evaluation_inputs.append(
            {
                "schema_version": "personsim_frozen_evaluator_input_v1",
                "run_id": "fixture",
                "task_key": task_key,
                "task_index": index,
                "evaluator_input": {
                    "persona_id": "cap_002",
                    "task_id": task_id,
                    "task_index": index,
                    "checks": [
                        {
                            "check_id": "check_01",
                            "failure_flag": "task_requirement_missing",
                        }
                    ],
                    "retrieval_diagnostics": {"memory_checks": {}},
                    "current_transcript": [{"turn_id": "turn_01", "role": "assistant", "content": "answer"}],
                },
            }
        )
        interactions.append(
            {
                "schema_version": "personsim_task_run_v1",
                "run_id": "fixture",
                "task_key": task_key,
                "task_index": index,
                "transcript": [{"role": "assistant", "content": "answer"}],
                "interaction_success": True,
                "terminal_signal": "Accept",
                "token_usage": {},
            }
        )
    for row in evaluation_inputs:
        row["evaluator_input_sha256"] = AggregateLifelineRunner._json_sha256(row["evaluator_input"])
    (persona / "evaluation_inputs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in evaluation_inputs), encoding="utf-8"
    )
    (persona / "interaction_results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in interactions), encoding="utf-8"
    )
    client = _FlakyJudge()
    monkeypatch.setattr(posthoc, "_evaluator_roles", lambda **_: (
        RoleSettings(
            role="evaluator", model="fixture-judge", temperature=0.0,
            max_output_tokens=32768, timeout_seconds=180, max_retries=3,
            response_format_json=True,
        ), None,
    ))
    monkeypatch.setattr(posthoc, "OpenAICompatibleClient", lambda **_: client)
    monkeypatch.setattr(posthoc.time, "sleep", lambda *_: None)

    results = posthoc.evaluate_root(
        root=tmp_path,
        api_config=tmp_path / "unused-api-config.md",
        concurrency=2,
        max_rounds=1,
    )

    assert results[0]["status"] == "posthoc_incomplete"
    assert results[0]["failed_task_ids"] == ["task_001"]
    assert results[0]["evaluated"] == 2
    failures = [
        json.loads(line)
        for line in (persona / "posthoc_failures.jsonl").read_text().splitlines()
        if line
    ]
    assert [row["task_id"] for row in failures] == ["task_001"]
    # Exception bodies are private diagnostics, not public error summaries.
    assert failures[0]["error"] == "RuntimeError"
    assert "simulated transport outage" not in json.dumps(failures)
    posthoc_summary = json.loads((persona / "posthoc_summary.json").read_text())
    assert posthoc_summary["status"] == "posthoc_incomplete"

class _RecordingVoteJudge:
    """Records first-vote and tiebreak calls without ordering assumptions."""

    def __init__(self, primary_pass=True, secondary_pass=None, tie_pass=None):
        self.primary_pass = primary_pass
        self.secondary_pass = secondary_pass
        self.tie_pass = tie_pass
        self.calls = []

    def complete(self, role, messages, settings, metadata=None):
        model = settings.model
        self.calls.append(model)
        if model == "fixture-primary" and self.calls.count(model) > 1:
            value = self.tie_pass
        elif model == "fixture-primary":
            value = self.primary_pass
        else:
            value = self.secondary_pass
        if value is None:
            raise RuntimeError("fixture judge failure")
        import json as _json

        task_id = (metadata or {}).get("task_id")
        return LLMResponse(
            content=_json.dumps(
                {
                    "schema_version": "personsim_evaluation_result_v1",
                    "task_id": task_id,
                    "check_failures": {"check_01": not value},
                    "global_failures": {},
                }
            )
        )


def _vote_runner(client: _RecordingVoteJudge) -> AggregateLifelineRunner:
    return AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=Path("data"),
            output_root=Path("/tmp"),
            run_id="vote",
            task_ids=("task_001",),
            evaluation_workers=2,
        ),
        client=client,
        role_settings={
            "tested_agent": RoleSettings(role="tested_agent"),
            "user_simulator": RoleSettings(role="user_simulator"),
            "evaluator": RoleSettings(role="evaluator", model="fixture-primary"),
        },
        secondary_evaluator_settings=RoleSettings(
            role="evaluator", model="fixture-secondary"
        ),
    )


def _vote_input() -> dict:
    return {
        "task_id": "task_001",
        "task_index": 1,
        "checks": [{"check_id": "check_01", "failure_flag": "task_requirement_missing"}],
        "retrieval_diagnostics": {"memory_checks": {}},
        "current_transcript": [],
    }


def test_posthoc_first_votes_run_concurrently(monkeypatch) -> None:
    import threading

    secondary_started = threading.Event()
    class BarrierJudge(_RecordingVoteJudge):
        def complete(self, role, messages, settings, metadata=None):
            if settings.model == "fixture-primary":
                if not secondary_started.wait(2):
                    raise RuntimeError("secondary was not launched while primary ran")
                value = True
            else:
                secondary_started.set()
                value = True
            return LLMResponse(
                content=json.dumps(
                    {
                        "schema_version": "personsim_evaluation_result_v1",
                        "task_id": "task_001",
                        "check_failures": {"check_01": False},
                        "global_failures": {},
                    }
                )
            )

    client = BarrierJudge()
    runner = _vote_runner(client)
    with posthoc.ThreadPoolExecutor(max_workers=2) as executor:
        row = posthoc._evaluate_two_stage_async(
            runner,
            persona_id="cap_002",
            task_id="task_001",
            evaluator_input=_vote_input(),
            primary_settings=RoleSettings(role="evaluator", model="fixture-primary"),
            secondary_settings=RoleSettings(role="evaluator", model="fixture-secondary"),
            executor=executor,
        )
    assert row["evaluation"]["pass"] is True
    assert row["evaluation_voting"]["tiebreak_called"] is False
    assert row["evaluation_voting"]["evaluation_call_count"] == 2


def test_posthoc_tiebreak_only_when_first_votes_disagree() -> None:
    client = _RecordingVoteJudge(primary_pass=True, secondary_pass=False, tie_pass=True)
    runner = _vote_runner(client)
    with posthoc.ThreadPoolExecutor(max_workers=2) as executor:
        row = posthoc._evaluate_two_stage_async(
            runner,
            persona_id="cap_002",
            task_id="task_001",
            evaluator_input=_vote_input(),
            primary_settings=RoleSettings(role="evaluator", model="fixture-primary"),
            secondary_settings=RoleSettings(role="evaluator", model="fixture-secondary"),
            executor=executor,
        )
    assert row["evaluation"]["pass"] is True
    assert row["evaluation_voting"]["tiebreak_called"] is True
    assert row["evaluation_voting"]["evaluation_call_count"] == 3

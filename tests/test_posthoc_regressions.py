from __future__ import annotations

import copy
import json
import threading
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from personsim_eval import posthoc
from personsim_eval.models import LLMResponse, RoleSettings
from personsim_eval.paths import API_CONFIG_PATH
from scripts import run_posthoc, run_posthoc_watcher


PRIMARY = "fixture-primary"
SECONDARY = "fixture-secondary"
TASK = "task_001"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _persona(tmp_path: Path, *, task_ids: tuple[str, ...] = (TASK,), two_judges: bool = False) -> Path:
    persona = tmp_path / "synthetic_persona"
    persona.mkdir()
    config = {
        "schema_version": "personsim_run_config_v2",
        "run_id": "synthetic-run",
        "persona_id": persona.name,
        "task_ids": list(task_ids),
        "models": {"tested_agent": "fixture-agent", "user_simulator": "fixture-sim", "evaluator": PRIMARY},
        "evaluation_strategy": "2plus1" if two_judges else "single",
        "evaluator_secondary_model": SECONDARY if two_judges else None,
    }
    (persona / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    inputs = []
    interactions = []
    for index, task_id in enumerate(task_ids, 1):
        key = {"persona_id": persona.name, "task_id": task_id}
        transcript = [{"turn_id": "turn_01", "role": "assistant", "content": f"synthetic interaction evidence for {task_id}"}]
        inputs.append({
            "schema_version": "personsim_frozen_evaluator_input_v1",
            "run_id": "synthetic-run",
            "task_key": key,
            "task_index": index,
            "evaluator_input": {
                "persona_id": persona.name,
                "task_id": task_id,
                "task_index": index,
                "checks": [{"check_id": "check_01", "failure_flag": "task_requirement_missing"}],
                "retrieval_diagnostics": {"memory_checks": {}},
                "current_transcript": transcript,
            },
        })
        interactions.append({
            "schema_version": "personsim_task_run_v1",
            "run_id": "synthetic-run",
            "task_key": key,
            "task_index": index,
            "transcript": transcript,
            "interaction_success": True,
            "terminal_signal": "Accept",
            "token_usage": {},
        })
    for row in inputs:
        row["evaluator_input_sha256"] = posthoc.AggregateLifelineRunner._json_sha256(row["evaluator_input"])
    _write_jsonl(persona / "evaluation_inputs.jsonl", inputs)
    _write_jsonl(persona / "interaction_results.jsonl", interactions)
    (persona / "summary.json").write_text(json.dumps({"status": "run_complete", "evidence": "synthetic run phase"}))
    return persona


def _saved_row(persona: Path, *, passed: bool | None, task_id: str = TASK, two_judges: bool = False) -> dict[str, Any]:
    inputs = {row["task_key"]["task_id"]: row for row in _read_jsonl(persona / "evaluation_inputs.jsonl")}
    frozen = inputs.get(task_id)
    judging = _test_judging(persona)
    row = {
        "schema_version": "personsim_async_evaluation_v1",
        "run_id": "synthetic-run",
        "task_key": {"persona_id": persona.name, "task_id": task_id},
        "task_index": frozen["task_index"] if frozen else 1,
        "evaluator_input_sha256": frozen["evaluator_input_sha256"] if frozen else "0" * 64,
        "posthoc_judging": judging,
        "posthoc_judging_sha256": posthoc.AggregateLifelineRunner._json_sha256(judging),
        "evaluation": {
            "pass": passed,
            "failures": {},
            "evidence": "https://synthetic-evaluation-evidence.invalid/not-an-api-endpoint",
        },
        "token_usage": {},
    }
    if two_judges:
        row["evaluation_voting"] = {
            "strategy": "2plus1", "primary_model": PRIMARY, "secondary_model": SECONDARY,
            "tiebreak_called": True,
            "selected_vote": None if passed is None else 1,
            "evaluation_call_count": 3,
        }
    return row


def _test_judging(persona: Path) -> dict[str, Any]:
    config = json.loads((persona / "run_config.json").read_text())
    primary, secondary = _fixture_judges(
        api_config=persona.parent / "unused.md", primary=config["models"]["evaluator"],
        secondary=config.get("evaluator_secondary_model"),
    )
    return posthoc._judging_fingerprint(
        strategy=config["evaluation_strategy"], primary=primary, secondary=secondary, offline=False,
    )


def _complete_summary(persona: Path, count: int = 1) -> None:
    judging = _test_judging(persona)
    (persona / "posthoc_summary.json").write_text(json.dumps({
        "posthoc_judging": judging,
        "posthoc_judging_sha256": posthoc.AggregateLifelineRunner._json_sha256(judging),
        "status": "complete", "evaluated_task_count": count, "failed_task_ids": [],
    }))


def test_scaling_run_config_v3_is_judged_and_cached(tmp_path, monkeypatch):
    persona = _persona(tmp_path)
    path = persona / "run_config.json"
    config = json.loads(path.read_text())
    config.update(schema_version="personsim_scaling_run_config_v3", setting="scaling")
    path.write_text(json.dumps(config))
    client = _ScriptedJudge([True])
    result = _run(persona, monkeypatch, client)
    assert result["status"] == "complete"
    assert len(client.calls) == 1
    assert json.loads((persona / "posthoc_summary.json").read_text())["setting"] == "scaling"
    cached = _run(persona, monkeypatch, client)
    assert cached["status"] == "complete"
    assert cached["evaluator_calls"] == 0
    assert len(client.calls) == 1


@pytest.mark.parametrize("schema,setting", [
    ("personsim_scaling_run_config_v3", "lifelong"),
    ("unknown_run_config", "scaling"),
])
def test_scaling_schema_mismatch_fails_without_judge_calls(tmp_path, monkeypatch, schema, setting):
    persona = _persona(tmp_path)
    path = persona / "run_config.json"
    config = json.loads(path.read_text())
    config.update(schema_version=schema, setting=setting)
    path.write_text(json.dumps(config))
    client = _ScriptedJudge([True])
    with pytest.raises(ValueError, match="configuration.*mismatch"):
        _run(persona, monkeypatch, client)
    assert client.calls == []


class _ScriptedJudge:
    def __init__(self, primary: list[Any], secondary: list[Any] | None = None, *, fallback: Any = True) -> None:
        self.outputs = {PRIMARY: list(primary), SECONDARY: list(secondary or [])}
        self.fallback = fallback
        self.calls: list[tuple[str, str]] = []
        self.collected = 0
        self.lock = threading.Lock()

    def complete(self, role, messages, settings, metadata=None):
        task_id = (metadata or {})["task_id"]
        with self.lock:
            self.calls.append((settings.model, task_id))
            outputs = self.outputs[settings.model]
            value = outputs.pop(0) if outputs else self.fallback
        if isinstance(value, BaseException):
            raise value
        if value == "invalid":
            response = LLMResponse(content="not a JSON verdict")
        else:
            assert type(value) is bool
            response = LLMResponse(content=json.dumps({
                "schema_version": "personsim_evaluation_result_v1",
                "task_id": task_id,
                "check_failures": {"check_01": not value},
                "global_failures": {},
            }))
        with self.lock:
            self.collected += 1
        return response


def _fixture_judges(*, api_config: Path, primary: str, secondary: str | None):
    settings = RoleSettings(
        role="evaluator", model=primary, temperature=0.0, max_output_tokens=32768,
        timeout_seconds=180, max_retries=3, response_format_json=True,
    )
    return settings, replace(settings, model=secondary) if secondary else None


def _run(persona: Path, monkeypatch, client: _ScriptedJudge, **kwargs) -> dict[str, Any]:
    # Retry/accounting tests exercise the real evaluator with isolated settings;
    # credential resolution and all judge pins have their own integration tests.
    monkeypatch.setattr(posthoc, "_evaluator_roles", _fixture_judges)
    monkeypatch.setattr(posthoc, "OpenAICompatibleClient", lambda **_: client)
    monkeypatch.setattr(posthoc.time, "sleep", lambda *_: None)
    return posthoc.evaluate_persona(
        persona_dir=persona, api_config=persona.parent / "unused-api-config.md", concurrency=2, **kwargs,
    )


def _frozen_bytes(persona: Path) -> dict[str, bytes]:
    return {name: (persona / name).read_bytes() for name in (
        "run_config.json", "evaluation_inputs.jsonl", "interaction_results.jsonl", "summary.json",
    )}


def _private_error() -> tuple[RuntimeError, list[str]]:
    marker = uuid.uuid4().hex
    private = [f"generated-private-key-{marker}", f"https://generated-private-{marker}.invalid/v1", f"echoed-private-prompt-{marker}"]
    error = RuntimeError(" ".join(private))
    error.status_code = 429
    error.code = "rate_limit_exceeded"
    error.diagnostics = {
        "attempt_count": 2, "status_code": 429, "error_code": "rate_limit_exceeded",
        "api_key": private[0], "base_url": private[1], "prompt": private[2],
        "headers": {"Authorization": private[0]},
        "runtime": {"retry_count": 1, "body": " ".join(private)},
    }
    return error, private


@pytest.mark.parametrize("defect", [
    "missing_hash", "wrong_hash", "input_schema", "run_schema", "foreign_run",
    "foreign_persona", "nested_persona", "nested_task", "outer_index", "nested_index",
    "duplicate_inputs", "duplicate_selected", "duplicate_interactions", "interaction_run", "empty_transcript",
    "interaction_persona", "interaction_index", "interaction_transcript", "missing_interaction",
])
def test_frozen_binding_defects_fail_before_judge_construction(tmp_path, monkeypatch, defect):
    persona = _persona(tmp_path)
    inputs = _read_jsonl(persona / "evaluation_inputs.jsonl")
    interactions = _read_jsonl(persona / "interaction_results.jsonl")
    config = json.loads((persona / "run_config.json").read_text())
    if defect == "missing_hash":
        inputs[0].pop("evaluator_input_sha256")
    elif defect == "wrong_hash":
        inputs[0]["evaluator_input_sha256"] = "0" * 64
    elif defect == "input_schema":
        inputs[0]["schema_version"] = "unsupported-artificial-schema"
    elif defect == "run_schema":
        config["schema_version"] = "unsupported-artificial-schema"
    elif defect == "foreign_run":
        inputs[0]["run_id"] = "another-artificial-run"
    elif defect == "foreign_persona":
        inputs[0]["task_key"]["persona_id"] = "another-artificial-persona"
    elif defect == "nested_persona":
        inputs[0]["evaluator_input"]["persona_id"] = "another-artificial-persona"
    elif defect == "nested_task":
        inputs[0]["evaluator_input"]["task_id"] = "task_002"
    elif defect == "outer_index":
        inputs[0]["task_index"] = 2
    elif defect == "nested_index":
        inputs[0]["evaluator_input"]["task_index"] = 2
    elif defect == "duplicate_inputs":
        inputs.append(copy.deepcopy(inputs[0]))
    elif defect == "duplicate_selected":
        config["task_ids"].append(TASK)
    elif defect == "duplicate_interactions":
        interactions.append(copy.deepcopy(interactions[0]))
    elif defect == "interaction_run":
        interactions[0]["run_id"] = "another-artificial-run"
    elif defect == "interaction_persona":
        interactions[0]["task_key"]["persona_id"] = "another-artificial-persona"
    elif defect == "interaction_index":
        interactions[0]["task_index"] = 2
    elif defect == "interaction_transcript":
        interactions[0]["transcript"][0]["content"] = "different artificial observation"
    elif defect == "empty_transcript":
        inputs[0]["evaluator_input"]["current_transcript"] = []
        inputs[0]["evaluator_input_sha256"] = posthoc.AggregateLifelineRunner._json_sha256(inputs[0]["evaluator_input"])
        interactions[0]["transcript"] = []
    elif defect == "missing_interaction":
        interactions.clear()
    _write_jsonl(persona / "evaluation_inputs.jsonl", inputs)
    _write_jsonl(persona / "interaction_results.jsonl", interactions)
    (persona / "run_config.json").write_text(json.dumps(config))
    frozen = _frozen_bytes(persona)
    def forbidden(**kwargs):
        pytest.fail("invalid frozen identity must not construct a judge")
    monkeypatch.setattr(posthoc, "OpenAICompatibleClient", forbidden)
    with pytest.raises(ValueError):
        posthoc.evaluate_persona(persona_dir=persona, api_config=tmp_path / "unused.md", concurrency=2)
    assert _frozen_bytes(persona) == frozen
    assert not (persona / "evaluation_results.jsonl").exists()
    assert not (persona / "posthoc_summary.json").exists()


def test_rehashed_changed_input_cannot_reuse_a_cached_verdict(tmp_path, monkeypatch):
    persona = _persona(tmp_path)
    original = _run(persona, monkeypatch, _ScriptedJudge([True]))
    assert original["status"] == "complete"
    old_history = (persona / "evaluation_results.jsonl").read_bytes()
    inputs = _read_jsonl(persona / "evaluation_inputs.jsonl")
    interactions = _read_jsonl(persona / "interaction_results.jsonl")
    new_text = "new artificial observation explicitly selected for a new judgment"
    inputs[0]["evaluator_input"]["current_transcript"][0]["content"] = new_text
    inputs[0]["evaluator_input_sha256"] = posthoc.AggregateLifelineRunner._json_sha256(inputs[0]["evaluator_input"])
    interactions[0]["transcript"][0]["content"] = new_text
    _write_jsonl(persona / "evaluation_inputs.jsonl", inputs)
    _write_jsonl(persona / "interaction_results.jsonl", interactions)
    frozen = _frozen_bytes(persona)
    judge = _ScriptedJudge([False])
    with pytest.raises(ValueError, match="binding drift"):
        _run(persona, monkeypatch, judge)
    assert judge.calls == []
    assert (persona / "evaluation_results.jsonl").read_bytes() == old_history
    assert _frozen_bytes(persona) == frozen
    fresh = _run(persona, monkeypatch, judge, force=True)
    assert fresh["status"] == "complete" and fresh["pass"] == 0
    assert len(judge.calls) == 1
    assert (persona / "evaluation_results.jsonl").read_bytes().startswith(old_history)
    row = _read_jsonl(persona / "evaluation_results.jsonl")[-1]
    assert row["evaluator_input_sha256"] == inputs[0]["evaluator_input_sha256"]


@pytest.mark.parametrize("change", ["primary", "single_to_two", "secondary", "invalid_strategy"])
def test_cached_judge_policy_drift_requires_an_explicit_new_judgment(tmp_path, monkeypatch, change):
    two = change == "secondary"
    persona = _persona(tmp_path, two_judges=two)
    assert _run(persona, monkeypatch, _ScriptedJudge([True], [True] if two else None))["status"] == "complete"
    old = {name: (persona / name).read_bytes() for name in ("evaluation_results.jsonl", "posthoc_summary.json")}
    config = json.loads((persona / "run_config.json").read_text())
    if change == "primary":
        config["models"]["evaluator"] = "another-artificial-judge"
    elif change == "single_to_two":
        config["evaluation_strategy"] = "2plus1"
        config["evaluator_secondary_model"] = SECONDARY
    elif change == "secondary":
        config["evaluator_secondary_model"] = "another-artificial-secondary"
    else:
        config["evaluation_strategy"] = "unsupported-artificial-strategy"
    (persona / "run_config.json").write_text(json.dumps(config))
    client = _ScriptedJudge([False], [False])
    with pytest.raises(ValueError):
        _run(persona, monkeypatch, client)
    assert client.calls == []
    assert {name: (persona / name).read_bytes() for name in old} == old


def test_unbound_legacy_verdicts_require_force_and_keep_append_only_history(tmp_path, monkeypatch):
    persona = _persona(tmp_path)
    assert _run(persona, monkeypatch, _ScriptedJudge([True]))["status"] == "complete"
    history = _read_jsonl(persona / "evaluation_results.jsonl")
    history[0].pop("posthoc_judging")
    history[0].pop("posthoc_judging_sha256")
    _write_jsonl(persona / "evaluation_results.jsonl", history)
    old = (persona / "evaluation_results.jsonl").read_bytes()
    client = _ScriptedJudge([False])
    with pytest.raises(ValueError, match="binding drift"):
        _run(persona, monkeypatch, client)
    assert client.calls == []
    result = _run(persona, monkeypatch, client, force=True)
    assert result["pass"] == 0 and result["newly_evaluated"] == 1
    assert (persona / "evaluation_results.jsonl").read_bytes().startswith(old)


@pytest.mark.parametrize("field", ["run", "persona"])
def test_foreign_evaluation_history_is_rejected_even_with_force(tmp_path, monkeypatch, field):
    persona = _persona(tmp_path)
    row = _saved_row(persona, passed=True)
    if field == "run":
        row["run_id"] = "another-artificial-run"
    else:
        row["task_key"]["persona_id"] = "another-artificial-persona"
    _write_jsonl(persona / "evaluation_results.jsonl", [row])
    client = _ScriptedJudge([False])
    with pytest.raises(ValueError, match="identity mismatch"):
        _run(persona, monkeypatch, client, force=True)
    assert client.calls == []


@pytest.mark.parametrize("parameter", ["temperature", "max_output_tokens", "route"])
def test_cached_judgment_rejects_changed_effective_parameters(tmp_path, monkeypatch, parameter):
    persona = _persona(tmp_path)
    assert _run(persona, monkeypatch, _ScriptedJudge([True]))["status"] == "complete"
    old = (persona / "evaluation_results.jsonl").read_bytes()
    def changed_settings(**kwargs):
        primary, secondary = _fixture_judges(**kwargs)
        if parameter == "temperature":
            primary = replace(primary, temperature=0.1)
        elif parameter == "max_output_tokens":
            primary = replace(primary, max_output_tokens=1024)
        else:
            primary = replace(primary, base_url="https://different-artificial-route.invalid/v1")
        return primary, secondary
    monkeypatch.setattr(posthoc, "_evaluator_roles", changed_settings)
    def forbidden(**kwargs):
        pytest.fail("changed parameters must not reuse history or construct a judge")
    monkeypatch.setattr(posthoc, "OpenAICompatibleClient", forbidden)
    with pytest.raises(ValueError, match="binding drift"):
        posthoc.evaluate_persona(persona_dir=persona, api_config=tmp_path / "unused.md", concurrency=2)
    assert (persona / "evaluation_results.jsonl").read_bytes() == old


def test_credential_rotation_preserves_cache_without_publishing_credentials(tmp_path, monkeypatch):
    persona = _persona(tmp_path)
    assert _run(persona, monkeypatch, _ScriptedJudge([True]))["status"] == "complete"
    marker = uuid.uuid4().hex
    def changed_credentials(**kwargs):
        primary, secondary = _fixture_judges(**kwargs)
        return replace(primary, api_key=marker), secondary
    monkeypatch.setattr(posthoc, "_evaluator_roles", changed_credentials)
    def forbidden(**kwargs):
        pytest.fail("credential rotation does not require a new judgment")
    monkeypatch.setattr(posthoc, "OpenAICompatibleClient", forbidden)
    cached = posthoc.evaluate_persona(persona_dir=persona, api_config=tmp_path / "unused.md", concurrency=2)
    assert cached["skipped_complete"] and cached["evaluator_calls"] == 0
    assert marker not in (persona / "evaluation_results.jsonl").read_text()
    assert marker not in (persona / "posthoc_summary.json").read_text()


def test_force_model_change_appends_a_new_bound_verdict(tmp_path, monkeypatch):
    persona = _persona(tmp_path)
    assert _run(persona, monkeypatch, _ScriptedJudge([True]))["status"] == "complete"
    old = (persona / "evaluation_results.jsonl").read_bytes()
    config = json.loads((persona / "run_config.json").read_text())
    changed_model = "another-artificial-judge"
    config["models"]["evaluator"] = changed_model
    (persona / "run_config.json").write_text(json.dumps(config))
    client = _ScriptedJudge([])
    client.outputs[changed_model] = [False]
    result = _run(persona, monkeypatch, client, force=True)
    assert result["pass"] == 0 and result["evaluator_calls"] == 1
    assert (persona / "evaluation_results.jsonl").read_bytes().startswith(old)
    latest = _read_jsonl(persona / "evaluation_results.jsonl")[-1]
    assert latest["posthoc_judging"]["primary"]["model"] == changed_model


def test_voting_metadata_must_match_the_bound_judges(tmp_path, monkeypatch):
    persona = _persona(tmp_path, two_judges=True)
    assert _run(persona, monkeypatch, _ScriptedJudge([True], [True]))["status"] == "complete"
    rows = _read_jsonl(persona / "evaluation_results.jsonl")
    rows[-1]["evaluation_voting"]["secondary_model"] = "another-artificial-secondary"
    _write_jsonl(persona / "evaluation_results.jsonl", rows)
    client = _ScriptedJudge([False], [False])
    with pytest.raises(ValueError, match="binding drift"):
        _run(persona, monkeypatch, client)
    assert client.calls == []


def test_unbound_history_reports_a_safe_actionable_root_error(tmp_path, monkeypatch):
    persona = _persona(tmp_path)
    assert _run(persona, monkeypatch, _ScriptedJudge([True]))["status"] == "complete"
    rows = _read_jsonl(persona / "evaluation_results.jsonl")
    rows[0].pop("posthoc_judging_sha256")
    _write_jsonl(persona / "evaluation_results.jsonl", rows)
    result = posthoc.evaluate_root(root=tmp_path, api_config=tmp_path / "unused.md", concurrency=2, persona_workers=1)
    assert result[0]["status"] == "error" and result[0]["evaluator_calls"] == 0
    assert result[0]["reason"] == "history_binding_drift"
    assert result[0]["required_action"] == "rerun_with_force"


def test_existing_unresolved_single_retries_and_preserves_history(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path)
    old = _saved_row(persona, passed=None)
    # A history file need not already have a terminating newline.
    old_bytes = json.dumps(old).encode()
    (persona / "evaluation_results.jsonl").write_bytes(old_bytes)
    _write_jsonl(persona / "vote_results.jsonl", [{"historical_vote": True}])
    _write_jsonl(persona / "posthoc_failures.jsonl", [{"historical_failure": True}])
    _complete_summary(persona)
    frozen = _frozen_bytes(persona)
    client = _ScriptedJudge([RuntimeError("synthetic first-round failure"), True])

    result = _run(persona, monkeypatch, client, max_rounds=3)

    assert result["status"] == "complete"
    assert result["newly_evaluated"] == result["evaluated"] == result["evaluator_calls"] == 1
    assert result["failed_task_ids"] == []
    assert result["recovered_task_ids"] == [TASK]
    assert len(client.calls) == 2
    history = _read_jsonl(persona / "evaluation_results.jsonl")
    assert [row["evaluation"]["pass"] for row in history] == [None, None, True]
    assert history[0] == old
    assert (persona / "evaluation_results.jsonl").read_bytes().startswith(old_bytes)
    assert _read_jsonl(persona / "vote_results.jsonl")[0] == {"historical_vote": True}
    assert _read_jsonl(persona / "posthoc_failures.jsonl")[0] == {"historical_failure": True}
    summary = json.loads((persona / "posthoc_summary.json").read_text())
    assert summary["retry_rounds"] == 2
    assert summary["failed_task_ids"] == []
    assert summary["recovered_task_ids"] == [TASK]
    assert _frozen_bytes(persona) == frozen


def test_saved_and_current_unresolved_ties_retry_within_round_limit(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path, two_judges=True)
    old = _saved_row(persona, passed=None, two_judges=True)
    _write_jsonl(persona / "evaluation_results.jsonl", [old])
    _complete_summary(persona)
    error, private = _private_error()
    client = _ScriptedJudge([True, error, True], [False, True])

    result = _run(persona, monkeypatch, client, max_rounds=2)

    assert result["status"] == "complete"
    assert result["newly_evaluated"] == 1
    assert result["failed_task_ids"] == []
    assert result["recovered_task_ids"] == [TASK]
    assert result["evaluator_calls"] == client.collected == 4
    history = _read_jsonl(persona / "evaluation_results.jsonl")
    assert history[0] == old
    assert [row["evaluation"]["pass"] for row in history] == [None, None, True]
    assert history[1]["evaluation_voting"]["evaluation_call_count"] == 2
    assert history[1]["evaluation_voting"]["selected_vote"] is None
    assert history[2]["evaluation_voting"]["evaluation_call_count"] == 2
    assert len(_read_jsonl(persona / "vote_results.jsonl")) == 5
    failures = _read_jsonl(persona / "posthoc_failures.jsonl")
    assert failures[0]["stage"] == "tie"
    assert failures[0]["diagnostics"]["attempt_count"] == 2
    for name in ("posthoc_summary.json", "posthoc_failures.jsonl", "vote_results.jsonl"):
        assert all(value not in (persona / name).read_text() for value in private)


def test_failed_force_does_not_reuse_historical_verdict_and_can_recover(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path)
    old = _saved_row(persona, passed=True)
    _write_jsonl(persona / "evaluation_results.jsonl", [old])
    _complete_summary(persona)
    frozen = _frozen_bytes(persona)
    client = _ScriptedJudge([], fallback=RuntimeError("synthetic outage"))

    result = _run(persona, monkeypatch, client, force=True, max_rounds=2)

    assert result["status"] == "posthoc_incomplete"
    assert result["newly_evaluated"] == result["evaluated"] == result["pass"] == result["evaluator_calls"] == 0
    assert result["failed_task_ids"] == [TASK]
    assert result["recovered_task_ids"] == []
    assert len(client.calls) == 2
    history = _read_jsonl(persona / "evaluation_results.jsonl")
    assert history[0] == old
    assert [row["evaluation"]["pass"] for row in history] == [True, None, None]
    assert json.loads((persona / "posthoc_summary.json").read_text())["evaluated_task_count"] == 0
    task = _read_jsonl(persona / "task_results.jsonl")[0]
    assert task["evaluation"]["pass"] is None
    assert task["transcript"] == _read_jsonl(persona / "interaction_results.jsonl")[0]["transcript"]
    assert _frozen_bytes(persona) == frozen

    recovered = _run(persona, monkeypatch, _ScriptedJudge([True]), max_rounds=1)
    assert recovered["status"] == "complete"
    assert recovered["newly_evaluated"] == recovered["evaluator_calls"] == 1
    assert recovered["failed_task_ids"] == []
    assert recovered["recovered_task_ids"] == [TASK]
    assert len(_read_jsonl(persona / "posthoc_failures.jsonl")) == 2
    assert _read_jsonl(persona / "evaluation_results.jsonl")[0] == old


def test_terminal_structural_failures_exhaust_only_the_pinned_round_budget(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path)
    client = _ScriptedJudge([], fallback="invalid")

    result = _run(persona, monkeypatch, client, max_rounds=3)

    assert result["status"] == "posthoc_incomplete"
    assert result["evaluator_calls"] == client.collected == len(client.calls) == 6
    assert result["newly_evaluated"] == result["evaluated"] == 0
    assert result["failed_task_ids"] == [TASK]
    assert result["unresolved_tasks"] == 1
    assert result["recovered_task_ids"] == []
    assert len(_read_jsonl(persona / "evaluation_results.jsonl")) == 3
    assert [row["evaluation_call_count"] for row in _read_jsonl(persona / "vote_results.jsonl")] == [2, 2, 2]
    summary = json.loads((persona / "posthoc_summary.json").read_text())
    assert summary["retry_rounds"] == summary["max_rounds"] == 3
    assert summary["evaluator_calls"] == 6


@pytest.mark.parametrize("primary,secondary,expected,tie", [
    (["invalid", True], None, 2, False),
    (["invalid", True], [True], 3, False),
    ([True, True], [False], 3, True),
    (["invalid", True, "invalid", True], [False], 5, True),
])
def test_production_response_accounting_includes_structural_retries_once(
    tmp_path: Path, monkeypatch, primary, secondary, expected: int, tie: bool,
) -> None:
    persona = _persona(tmp_path, two_judges=secondary is not None)
    client = _ScriptedJudge(primary, secondary)

    result = _run(persona, monkeypatch, client, max_rounds=1)

    assert result["status"] == "complete"
    assert result["evaluator_calls"] == client.collected == len(client.calls) == expected
    row = _read_jsonl(persona / "evaluation_results.jsonl")[-1]
    assert row["evaluation_call_count"] == expected
    if secondary is not None:
        assert row["evaluation_voting"]["evaluation_call_count"] == expected
        assert row["evaluation_voting"]["tiebreak_called"] is tie
    assert sum(row["evaluation_call_count"] for row in _read_jsonl(persona / "vote_results.jsonl")) == expected
    assert json.loads((persona / "posthoc_summary.json").read_text())["evaluator_calls"] == expected


def test_response_before_transport_failure_is_still_collected(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path)
    error, private = _private_error()
    client = _ScriptedJudge(["invalid", error])

    result = _run(persona, monkeypatch, client, max_rounds=1)

    assert result["status"] == "posthoc_incomplete"
    assert result["evaluator_calls"] == client.collected == 1
    assert len(client.calls) == 2
    assert _read_jsonl(persona / "evaluation_results.jsonl")[-1]["evaluation_call_count"] == 1
    for name in ("posthoc_summary.json", "posthoc_failures.jsonl", "vote_results.jsonl", "evaluation_results.jsonl"):
        assert all(value not in (persona / name).read_text() for value in private)


def test_cached_complete_counts_selected_nested_verdicts_without_new_votes(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path, task_ids=(TASK, "task_002"), two_judges=True)
    client = _ScriptedJudge([True, False], [True, False])
    original = _run(persona, monkeypatch, client, max_rounds=1)
    assert original["status"] == "complete"
    assert original["pass"] == 1
    rows = _read_jsonl(persona / "evaluation_results.jsonl")
    rows.append(_saved_row(persona, passed=True, task_id="unselected-task"))
    _write_jsonl(persona / "evaluation_results.jsonl", rows)
    interactions = _read_jsonl(persona / "interaction_results.jsonl")
    extra = dict(interactions[0], task_key={"persona_id": persona.name, "task_id": "unselected-task"})
    _write_jsonl(persona / "interaction_results.jsonl", interactions + [extra])
    before = {name: (persona / name).read_bytes() for name in ("evaluation_results.jsonl", "vote_results.jsonl")}
    call_count = len(client.calls)

    cached = _run(persona, monkeypatch, client, max_rounds=1)

    assert cached["skipped_complete"] is True
    for name in ("tasks", "interactions", "evaluated", "pass", "first_vote_tasks", "tiebreak_tasks", "unresolved_tasks"):
        assert cached[name] == original[name]
    assert cached["newly_evaluated"] == cached["evaluator_calls"] == 0
    assert len(client.calls) == call_count
    assert {name: (persona / name).read_bytes() for name in before} == before


def test_cached_summary_cannot_substitute_an_unselected_verdict_for_a_missing_task(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path, task_ids=(TASK, "task_002"))
    _write_jsonl(persona / "evaluation_results.jsonl", [
        _saved_row(persona, passed=True),
        _saved_row(persona, passed=True, task_id="unselected-task"),
    ])
    _complete_summary(persona, 2)
    client = _ScriptedJudge([False])

    result = _run(persona, monkeypatch, client, max_rounds=1)

    assert result.get("skipped_complete") is not True
    assert result["status"] == "complete"
    assert result["evaluated"] == 2
    assert result["pass"] == result["newly_evaluated"] == result["evaluator_calls"] == 1
    assert client.calls == [(PRIMARY, "task_002")]


@pytest.mark.parametrize("mode", ["direct", "named_environment", "environment_only"])
def test_explicit_api_filename_uses_shared_credentials_without_changing_judge_pins(tmp_path: Path, monkeypatch, mode: str) -> None:
    directory = tmp_path / "api-fixture"
    directory.mkdir()
    explicit = directory / "custom-judge-route.md"
    marker = uuid.uuid4().hex
    key, url = f"generated-key-{marker}", f"https://generated-route-{marker}.invalid/v1"
    (directory / "api.local.md").write_text('[deepseek]\napi_key="test-0"\nbase_url="https://wrong-sibling.invalid/v1"\n')
    for name in ("CHATANYWHERE_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    if mode == "direct":
        values = ''.join(f'{name}={json.dumps(value)}\n' for name, value in {'api_key': key, 'base_url': url}.items())
    elif mode == "named_environment":
        monkeypatch.setenv("POSTHOC_FIXTURE_KEY", key)
        monkeypatch.setenv("POSTHOC_FIXTURE_URL", url)
        values = 'api_key_env="POSTHOC_FIXTURE_KEY"\nbase_url_env="POSTHOC_FIXTURE_URL"\n'
    else:
        monkeypatch.setenv("OPENAI_API_KEY", key)
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        values = ""
    explicit.write_text('[deepseek]\n' + values + 'model="do-not-change-pinned-model"\ntemperature=0.9\nmax_output_tokens=1\ntimeout_seconds=1\nmax_retries=99\n')
    calls = []
    resolver = posthoc.api_settings.resolve_api_credentials

    def recording_resolver(values, overrides=None):
        calls.append(dict(values))
        return resolver(values, overrides=overrides)

    monkeypatch.setattr(posthoc.api_settings, "resolve_api_credentials", recording_resolver)
    primary, secondary = posthoc._evaluator_roles(api_config=explicit, primary=PRIMARY, secondary=SECONDARY)

    assert len(calls) == 1
    assert calls[0]["model"] == "do-not-change-pinned-model"
    assert primary.model == PRIMARY and secondary.model == SECONDARY
    for settings in (primary, secondary):
        assert settings.api_key == key
        assert settings.base_url == url
        assert settings.temperature == 0.0
        assert settings.max_output_tokens == 32768
        assert settings.timeout_seconds == 180
        assert settings.max_retries == 3
        assert settings.response_format_json is True


@pytest.mark.parametrize("cli", [posthoc, run_posthoc])
def test_cli_default_config_is_repository_anchored(tmp_path: Path, monkeypatch, capsys, cli) -> None:
    invocation = tmp_path / "invocation"
    invocation.mkdir()
    monkeypatch.chdir(invocation)
    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        return [{"persona_id": "synthetic", "status": "complete", "evaluator_calls": 0}]

    monkeypatch.setattr(cli, "evaluate_root", evaluate)
    assert cli.main(["--root", str(tmp_path)]) == 0
    assert calls[0]["api_config"] == API_CONFIG_PATH
    assert calls[0]["api_config"].is_absolute()
    capsys.readouterr()


def _one_watcher_poll(monkeypatch) -> None:
    alive = iter([True, False])
    monkeypatch.setattr(run_posthoc_watcher, "_alive", lambda _: next(alive))
    monkeypatch.setattr(run_posthoc_watcher.time, "sleep", lambda *_: None)


def test_watcher_default_config_is_repository_anchored(tmp_path: Path, monkeypatch, capsys) -> None:
    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        return [{"persona_id": "synthetic", "status": "complete", "evaluator_calls": 0}]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_posthoc_watcher, "evaluate_root", evaluate)
    _one_watcher_poll(monkeypatch)
    assert run_posthoc_watcher.main(["--root", str(tmp_path), "--parent-pid", "123"]) == 0
    assert calls[0]["api_config"] == API_CONFIG_PATH
    capsys.readouterr()


@pytest.mark.parametrize("case", [
    "missing", "file", "empty", "input_directory", "missing_config", "empty_inputs",
    "invalid_inputs", "invalid_config", "unselected_inputs", "invalid_input_shape",
])
def test_invalid_roots_are_non_success_without_constructing_a_judge(tmp_path: Path, monkeypatch, case: str) -> None:
    root = tmp_path / "root"
    if case == "missing":
        pass
    elif case == "file":
        root.write_text("synthetic non-directory")
    elif case in {"empty", "input_directory"}:
        root.mkdir()
        if case == "input_directory":
            (root / "evaluation_inputs.jsonl").mkdir()
    else:
        root.mkdir()
        persona = _persona(root)
        if case == "missing_config":
            (persona / "run_config.json").unlink()
        elif case == "empty_inputs":
            (persona / "evaluation_inputs.jsonl").write_text("")
        elif case == "invalid_inputs":
            (persona / "evaluation_inputs.jsonl").write_text("not JSON")
        elif case == "invalid_config":
            (persona / "run_config.json").write_text("not JSON")
        elif case == "unselected_inputs":
            rows = _read_jsonl(persona / "evaluation_inputs.jsonl")
            rows[0]["task_key"]["task_id"] = "unselected-task"
            _write_jsonl(persona / "evaluation_inputs.jsonl", rows)
        else:
            rows = _read_jsonl(persona / "evaluation_inputs.jsonl")
            rows[0]["evaluator_input"] = {}
            _write_jsonl(persona / "evaluation_inputs.jsonl", rows)

    def forbidden_judge(**kwargs):
        pytest.fail("invalid frozen input must be rejected before constructing a judge")

    monkeypatch.setattr(posthoc, "OpenAICompatibleClient", forbidden_judge)
    results = posthoc.evaluate_root(root=root, api_config=tmp_path / "unused-api.md", concurrency=2, persona_workers=1)
    assert results
    assert all(row["status"] == "error" for row in results)
    assert sum(row["evaluator_calls"] for row in results) == 0


@pytest.mark.parametrize("cli", [posthoc, run_posthoc])
def test_cli_empty_results_cannot_succeed(tmp_path: Path, monkeypatch, capsys, cli) -> None:
    monkeypatch.setattr(cli, "evaluate_root", lambda **_: [])
    assert cli.main(["--root", str(tmp_path)]) == 1
    capsys.readouterr()


@pytest.mark.parametrize("cli", [posthoc, run_posthoc])
def test_cli_empty_root_reports_zero_calls_and_failure(tmp_path: Path, capsys, cli) -> None:
    assert cli.main(["--root", str(tmp_path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["personas"][0]["status"] == "error"
    assert payload["personas"][0]["evaluator_calls"] == 0


def test_watcher_empty_root_is_reported_and_cannot_succeed(tmp_path: Path, monkeypatch, capsys) -> None:
    _one_watcher_poll(monkeypatch)
    assert run_posthoc_watcher.main(["--root", str(tmp_path), "--parent-pid", "123"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] != "complete"
    assert payload["personas"] == payload["complete"] == payload["evaluator_calls"] == 0
    assert payload["errors"][0]["reason"] == "no_frozen_input_directories"


@pytest.mark.parametrize("two_judges", [False, True])
def test_private_first_vote_errors_are_safe_without_redacting_evidence(tmp_path: Path, monkeypatch, two_judges: bool) -> None:
    persona = _persona(tmp_path, two_judges=two_judges)
    error, private = _private_error()
    client = _ScriptedJudge([error], [True] if two_judges else None)
    frozen = _frozen_bytes(persona)

    result = _run(persona, monkeypatch, client, max_rounds=1)

    assert result["status"] == "posthoc_incomplete"
    assert result["failed_task_ids"] == [TASK]
    assert result["evaluator_calls"] == int(two_judges)
    failures = _read_jsonl(persona / "posthoc_failures.jsonl")
    assert failures[0]["error"] == "RuntimeError: HTTP 429: rate_limit_exceeded"
    assert failures[0]["diagnostics"] == {
        "attempt_count": 2, "status_code": 429, "error_code": "rate_limit_exceeded",
        "runtime": {"retry_count": 1},
    }
    texts = [json.dumps(result)] + [(persona / name).read_text() for name in (
        "posthoc_summary.json", "posthoc_failures.jsonl", "vote_results.jsonl", "evaluation_results.jsonl", "task_results.jsonl",
    )]
    assert all(value not in text for value in private for text in texts)
    assert _frozen_bytes(persona) == frozen
    assert _read_jsonl(persona / "task_results.jsonl")[0]["transcript"] == _read_jsonl(persona / "interaction_results.jsonl")[0]["transcript"]


def test_root_error_uses_allowlisted_diagnostics(tmp_path: Path, monkeypatch) -> None:
    _persona(tmp_path)
    error, private = _private_error()

    def fail(**kwargs):
        raise error

    monkeypatch.setattr(posthoc, "evaluate_persona", fail)
    results = posthoc.evaluate_root(root=tmp_path, api_config=tmp_path / "unused-api.md", concurrency=2, persona_workers=1)
    assert results[0]["status"] == "error"
    assert results[0]["evaluator_calls"] == 0
    assert results[0]["error_type"] == "RuntimeError"
    assert results[0]["diagnostics"]["attempt_count"] == 2
    assert all(value not in json.dumps(results) for value in private)


@pytest.mark.parametrize("cli", [posthoc, run_posthoc, run_posthoc_watcher])
def test_printed_root_exception_never_contains_private_body_or_prompt(tmp_path: Path, monkeypatch, capsys, cli) -> None:
    error, private = _private_error()

    def fail(**kwargs):
        raise error

    monkeypatch.setattr(cli, "evaluate_root", fail)
    arguments = ["--root", str(tmp_path)]
    if cli is run_posthoc_watcher:
        _one_watcher_poll(monkeypatch)
        arguments += ["--parent-pid", "123"]
    assert cli.main(arguments) == 1
    captured = capsys.readouterr()
    assert all(value not in captured.out + captured.err for value in private)
    payload = json.loads(captured.out)
    row = payload if cli is run_posthoc_watcher else payload["personas"][0]
    assert row["error"] == "RuntimeError: HTTP 429: rate_limit_exceeded"
    assert row["diagnostics"]["attempt_count"] == 2
    assert row["evaluator_calls"] == 0


def test_exception_summary_never_invokes_private_string_conversion(tmp_path: Path, monkeypatch) -> None:
    class PrivateRuntimeError(RuntimeError):
        def __str__(self):
            pytest.fail("exception bodies must not be stringified")

    persona = _persona(tmp_path)
    result = _run(persona, monkeypatch, _ScriptedJudge([PrivateRuntimeError("generated private body")]), max_rounds=1)
    assert result["status"] == "posthoc_incomplete"
    assert _read_jsonl(persona / "posthoc_failures.jsonl")[0]["error"] == "Exception"


def test_cached_summary_is_rebuilt_from_verified_evidence(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path, task_ids=(TASK, "task_002"))
    original = _run(persona, monkeypatch, _ScriptedJudge([True, False]))
    assert original["status"] == "complete"
    summary_path = persona / "posthoc_summary.json"
    expected = json.loads(summary_path.read_text(encoding="utf-8"))
    stale = dict(expected)
    stale.update({
        "run_id": "wrong-run",
        "evaluated_task_count": 0,
        "unresolved_tasks": 50,
        "status": "complete",
    })
    summary_path.write_text(json.dumps(stale), encoding="utf-8")
    client = _ScriptedJudge([])

    cached = _run(persona, monkeypatch, client)

    assert cached["status"] == "complete"
    assert cached["skipped_complete"] is True
    assert cached["evaluator_calls"] == 0
    assert client.calls == []
    repaired = json.loads(summary_path.read_text(encoding="utf-8"))
    for field in (
        "schema_version", "run_id", "persona_id", "setting", "status",
        "selected_task_count", "completed_task_count",
        "interaction_completed_task_count", "evaluated_task_count",
        "degraded_task_count", "evaluator_pass_rate", "interaction_success_rate",
        "failed_task_ids", "missing_input_task_ids",
        "missing_interaction_task_ids", "posthoc_judging",
        "posthoc_judging_sha256", "unresolved_tasks",
    ):
        assert repaired[field] == expected[field]
    assert repaired["run_id"] == "synthetic-run"
    assert repaired["evaluated_task_count"] == 2
    assert repaired["unresolved_tasks"] == 0
    assert repaired["evaluator_calls"] == 0


def test_cached_invalid_summary_json_is_rebuilt_without_judge_calls(tmp_path: Path, monkeypatch) -> None:
    persona = _persona(tmp_path)
    original = _run(persona, monkeypatch, _ScriptedJudge([True]))
    (persona / "posthoc_summary.json").write_text("{not-json", encoding="utf-8")
    client = _ScriptedJudge([])

    cached = _run(persona, monkeypatch, client)

    assert cached["status"] == "complete"
    assert cached["skipped_complete"] is True
    assert cached["evaluator_calls"] == 0
    assert json.loads((persona / "posthoc_summary.json").read_text())["run_id"] == "synthetic-run"

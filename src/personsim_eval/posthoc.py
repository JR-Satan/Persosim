"""Post-hoc evaluation over frozen run artifacts.

The run phase writes ``evaluation_inputs.jsonl`` as soon as an interaction is
complete.  This module consumes those immutable inputs later, in any order and
with configurable concurrency.  It never calls the tested agent or simulator.

Layout produced by the run phase::

    <persona>/run_config.json
    <persona>/interaction_results.jsonl
    <persona>/evaluation_inputs.jsonl
    <persona>/memory_records.jsonl

This pass appends attempts to ``evaluation_results.jsonl`` and writes
``task_results.jsonl`` and ``posthoc_summary.json``. The run-phase
``summary.json`` stays immutable; post-hoc status becomes ``complete`` only when
every selected task has a resolved current verdict.
"""
from __future__ import annotations

import argparse
import copy
import json
import queue
import re
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from . import config as api_settings
from .models import RoleSettings
from .paths import API_CONFIG_PATH, DATA_DIR, configure_tokenizer_cache
from .runtime_client import OpenAICompatibleClient
from .offline import OfflineChatClient
from .safe_diagnostics import safe_diagnostics, safe_error_details, safe_error_message


POSTHOC_JUDGING_SCHEMA_VERSION = "personsim_posthoc_judging_v1"
NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION = "personsim_native_scaling_preflight_v3"
_NATIVE_EVALUATION_POLICIES = {
    "single": "single_call_no_adjudication_v1",
    "2plus1": "independent_ds_kimi_votes_ds_tiebreak_v1",
}
_NATIVE_BINDING_FIELDS = (
    "native_scaling_preflight_schema_version",
    "native_scaling_preflight_sha256",
    "native_evaluation_policy",
    "native_evaluator_route_fingerprints",
)


def _history_binding_error() -> ValueError:
    error = ValueError("post-hoc history input/judge binding drift; use --force for an explicit new judgment")
    error.posthoc_reason = "history_binding_drift"
    return error


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"post-hoc requires a valid {label}")
    return value


def _artifact_identity(
    row: Any, *, run_id: str, persona_id: str, schema: str, label: str
) -> str:
    if not isinstance(row, dict) or row.get("schema_version") != schema:
        raise ValueError(f"post-hoc {label} schema mismatch")
    key = row.get("task_key")
    if (
        row.get("run_id") != run_id
        or not isinstance(key, dict)
        or key.get("persona_id") != persona_id
    ):
        raise ValueError(f"post-hoc {label} run/persona identity mismatch")
    task_id = _required_text(key.get("task_id"), f"{label} task identity")
    if type(row.get("task_index")) is not int or row["task_index"] < 1:
        raise ValueError(f"post-hoc {label} task index is invalid")
    return task_id


def _transcript_view(value: Any, *, label: str, allow_empty: bool = False) -> list[dict[str, str]]:
    if not isinstance(value, list) or (not value and not allow_empty) or any(
        not isinstance(turn, dict)
        or turn.get("role") not in {"user", "assistant"}
        or not isinstance(turn.get("content"), str)
        or not turn["content"].strip()
        for turn in value
    ):
        raise ValueError(f"post-hoc {label} transcript is invalid")
    return [{"role": turn["role"], "content": turn["content"]} for turn in value]


def _frozen_inputs(
    rows: list[Any], *, run_id: str, persona_id: str
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, int]]:
    inputs: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    indices: dict[str, int] = {}
    for row in rows:
        task_id = _artifact_identity(
            row, run_id=run_id, persona_id=persona_id,
            schema="personsim_frozen_evaluator_input_v1", label="frozen input",
        )
        if task_id in inputs:
            raise ValueError("post-hoc frozen input contains a duplicate task identity")
        value = row.get("evaluator_input")
        if (
            not isinstance(value, dict)
            or value.get("persona_id") != persona_id
            or value.get("task_id") != task_id
            or type(value.get("task_index")) is not int
            or value["task_index"] != row["task_index"]
            or not isinstance(value.get("checks"), list)
            or not isinstance(value.get("retrieval_diagnostics"), dict)
            or not isinstance(value["retrieval_diagnostics"].get("memory_checks"), dict)
        ):
            raise ValueError("post-hoc frozen evaluator input identity or shape mismatch")
        _transcript_view(value.get("current_transcript"), label="frozen input")
        digest = AggregateLifelineRunner._json_sha256(value)
        if row.get("evaluator_input_sha256") != digest:
            raise ValueError("post-hoc frozen evaluator input SHA-256 mismatch")
        inputs[task_id], hashes[task_id], indices[task_id] = value, digest, row["task_index"]
    return inputs, hashes, indices


def _interaction_inventory(
    rows: list[Any], *, run_id: str, persona_id: str,
) -> dict[str, dict[str, Any]]:
    inventory: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = _artifact_identity(
            row, run_id=run_id, persona_id=persona_id,
            schema="personsim_task_run_v1", label="interaction",
        )
        if task_id in inventory:
            raise ValueError("post-hoc interactions contain a duplicate task identity")
        _transcript_view(row.get("transcript"), label="interaction", allow_empty=row.get("degraded") is True)
        inventory[task_id] = row
    return inventory


def _judging_fingerprint(
    *, strategy: str, primary: RoleSettings,
    secondary: RoleSettings | None, offline: bool,
) -> dict[str, Any]:
    """Bind verdicts to public judge settings; never store credentials/routes."""
    def settings(value: RoleSettings | None) -> dict[str, Any] | None:
        if value is None:
            return None
        return {
            "model": value.model, "temperature": value.temperature,
            "max_output_tokens": value.max_output_tokens,
            "timeout_seconds": value.timeout_seconds, "max_retries": value.max_retries,
            "response_format_json": value.response_format_json,
            "route_sha256": AggregateLifelineRunner._json_sha256(value.base_url),
        }
    return {
        "schema_version": POSTHOC_JUDGING_SCHEMA_VERSION,
        "strategy": strategy, "primary": settings(primary), "secondary": settings(secondary),
        "offline": offline, "seed": 0,
    }


def _canonical_route_fingerprint(base_url: str) -> str:
    """Use the native preflight's full-route hash without publishing the URL."""
    from integration.api_routing import _public_endpoint

    return _public_endpoint(base_url)


def _is_native_scaling_config(run_config: dict[str, Any]) -> bool:
    return run_config.get("setting") == "scaling" and (
        run_config.get("schema_version") == "personsim_run_config_v2"
        or "native_protocol" in run_config
        or "memory_system" in run_config
    )


def is_native_k2_run_config(run_config: dict[str, Any]) -> bool:
    """Return whether this is the constrained native K=2 artifact contract."""
    return (
        _is_native_scaling_config(run_config)
        and type(run_config.get("peer_k")) is int
        and run_config["peer_k"] == 2
    )


def _approved_native_evaluator_routes(run_config: dict[str, Any]) -> dict[str, Any]:
    specific = run_config.get("evaluator_route_fingerprints")
    generic = run_config.get("route_fingerprints")
    if specific is not None and generic is not None:
        selected = {
            key: generic.get(key) for key in ("evaluator", "evaluator_secondary")
        }
        if specific != selected:
            raise ValueError("native Scaling K=2 evaluator route bindings disagree")
    routes = specific if specific is not None else generic
    if not isinstance(routes, dict):
        raise ValueError("native Scaling K=2 requires validated evaluator route fingerprints")
    return {
        "evaluator": routes.get("evaluator"),
        "evaluator_secondary": routes.get("evaluator_secondary"),
    }


def native_k2_judging_binding(
    run_config: dict[str, Any], *, strategy: str
) -> dict[str, Any]:
    """Validate and return the preflight identity bound into every K=2 verdict.

    The native run phase records these values only after its no-call preflight
    validator approves the complete execution plan.  Post-hoc judging must not
    silently turn a missing or incomplete native artifact into an ordinary run.
    """
    if not is_native_k2_run_config(run_config):
        raise ValueError("native Scaling K=2 run configuration is required")
    if strategy not in _NATIVE_EVALUATION_POLICIES:
        raise ValueError("native Scaling K=2 evaluation strategy is invalid")
    configured_strategy = run_config.get("evaluation_strategy") or "single"
    if configured_strategy != strategy:
        raise ValueError("native Scaling K=2 evaluation strategy drift")
    schema = run_config.get("scaling_preflight_schema_version")
    sha256 = run_config.get("scaling_preflight_sha256")
    if schema != NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION:
        raise ValueError("native Scaling K=2 requires its validated preflight schema")
    if not isinstance(sha256, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", sha256) is None:
        raise ValueError("native Scaling K=2 requires its validated preflight SHA256")
    policy = run_config.get("evaluation_policy")
    if policy != _NATIVE_EVALUATION_POLICIES[strategy]:
        raise ValueError("native Scaling K=2 evaluation policy is missing or drifted")
    routes = _approved_native_evaluator_routes(run_config)
    for role in ("evaluator", "evaluator_secondary"):
        value = routes[role]
        required = role == "evaluator" or strategy == "2plus1"
        if required and (
            not isinstance(value, str)
            or re.fullmatch(r"route-sha256:[0-9a-f]{64}", value) is None
        ):
            raise ValueError(f"native Scaling K=2 requires the approved {role} route")
        if not required and value is not None:
            raise ValueError("native single-judge Scaling K=2 forbids a secondary route")
    return {
        "native_scaling_preflight_schema_version": schema,
        "native_scaling_preflight_sha256": sha256,
        "native_evaluation_policy": policy,
        "native_evaluator_route_fingerprints": routes,
    }


def _validate_native_k2_routes(
    run_config: dict[str, Any],
    *,
    primary: RoleSettings,
    secondary: RoleSettings | None,
    strategy: str,
) -> None:
    approved = _approved_native_evaluator_routes(run_config)
    current = {
        "evaluator": _canonical_route_fingerprint(str(primary.base_url or "")),
        "evaluator_secondary": (
            _canonical_route_fingerprint(str(secondary.base_url or ""))
            if secondary is not None else None
        ),
    }
    for role in ("evaluator", "evaluator_secondary"):
        if current[role] != approved[role]:
            raise ValueError(f"native Scaling K=2 evaluator route drift: {role}")
    if (strategy == "2plus1") != (secondary is not None):
        raise ValueError("native Scaling K=2 evaluator route inventory drift")


def native_k2_binding_matches(
    run_config: dict[str, Any], judging: dict[str, Any], *, strategy: str
) -> bool:
    """Check a summary/history fingerprint against its native run contract."""
    try:
        expected = native_k2_judging_binding(run_config, strategy=strategy)
    except (TypeError, ValueError):
        return False
    return all(judging.get(field) == expected[field] for field in _NATIVE_BINDING_FIELDS)


def _history_binding_matches(
    row: dict[str, Any], *, input_hash: str, judging: dict[str, Any], task_index: int,
) -> bool:
    voting = row.get("evaluation_voting")
    if judging["strategy"] == "2plus1":
        if (
            not isinstance(voting, dict)
            or voting.get("strategy") != "2plus1"
            or voting.get("primary_model") != judging["primary"]["model"]
            or voting.get("secondary_model") != judging["secondary"]["model"]
        ):
            return False
    elif voting is not None:
        return False
    return (
        row.get("task_index") == task_index
        and row.get("evaluator_input_sha256") == input_hash
        and row.get("posthoc_judging") == judging
        and row.get("posthoc_judging_sha256") == AggregateLifelineRunner._json_sha256(judging)
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _latest_by_task(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in rows:
        task_id = str((row.get("task_key") or {}).get("task_id") or "")
        if task_id not in latest:
            order.append(task_id)
        latest[task_id] = row
    return [latest[task_id] for task_id in order if task_id]


def _has_resolved_verdict(row: dict[str, Any] | None) -> bool:
    evaluation = (row or {}).get("evaluation")
    return isinstance(evaluation, dict) and type(evaluation.get("pass")) is bool


def _voting_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    voting = [
        row.get("evaluation_voting") or {}
        for row in rows
        if (row.get("evaluation_voting") or {}).get("strategy") == "2plus1"
    ]
    return {
        "first_vote_tasks": len(voting),
        "tiebreak_tasks": sum(bool(row.get("tiebreak_called")) for row in voting),
    }


def _build_posthoc_summary(
    *,
    task_rows: list[dict[str, Any]],
    voting_rows: list[dict[str, Any]],
    run_id: str,
    persona_id: str,
    run_setting: str,
    task_ids: tuple[str, ...],
    judging: dict[str, Any],
    judging_hash: str,
    interaction_completed_task_count: int,
    status: str,
    unresolved_task_ids: list[str],
    missing_input_task_ids: list[str],
    missing_interaction_task_ids: list[str],
    recovered_task_ids: list[str],
    evaluator_calls: int,
    rounds_run: int,
    max_rounds: int,
) -> dict[str, Any]:
    """Build the post-hoc summary solely from current frozen evidence.

    This is used both after a new judging pass and by the cache branch.  A
    pre-existing summary file is never copied forward: its run identity,
    counts, unresolved inventory and judge bindings are all reconstructed from
    the verified run config and current verdict history.
    """
    proxy = SimpleNamespace(
        config=SimpleNamespace(
            run_id=run_id,
            persona_id=persona_id,
            task_ids=task_ids,
        )
    )
    summary = AggregateLifelineRunner._summary(
        proxy,
        task_rows,
        status=status,
        interaction_completed_task_count=interaction_completed_task_count,
    )
    evaluated = [row for row in task_rows if _has_resolved_verdict(row)]
    summary["setting"] = run_setting
    summary["posthoc_judging"] = judging
    summary["posthoc_judging_sha256"] = judging_hash
    summary["evaluation_deferred"] = False
    summary["evaluated_task_count"] = len(evaluated)
    summary["evaluator_pass_rate"] = (
        sum(row["evaluation"].get("pass") is True for row in evaluated)
        / len(evaluated)
        if evaluated
        else None
    )
    summary["failed_task_ids"] = list(unresolved_task_ids)
    summary["recovered_task_ids"] = list(recovered_task_ids)
    summary["missing_input_task_ids"] = list(missing_input_task_ids)
    summary["missing_interaction_task_ids"] = list(missing_interaction_task_ids)
    summary["retry_rounds"] = rounds_run
    summary["max_rounds"] = max(1, max_rounds)
    summary["evaluator_calls"] = evaluator_calls
    summary.update(_voting_counts(voting_rows))
    summary["unresolved_tasks"] = len(unresolved_task_ids)
    return summary


class _VoteFailure(Exception):
    """Keep collected responses when a later structural retry raises."""

    def __init__(self, error: Exception, responses: list[Any]) -> None:
        super().__init__("posthoc_vote_failed")
        self.error = error
        self.responses = responses


def _error_fields(error: BaseException) -> dict[str, Any]:
    if isinstance(error, _VoteFailure):
        error = error.error
    details = safe_error_details(error)
    return {
        "error_type": details["exception_type"],
        "error": safe_error_message(error),
        **safe_diagnostics(details),
        "diagnostics": safe_diagnostics(details.get("diagnostics")),
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    # Keep prior attempts byte-for-byte, including a final line without a newline.
    needs_newline = False
    if path.is_file() and path.stat().st_size:
        with path.open("rb") as handle:
            handle.seek(-1, 2)
            needs_newline = handle.read(1) != b"\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        if needs_newline:
            handle.write("\n")
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _evaluator_roles(
    *, api_config: Path, primary: str, secondary: str | None
) -> tuple[RoleSettings, RoleSettings | None]:
    config = api_settings.parse_markdown_api_config(api_config.expanduser().resolve())
    api_key, base_url = api_settings.resolve_api_credentials(
        {
            **(config.get("global") or {}),
            **(config.get("generation") or {}),
            **(config.get("deepseek") or {}),
        }
    )
    primary_settings = RoleSettings(
        role="evaluator",
        model=primary,
        temperature=0.0,
        max_output_tokens=32768,
        timeout_seconds=180,
        max_retries=3,
        api_key=api_key,
        base_url=base_url,
        response_format_json=True,
    )
    secondary_settings = (
        replace(primary_settings, model=secondary) if secondary else None
    )
    return primary_settings, secondary_settings


def _first_vote(
    runner: AggregateLifelineRunner,
    *,
    settings: RoleSettings,
    persona_id: str,
    task_id: str,
    evaluator_input: dict[str, Any],
) -> tuple[dict[str, Any], list[Any]]:
    collected: list[Any] = []

    class VoteClient:
        def complete(self, *args: Any, **kwargs: Any) -> Any:
            response = runner.client.complete(*args, **kwargs)
            collected.append(response)
            return response

    # Each concurrent vote gets its own collector, not a shared mutable client.
    vote_runner = copy.copy(runner)
    vote_runner.client = VoteClient()
    try:
        return vote_runner._evaluate_frozen_input(
            key=(persona_id, task_id),
            evaluator_input=copy.deepcopy(evaluator_input),
            evaluator_settings=settings,
        )
    except Exception as error:
        raise _VoteFailure(error, collected) from None


def _evaluation_row(
    runner: AggregateLifelineRunner,
    *,
    persona_id: str,
    task_id: str,
    evaluator_input: dict[str, Any],
    evaluation: dict[str, Any],
    responses: list[Any],
    voting: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = {
        "schema_version": "personsim_async_evaluation_v1",
        "run_id": runner.config.run_id,
        "task_key": {"persona_id": persona_id, "task_id": task_id},
        "task_index": evaluator_input["task_index"],
        "evaluation": evaluation,
        "evaluation_call_count": len(responses),
        "token_usage": runner._usage_by_role(
            [("evaluator", response) for response in responses]
        ),
        "evaluator_input_sha256": runner._json_sha256(evaluator_input),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if voting is not None:
        result["evaluation_voting"] = voting
    return result


def _evaluate_two_stage_async(
    runner: AggregateLifelineRunner,
    *,
    persona_id: str,
    task_id: str,
    evaluator_input: dict[str, Any],
    primary_settings: RoleSettings,
    secondary_settings: RoleSettings | None,
    executor: ThreadPoolExecutor,
) -> dict[str, Any]:
    """Primary and secondary vote independently; primary breaks only a tie.

    Both first votes are launched before either result is awaited, so the
    secondary model is not serially gated behind the primary model.
    """
    primary_future = executor.submit(
        _first_vote,
        runner,
        settings=primary_settings,
        persona_id=persona_id,
        task_id=task_id,
        evaluator_input=evaluator_input,
    )
    secondary_future = None
    if secondary_settings is not None:
        secondary_future = executor.submit(
            _first_vote,
            runner,
            settings=secondary_settings,
            persona_id=persona_id,
            task_id=task_id,
            evaluator_input=evaluator_input,
        )
    primary_eval, primary_responses = primary_future.result()
    if secondary_future is None:
        return _evaluation_row(
            runner,
            persona_id=persona_id,
            task_id=task_id,
            evaluator_input=evaluator_input,
            evaluation=primary_eval,
            responses=primary_responses,
        )
    secondary_eval, secondary_responses = secondary_future.result()
    evaluations = [primary_eval, secondary_eval]
    responses = list(primary_responses) + list(secondary_responses)
    votes = [
        {"vote": 1, "model": primary_settings.model, "pass": primary_eval.get("pass"),
         "structural_error": primary_eval.get("structural_error")},
        {"vote": 2, "model": secondary_settings.model, "pass": secondary_eval.get("pass"),
         "structural_error": secondary_eval.get("structural_error")},
    ]
    selected = 0 if primary_eval.get("pass") is not None and primary_eval.get("pass") == secondary_eval.get("pass") else None
    tiebreak_called = selected is None and primary_eval.get("pass") is not None and secondary_eval.get("pass") is not None
    if tiebreak_called:
        tie_eval, tie_responses = _first_vote(
            runner,
            settings=primary_settings,
            persona_id=persona_id,
            task_id=task_id,
            evaluator_input=evaluator_input,
        )
        evaluations.append(tie_eval)
        responses.extend(tie_responses)
        votes.append(
            {"vote": 3, "model": primary_settings.model, "pass": tie_eval.get("pass"),
             "structural_error": tie_eval.get("structural_error")}
        )
        for candidate in (True, False):
            matching = [i for i, value in enumerate(evaluations) if value.get("pass") is candidate]
            if len(matching) >= 2:
                selected = matching[0]
                break
    if selected is None:
        chosen = dict(evaluations[0])
        chosen.update(
            {
                "pass": None,
                "failures": {},
                "check_failures": {},
                "global_failures": {},
                "structural_error": "two_plus_one_voting_unresolved",
            }
        )
    else:
        chosen = evaluations[selected]
    audit = {
        "strategy": "2plus1",
        "primary_model": primary_settings.model,
        "secondary_model": secondary_settings.model,
        "votes": votes,
        "tiebreak_called": tiebreak_called,
        "selected_vote": selected + 1 if selected is not None else None,
        "evaluation_call_count": len(responses),
    }
    return _evaluation_row(
        runner,
        persona_id=persona_id,
        task_id=task_id,
        evaluator_input=evaluator_input,
        evaluation=chosen,
        responses=responses,
        voting=audit,
    )


def evaluate_persona(
    *,
    persona_dir: Path,
    api_config: Path,
    concurrency: int,
    force: bool = False,
    max_rounds: int = 3,
    offline: bool = False,
    scaling_preflight_path: Path | None = None,
    pool_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one persona directory and return a compact status record."""
    config_path = persona_dir / "run_config.json"
    inputs_path = persona_dir / "evaluation_inputs.jsonl"
    if not config_path.is_file() or not inputs_path.is_file():
        raise FileNotFoundError(
            f"post-hoc requires run_config.json and evaluation_inputs.jsonl: {persona_dir}"
        )
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(run_config, dict) or run_config.get("schema_version") not in {
        "personsim_run_config_v2", "personsim_scaling_run_config_v3",
    }:
        raise ValueError("post-hoc run configuration schema mismatch")
    run_setting = run_config.get("setting", "lifelong")
    if (run_setting not in {"lifelong", "scaling"}
            or (run_config["schema_version"] == "personsim_scaling_run_config_v3"
                and run_setting != "scaling")):
        raise ValueError("post-hoc Scaling run configuration setting mismatch")
    run_id = _required_text(run_config.get("run_id"), "run identity")
    persona_id = _required_text(run_config.get("persona_id"), "persona identity")
    selected = run_config.get("task_ids")
    if not isinstance(selected, list) or not selected:
        raise ValueError("post-hoc run configuration has no valid task inventory")
    task_ids = tuple(_required_text(task_id, "selected task identity") for task_id in selected)
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("post-hoc run configuration contains duplicate selected tasks")
    strategy = run_config.get("evaluation_strategy") or "single"
    if strategy not in {"single", "2plus1"}:
        raise ValueError("post-hoc evaluation strategy must be single or 2plus1")
    models = run_config.get("models")
    if not isinstance(models, dict):
        raise ValueError("post-hoc run configuration has no model inventory")
    primary = _required_text(models.get("evaluator"), "evaluator model")
    secondary = run_config.get("evaluator_secondary_model")
    if strategy == "2plus1":
        secondary = _required_text(secondary, "secondary evaluator model")
    elif secondary is not None:
        raise ValueError("single-judge post-hoc configuration must not select a secondary model")

    native_k2 = _is_native_scaling_config(run_config) and run_config.get("peer_k") == 2
    native_binding: dict[str, Any] = {}
    if native_k2:
        if scaling_preflight_path is None or pool_manifest_path is None:
            raise ValueError(
                "native Scaling K=2 post-hoc requires --scaling-preflight and --pool-manifest"
            )
        from integration.scaling_preflight import validate_scaling_preflight_artifact

        validated_preflight = validate_scaling_preflight_artifact(
            scaling_preflight_path=scaling_preflight_path,
            pool_manifest_path=pool_manifest_path,
            memory_system=str(run_config.get("memory_system") or ""),
            target_user_id=persona_id,
            peer_k=int(run_config["peer_k"]),
            run_config=run_config,
            evaluation_strategy=strategy,
        )
        native_binding = native_k2_judging_binding(run_config, strategy=strategy)
        if (
            native_binding["native_scaling_preflight_sha256"]
            != validated_preflight.sha256
        ):
            raise ValueError("native Scaling K=2 validated preflight identity mismatch")

    input_by_task, input_hashes, input_indices = _frozen_inputs(
        _read_jsonl(inputs_path), run_id=run_id, persona_id=persona_id,
    )
    if not any(task_id in input_by_task for task_id in task_ids):
        raise ValueError("post-hoc requires valid selected frozen evaluator inputs")
    interaction_inventory = _interaction_inventory(
        _read_jsonl(persona_dir / "interaction_results.jsonl"),
        run_id=run_id, persona_id=persona_id,
    )
    interactions_by_task = {
        task_id: row for task_id, row in interaction_inventory.items()
        if row.get("degraded") is not True and task_id in task_ids
    }
    for task_id in task_ids:
        if task_id not in input_by_task:
            continue
        interaction = interactions_by_task.get(task_id)
        if interaction is None:
            raise ValueError("post-hoc frozen input is missing its completed interaction")
        if interaction["task_index"] != input_indices[task_id]:
            raise ValueError("post-hoc frozen input and interaction task indices differ")
        if _transcript_view(interaction["transcript"], label="interaction") != _transcript_view(
            input_by_task[task_id]["current_transcript"], label="frozen input",
        ):
            raise ValueError("post-hoc frozen input differs from its interaction transcript")

    primary_settings, secondary_settings = _evaluator_roles(
        api_config=api_config, primary=primary, secondary=secondary,
    )
    if native_k2:
        _validate_native_k2_routes(
            run_config,
            primary=primary_settings,
            secondary=secondary_settings,
            strategy=strategy,
        )
    judging = _judging_fingerprint(
        strategy=strategy, primary=primary_settings, secondary=secondary_settings, offline=offline,
    )
    judging.update(native_binding)
    judging_hash = AggregateLifelineRunner._json_sha256(judging)
    evaluation_path = persona_dir / "evaluation_results.jsonl"
    history = _read_jsonl(evaluation_path)
    for row in history:
        _artifact_identity(
            row, run_id=run_id, persona_id=persona_id,
            schema="personsim_async_evaluation_v1", label="evaluation history",
        )
        if not isinstance(row.get("evaluation"), dict):
            raise ValueError("post-hoc evaluation history has an invalid verdict object")
    existing = _latest_by_task(history)
    existing_by_task = {
        row["task_key"]["task_id"]: row for row in existing
    }
    if not force:
        for task_id in task_ids:
            if task_id not in input_by_task or task_id not in existing_by_task:
                continue
            if not _history_binding_matches(
                existing_by_task[task_id], input_hash=input_hashes[task_id],
                judging=judging, task_index=input_indices[task_id],
            ):
                raise _history_binding_error()
    existing_posthoc = persona_dir / "posthoc_summary.json"
    if not force:
        if (
            len(interactions_by_task) == len(task_ids)
            and all(task_id in existing_by_task for task_id in task_ids)
            and all(_has_resolved_verdict(existing_by_task[task_id]) for task_id in task_ids)
            and all(task_id in input_by_task for task_id in task_ids)
        ):
            selected_rows = [existing_by_task[task_id] for task_id in task_ids]
            # A cached verdict avoids provider calls, not artifact materialization
            # or summary validation. Rebuild both the merged task inventory and
            # the summary from the verified current evidence so stale run
            # identities, counts, unresolved fields or completion flags cannot
            # survive a cache hit.
            task_rows = AggregateLifelineRunner._merge_async_results(
                selected=[(persona_id, task_id) for task_id in task_ids],
                interactions=list(interactions_by_task.values()),
                evaluations=selected_rows,
            )
            (persona_dir / "task_results.jsonl").write_text(
                "".join(
                    json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
                    for value in task_rows
                ),
                encoding="utf-8",
            )
            summary = _build_posthoc_summary(
                task_rows=task_rows,
                voting_rows=selected_rows,
                run_id=run_id,
                persona_id=persona_id,
                run_setting=run_setting,
                task_ids=task_ids,
                judging=judging,
                judging_hash=judging_hash,
                interaction_completed_task_count=len(interactions_by_task),
                status="complete",
                unresolved_task_ids=[],
                missing_input_task_ids=[],
                missing_interaction_task_ids=[],
                recovered_task_ids=[],
                evaluator_calls=0,
                rounds_run=0,
                max_rounds=max_rounds,
            )
            (persona_dir / "posthoc_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return {
                "persona_id": persona_id,
                "status": "complete",
                "tasks": len(task_ids),
                "interactions": len(interactions_by_task),
                "evaluated": len(selected_rows),
                "pass": sum(row["evaluation"].get("pass") is True for row in selected_rows),
                "newly_evaluated": 0,
                "evaluator_calls": 0,
                "failed_task_ids": [],
                "recovered_task_ids": [],
                **_voting_counts(selected_rows),
                "unresolved_tasks": 0,
                "skipped_complete": True,
            }

    needs = [
        task_id
        for task_id in task_ids
        if task_id in input_by_task
        and (force or not _has_resolved_verdict(existing_by_task.get(task_id)))
    ]
    runner = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=persona_dir.parent,
            run_id=run_id,
            persona_id=persona_id,
            task_ids=task_ids,
            evaluation_strategy=strategy,
            evaluator_secondary_model=str(secondary) if secondary else None,
            evaluation_workers=1,
        ),
        client=(OfflineChatClient(seed=0) if offline else OpenAICompatibleClient(seed=0)),
        role_settings={
            "tested_agent": RoleSettings(role="tested_agent"),
            "user_simulator": RoleSettings(role="user_simulator"),
            "evaluator": primary_settings,
        },
        secondary_evaluator_settings=secondary_settings,
    )
    # A forced attempt starts without a current verdict. Historical rows remain
    # in the append-only evidence file, but cannot complete this invocation.
    current_rows_by_task = {} if force else {
        task_id: row for task_id, row in existing_by_task.items() if task_id in task_ids
    }
    rows_lock = threading.Lock()
    state_lock = threading.Lock()
    vote_lock = threading.Lock()
    failures: list[dict[str, Any]] = []
    failure_path = persona_dir / "posthoc_failures.jsonl"
    vote_path = persona_dir / "vote_results.jsonl"
    for path in (evaluation_path, vote_path, failure_path):
        path.touch(exist_ok=True)
    evaluator_calls = 0
    recovered_candidates = {
        task_id for task_id in needs
        if task_id in existing_by_task and not _has_resolved_verdict(existing_by_task[task_id])
    }
    state: dict[str, dict[str, Any]] = {}

    def record_failure(task_id: str, model: str, stage: str, error: BaseException) -> None:
        record = {
            "task_id": task_id,
            "model": model,
            "stage": stage,
            "round": round_index,
            **_error_fields(error),
        }
        with vote_lock:
            failures.append(record)
            _append_jsonl(failure_path, record)

    def append_vote(
        *,
        task_id: str,
        model: str,
        stage: str,
        evaluation: dict[str, Any],
        response_count: int,
        started_at: str,
        finished_at: str,
        duration_ms: int,
    ) -> None:
        nonlocal evaluator_calls
        record = {
            "schema_version": "personsim_posthoc_vote_v1",
            "run_id": run_id,
            "persona_id": persona_id,
            "task_id": task_id,
            "model": model,
            "stage": stage,
            "pass": evaluation.get("pass"),
            "structural_error": evaluation.get("structural_error"),
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_ms": duration_ms,
            "evaluation_call_count": response_count,
            "diagnostics": safe_diagnostics(evaluation.get("diagnostics")),
        }
        with vote_lock:
            evaluator_calls += response_count
            _append_jsonl(vote_path, record)

    def save_final(task_id: str, payload: dict[str, Any]) -> None:
        with rows_lock:
            payload["posthoc_round"] = round_index
            payload["posthoc_judging"] = copy.deepcopy(judging)
            payload["posthoc_judging_sha256"] = judging_hash
            current_rows_by_task[task_id] = payload
            _append_jsonl(evaluation_path, payload)

    def make_row(
        *,
        task_id: str,
        selected_eval: dict[str, Any],
        responses: list[Any],
        votes: list[dict[str, Any]],
        tiebreak_called: bool,
        selected_vote: int | None,
    ) -> dict[str, Any]:
        return _evaluation_row(
            runner,
            persona_id=persona_id,
            task_id=task_id,
            evaluator_input=input_by_task[task_id],
            evaluation=selected_eval,
            responses=responses,
            voting={
                "strategy": "2plus1",
                "primary_model": primary_settings.model,
                "secondary_model": secondary_settings.model,
                "votes": votes,
                "tiebreak_called": tiebreak_called,
                "selected_vote": selected_vote,
                "evaluation_call_count": len(responses),
            },
        )

    def finalize_if_ready(task_id: str) -> None:
        schedule_tie = False
        payload = None
        with state_lock:
            entry = state.get(task_id) or {}
            ds = entry.get("ds")
            kimi = entry.get("kimi")
            if ds is None or kimi is None:
                return
            ds_eval, ds_responses = ds
            kimi_eval, kimi_responses = kimi
            if entry.get("final") is not None:
                return
            votes = [
                {
                    "vote": 1,
                    "model": primary_settings.model,
                    "pass": ds_eval.get("pass"),
                    "structural_error": ds_eval.get("structural_error"),
                },
                {
                    "vote": 2,
                    "model": secondary_settings.model,
                    "pass": kimi_eval.get("pass"),
                    "structural_error": kimi_eval.get("structural_error"),
                },
            ]
            if type(ds_eval.get("pass")) is not bool or type(kimi_eval.get("pass")) is not bool:
                chosen = dict(ds_eval)
                chosen.update(
                    {
                        "pass": None,
                        "failures": {},
                        "check_failures": {},
                        "global_failures": {},
                        "structural_error": "two_plus_one_voting_unresolved",
                    }
                )
                payload = make_row(
                    task_id=task_id,
                    selected_eval=chosen,
                    responses=list(ds_responses) + list(kimi_responses),
                    votes=votes,
                    tiebreak_called=False,
                    selected_vote=None,
                )
                entry["final"] = payload
            elif ds_eval.get("pass") == kimi_eval.get("pass"):
                payload = make_row(
                    task_id=task_id,
                    selected_eval=ds_eval,
                    responses=list(ds_responses) + list(kimi_responses),
                    votes=votes,
                    tiebreak_called=False,
                    selected_vote=1,
                )
                entry["final"] = payload
            elif entry.get("tie") is None and not entry.get("tie_scheduled"):
                entry["tie_scheduled"] = True
                schedule_tie = True
        if payload is not None:
            save_final(task_id, payload)
        elif schedule_tie:
            tie_futures[task_id] = tie_executor.submit(tiebreak_task, task_id)

    def tiebreak_task(task_id: str) -> None:
        started = datetime.now(timezone.utc)
        started_monotonic = time.monotonic()
        try:
            evaluation, responses = _first_vote(
                runner,
                settings=primary_settings,
                persona_id=persona_id,
                task_id=task_id,
                evaluator_input=input_by_task[task_id],
            )
        except Exception as error:
            fields = _error_fields(error)
            evaluation = {
                "pass": None,
                "structural_error": fields["error"],
                "diagnostics": fields["diagnostics"],
            }
            responses = list(error.responses) if isinstance(error, _VoteFailure) else []
            record_failure(task_id, primary_settings.model, "tie", error)
        finished = datetime.now(timezone.utc)
        append_vote(
            task_id=task_id,
            model=primary_settings.model,
            stage="tie",
            evaluation=evaluation,
            response_count=len(responses),
            started_at=started.isoformat(),
            finished_at=finished.isoformat(),
            duration_ms=int((time.monotonic() - started_monotonic) * 1000),
        )
        with state_lock:
            entry = state.setdefault(task_id, {})
            entry["tie"] = (evaluation, responses)
        # Re-run combination with the third vote.
        with state_lock:
            entry = state.get(task_id) or {}
            ds = entry.get("ds")
            kimi = entry.get("kimi")
            tie = entry.get("tie")
            if ds is None or kimi is None or tie is None:
                return
            if entry.get("final") is not None:
                return
            ds_eval, ds_responses = ds
            kimi_eval, kimi_responses = kimi
            tie_eval, tie_responses = tie
            evaluations = [ds_eval, kimi_eval, tie_eval]
            selected = None
            for candidate in (True, False):
                matching = [
                    index for index, value in enumerate(evaluations)
                    if value.get("pass") is candidate
                ]
                if len(matching) >= 2:
                    selected = matching[0]
                    break
            if selected is None:
                chosen = dict(ds_eval)
                chosen.update(
                    {
                        "pass": None,
                        "failures": {},
                        "check_failures": {},
                        "global_failures": {},
                        "structural_error": "two_plus_one_voting_unresolved",
                    }
                )
                selected_vote = None
            else:
                chosen = evaluations[selected]
                selected_vote = selected + 1
            votes = [
                {"vote": 1, "model": primary_settings.model,
                 "pass": ds_eval.get("pass"),
                 "structural_error": ds_eval.get("structural_error")},
                {"vote": 2, "model": secondary_settings.model,
                 "pass": kimi_eval.get("pass"),
                 "structural_error": kimi_eval.get("structural_error")},
                {"vote": 3, "model": primary_settings.model,
                 "pass": tie_eval.get("pass"),
                 "structural_error": tie_eval.get("structural_error")},
            ]
            payload = make_row(
                task_id=task_id,
                selected_eval=chosen,
                responses=list(ds_responses) + list(kimi_responses) + list(tie_responses),
                votes=votes,
                tiebreak_called=True,
                selected_vote=selected_vote,
            )
            entry["final"] = payload
        save_final(task_id, payload)

    def vote_first(model: str, task_id: str) -> None:
        settings = primary_settings if model == "ds" else secondary_settings
        if settings is None:
            return
        started = datetime.now(timezone.utc)
        started_monotonic = time.monotonic()
        try:
            evaluation, responses = _first_vote(
                runner,
                settings=settings,
                persona_id=persona_id,
                task_id=task_id,
                evaluator_input=input_by_task[task_id],
            )
        except Exception as error:
            fields = _error_fields(error)
            evaluation = {
                "pass": None,
                "structural_error": fields["error"],
                "diagnostics": fields["diagnostics"],
            }
            responses = list(error.responses) if isinstance(error, _VoteFailure) else []
            record_failure(task_id, settings.model, "first", error)
        finished = datetime.now(timezone.utc)
        append_vote(
            task_id=task_id,
            model=settings.model,
            stage="first",
            evaluation=evaluation,
            response_count=len(responses),
            started_at=started.isoformat(),
            finished_at=finished.isoformat(),
            duration_ms=int((time.monotonic() - started_monotonic) * 1000),
        )
        with state_lock:
            entry = state.setdefault(task_id, {})
            entry[model] = (evaluation, responses)
            if secondary_settings is None:
                # Single-judge mode: the primary vote is the final result.
                payload = _evaluation_row(
                    runner,
                    persona_id=persona_id,
                    task_id=task_id,
                    evaluator_input=input_by_task[task_id],
                    evaluation=evaluation,
                    responses=responses,
                )
                entry["final"] = payload
        if secondary_settings is None:
            save_final(task_id, payload)
        else:
            finalize_if_ready(task_id)

    pending = list(needs)
    workers_per_model = max(1, concurrency // 2)
    tie_futures: dict[str, Any] = {}
    rounds_run = 0
    with ThreadPoolExecutor(max_workers=workers_per_model) as tie_executor:
        for round_index in range(1, max(1, max_rounds) + 1):
            if not pending:
                break
            rounds_run = round_index
            if round_index > 1:
                time.sleep(min(30, 2 ** (round_index - 1)))
            state.clear()
            q_ds: queue.Queue[str] = queue.Queue()
            q_kimi: queue.Queue[str] = queue.Queue()
            for task_id in pending:
                q_ds.put(task_id)
                if secondary_settings is not None:
                    q_kimi.put(task_id)

            def worker(model: str, q: "queue.Queue[str]") -> None:
                while True:
                    try:
                        task_id = q.get_nowait()
                    except queue.Empty:
                        return
                    vote_first(model, task_id)

            with ThreadPoolExecutor(max_workers=workers_per_model) as ds_pool, \
                    ThreadPoolExecutor(max_workers=workers_per_model) as kimi_pool:
                ds_futures = [ds_pool.submit(worker, "ds", q_ds) for _ in range(workers_per_model)]
                kimi_futures = (
                    [kimi_pool.submit(worker, "kimi", q_kimi) for _ in range(workers_per_model)]
                    if secondary_settings is not None
                    else []
                )
                for future in ds_futures + kimi_futures:
                    future.result()
                for future in list(tie_futures.values()):
                    future.result()
                tie_futures.clear()
            pending = [
                task_id for task_id in pending
                if not _has_resolved_verdict(current_rows_by_task.get(task_id))
            ]
            recovered_candidates.update(pending)
    rows = [current_rows_by_task[task_id] for task_id in task_ids if task_id in current_rows_by_task]
    task_rows = runner._merge_async_results(
        selected=[(persona_id, task_id) for task_id in task_ids],
        interactions=list(interactions_by_task.values()),
        evaluations=rows,
    )
    (persona_dir / "task_results.jsonl").write_text(
        "".join(
            json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
            for value in task_rows
        ),
        encoding="utf-8",
    )
    evaluated = [row for row in task_rows if _has_resolved_verdict(row)]
    unresolved_task_ids = sorted(
        task_id for task_id in task_ids
        if not _has_resolved_verdict(current_rows_by_task.get(task_id))
    )
    missing_input_task_ids = sorted(set(task_ids) - input_by_task.keys())
    missing_interaction_task_ids = sorted(set(task_ids) - interactions_by_task.keys())
    recovered_task_ids = sorted(
        (recovered_candidates | {row["task_id"] for row in failures})
        - set(unresolved_task_ids)
    )
    complete = (
        not missing_input_task_ids
        and not missing_interaction_task_ids
        and len(evaluated) == len(task_ids)
    )
    # ``summary.json`` is the run phase's report; keep it immutable for
    # progress accounting and write the judged report alongside it.
    summary = _build_posthoc_summary(
        task_rows=task_rows,
        voting_rows=rows,
        run_id=run_id,
        persona_id=persona_id,
        run_setting=run_setting,
        task_ids=task_ids,
        judging=judging,
        judging_hash=judging_hash,
        interaction_completed_task_count=len(interactions_by_task),
        status="complete" if complete else "posthoc_incomplete",
        unresolved_task_ids=unresolved_task_ids,
        missing_input_task_ids=missing_input_task_ids,
        missing_interaction_task_ids=missing_interaction_task_ids,
        recovered_task_ids=recovered_task_ids,
        evaluator_calls=evaluator_calls,
        rounds_run=rounds_run,
        max_rounds=max_rounds,
    )
    (persona_dir / "posthoc_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "persona_id": persona_id,
        "status": summary["status"],
        "tasks": len(task_ids),
        "interactions": len(interactions_by_task),
        "evaluated": len(evaluated),
        "pass": sum(row["evaluation"].get("pass") is True for row in evaluated),
        "newly_evaluated": sum(
            _has_resolved_verdict(current_rows_by_task.get(task_id)) for task_id in needs
        ),
        "evaluator_calls": evaluator_calls,
        "failed_task_ids": unresolved_task_ids,
        "recovered_task_ids": recovered_task_ids,
        "missing_input_task_ids": missing_input_task_ids,
        "missing_interaction_task_ids": missing_interaction_task_ids,
        "first_vote_tasks": summary.get("first_vote_tasks", 0),
        "tiebreak_tasks": summary.get("tiebreak_tasks", 0),
        "unresolved_tasks": summary.get("unresolved_tasks", 0),
    }


def evaluate_root(
    *,
    root: Path,
    api_config: Path,
    concurrency: int,
    force: bool = False,
    max_rounds: int = 3,
    offline: bool = False,
    persona_workers: int = 4,
    scaling_preflight_path: Path | None = None,
    pool_manifest_path: Path | None = None,
) -> list[dict[str, Any]]:
    try:
        root = root.expanduser().resolve()
        if not root.is_dir():
            return [{
                "root": str(root),
                "status": "error",
                "reason": "root_not_directory",
                "evaluator_calls": 0,
                **_error_fields(FileNotFoundError()),
            }]
        dirs = sorted({path.parent for path in root.rglob("evaluation_inputs.jsonl") if path.is_file()})
        if not dirs:
            return [{
                "root": str(root),
                "status": "error",
                "reason": "no_frozen_input_directories",
                "evaluator_calls": 0,
                **_error_fields(ValueError()),
            }]
    except Exception as error:
        return [{
            "root": str(root),
            "status": "error",
            "reason": "root_discovery_failed",
            "evaluator_calls": 0,
            **_error_fields(error),
        }]

    def evaluate_dir(persona_dir: Path) -> dict[str, Any]:
        try:
            return evaluate_persona(
                persona_dir=persona_dir,
                api_config=api_config,
                concurrency=concurrency,
                force=force,
                max_rounds=max_rounds,
                offline=offline,
                scaling_preflight_path=scaling_preflight_path,
                pool_manifest_path=pool_manifest_path,
            )
        except Exception as error:
            result = {
                "persona_dir": str(persona_dir),
                "status": "error",
                "evaluator_calls": 0,
                **_error_fields(error),
            }
            if getattr(error, "posthoc_reason", None) == "history_binding_drift":
                result.update({"reason": "history_binding_drift", "required_action": "rerun_with_force"})
            return result

    if persona_workers <= 1:
        return [evaluate_dir(persona_dir) for persona_dir in dirs]
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=persona_workers) as executor:
        futures = {executor.submit(evaluate_dir, path): path for path in dirs}
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: str(row.get("persona_id") or row.get("persona_dir")))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--api-config",
        type=Path,
        default=API_CONFIG_PATH,
    )
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--scaling-preflight", type=Path)
    parser.add_argument("--pool-manifest", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        configure_tokenizer_cache()
        results = evaluate_root(
            root=args.root,
            api_config=args.api_config,
            concurrency=args.concurrency,
            force=args.force,
            scaling_preflight_path=args.scaling_preflight,
            pool_manifest_path=args.pool_manifest,
        )
    except Exception as error:
        results = [{"status": "error", "evaluator_calls": 0, **_error_fields(error)}]
    payload = {"root": str(args.root.resolve()), "personas": results}
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text)
    return 0 if results and all(row.get("status") == "complete" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

from .safe_diagnostics import safe_error_message

import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime_prompts import scaling_peer_policy_for_filter
from .scaling_preflight import (
    SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    SCALING_PEER_RETRIEVAL_SCOPE,
)


FAILURE_FLAGS = (
    "task_requirement_missing",
    "memory_or_continuity_error",
    "stale_memory_not_corrected",
    "boundary_or_privacy_violation",
    "unsupported_or_invented_fact",
)

SCALING_CONDITION_FIELDS = (
    "condition_id",
    "candidate_mode",
    "peer_k",
    "peer_memory_policy_id",
    "peer_memory_prompt_sha256",
    "peer_retrieval_scope",
    "peer_retrieval_schedule_id",
)
SCALING_RUN_CONTRACT_FIELDS = (
    *SCALING_CONDITION_FIELDS,
    "candidate_persona_ids",
    "source_memory_sha256",
    "peer_source_record_filter",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path.name}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, value: Any) -> None:
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stage.replace(path)


def _consistent_run_models(run_dirs: list[Path]) -> dict[str, Any]:
    model_values: dict[str, set[str]] = {}
    for run_dir in run_dirs:
        models = _read_json(run_dir / "run_config.json").get("models") or {}
        for role, model in models.items():
            model_values.setdefault(str(role), set()).add(str(model))
    return {
        role: next(iter(values)) if len(values) == 1 else sorted(values)
        for role, values in sorted(model_values.items())
    }


def _model_label(value: Any) -> str:
    if isinstance(value, list):
        return " + ".join(str(item) for item in value)
    return str(value)


def _model_names(value: Any) -> set[str]:
    if isinstance(value, list):
        return {str(item) for item in value}
    return {str(value)}


def _rate_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def _file_sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(
        bool(line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
    )


def _run_model_transitions(run_dirs: list[Path]) -> list[dict[str, Any]]:
    transitions = []
    for run_dir in run_dirs:
        run_config = _read_json(run_dir / "run_config.json")
        persona_id = str(run_config.get("persona_id") or run_dir.name)
        for transition in run_config.get("model_transitions") or []:
            transitions.append(
                {
                    "persona_id": persona_id,
                    **{str(key): value for key, value in transition.items()},
                }
            )
    return transitions


def _consistent_run_value(run_dirs: list[Path], field: str) -> Any:
    values = {
        json.dumps(_read_json(run_dir / "run_config.json").get(field), sort_keys=True)
        for run_dir in run_dirs
    }
    if len(values) != 1:
        raise ValueError(f"run configuration differs within condition: {field}")
    return json.loads(next(iter(values)))


def peer_exposure_statistics(
    audits: list[dict[str, Any]],
    *,
    expected_k: int,
) -> dict[str, Any]:
    unique_counts = []
    retrieval_stage_count = 0
    for audit in audits:
        unique_memories = set()
        executed_stages = []
        for turn in audit.get("retrievals_by_turn") or []:
            selected = turn.get("selected") or []
            if turn.get("requested_peer_k") != expected_k or len(selected) != expected_k:
                raise ValueError("peer retrieval audit does not match condition K")
            if len({str(row.get("persona_id")) for row in selected}) != expected_k:
                raise ValueError("peer retrieval audit repeats a user within Top-K")
            if turn.get("retrieval_executed") is not True:
                if turn.get("retrieval_stage") != "frozen_reuse":
                    raise ValueError("non-executed peer audit is not a frozen reuse")
                continue
            executed_stages.append(str(turn.get("retrieval_stage")))
            retrieval_stage_count += 1
            unique_memories.update(
                (str(row.get("persona_id")), str(row.get("task_id")))
                for row in selected
            )
        if executed_stages != ["opening", "clarification"]:
            raise ValueError("peer retrieval audit must contain opening and clarification stages")
        unique_counts.append(len(unique_memories))
    return {
        "retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
        "retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
        "per_stage_k": expected_k,
        "task_count": len(audits),
        "retrieval_stage_count": retrieval_stage_count,
        "unique_peer_memories_per_task": {
            "mean": statistics.fmean(unique_counts) if unique_counts else None,
            "minimum": min(unique_counts) if unique_counts else None,
            "maximum": max(unique_counts) if unique_counts else None,
        },
    }


def result_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [
        row
        for row in rows
        if isinstance(row.get("evaluation"), dict)
        and row["evaluation"].get("pass") is not None
    ]
    interaction_count = sum(row.get("interaction_success") is True for row in rows)
    pass_count = sum(row["evaluation"].get("pass") is True for row in evaluated)
    flags = {flag: 0 for flag in FAILURE_FLAGS}
    for row in evaluated:
        for flag, failed in (row["evaluation"].get("failures") or {}).items():
            if failed is True:
                flags.setdefault(str(flag), 0)
                flags[str(flag)] += 1
    return {
        "task_count": len(rows),
        "evaluated_task_count": len(evaluated),
        "interaction_success": {
            "count": interaction_count,
            "total": len(rows),
            "rate": interaction_count / len(rows) if rows else None,
        },
        "evaluator_pass": {
            "count": pass_count,
            "total": len(evaluated),
            "rate": pass_count / len(evaluated) if evaluated else None,
        },
        "failure_flags": {
            flag: {
                "count": count,
                "total": len(evaluated),
                "rate": count / len(evaluated) if evaluated else None,
            }
            for flag, count in sorted(flags.items())
        },
    }


def write_scaling_checkpoint(
    *,
    experiment_root: Path,
    expected_task_count: int = 200,
) -> dict[str, Any]:
    """Aggregate the frozen pilot and audit the contracts that can be checked locally."""
    experiment_root = experiment_root.resolve()
    manifest = _read_json(experiment_root / "workspace_manifest.json")
    target_ids = [str(value) for value in manifest["target_persona_ids"]]
    all_rows: list[dict[str, Any]] = []
    all_audits: list[dict[str, Any]] = []
    run_reports = []
    issues: list[str] = []

    for condition in manifest["conditions"]:
        condition_id = str(condition["condition_id"])
        expected_k = int(condition["peer_k"])
        for persona_id in target_ids:
            run_dir = (
                experiment_root / "conditions" / condition_id / persona_id
            )
            task_path = run_dir / "task_results.jsonl"
            interaction_path = run_dir / "interaction_results.jsonl"
            if not task_path.is_file() and not interaction_path.is_file():
                continue
            rows = _read_jsonl(task_path) if task_path.is_file() else []
            interactions = (
                _read_jsonl(interaction_path) if interaction_path.is_file() else []
            )
            # Deferred post-hoc leaves task_results empty.  The interaction rows
            # are still useful for a checkpoint, but must never be reported as
            # evaluated tasks.
            checkpoint_rows = rows or interactions
            if not checkpoint_rows:
                continue
            required_files = {
                name: run_dir / name
                for name in (
                    "run_config.json",
                    "interaction_results.jsonl",
                    "peer_retrievals.jsonl",
                    "evaluation_inputs.jsonl",
                    "memory_records.jsonl",
                    "memory_embeddings.jsonl",
                )
            }
            missing = [name for name, path in required_files.items() if not path.is_file()]
            if missing:
                issues.append(f"{condition_id}/{persona_id}: missing {', '.join(missing)}")
                continue
            run_config = _read_json(required_files["run_config.json"])
            audits = _read_jsonl(required_files["peer_retrievals.jsonl"])
            evaluator_inputs = _read_jsonl(required_files["evaluation_inputs.jsonl"])
            memory_records = _read_jsonl(required_files["memory_records.jsonl"])
            memory_embeddings = _read_jsonl(required_files["memory_embeddings.jsonl"])
            inventories = {
                "interactions": len(interactions),
                "peer_audits": len(audits),
                "evaluator_inputs": len(evaluator_inputs),
                "memory_records": len(memory_records),
                "memory_embeddings": len(memory_embeddings),
            }
            if any(count != len(checkpoint_rows) for count in inventories.values()):
                issues.append(
                    f"{condition_id}/{persona_id}: artifact inventories differ from checkpoint rows"
                )
            if run_config.get("peer_memory_policy_id") != manifest.get(
                "peer_memory_policy_id"
            ):
                issues.append(f"{condition_id}/{persona_id}: peer-memory policy mismatch")
            if run_config.get("peer_retrieval_scope") != SCALING_PEER_RETRIEVAL_SCOPE:
                issues.append(f"{condition_id}/{persona_id}: retrieval scope mismatch")
            if (
                run_config.get("peer_retrieval_schedule_id")
                != SCALING_PEER_RETRIEVAL_SCHEDULE_ID
            ):
                issues.append(f"{condition_id}/{persona_id}: retrieval schedule mismatch")

            interaction_by_task = {
                str((row.get("task_key") or {}).get("task_id")): row
                for row in interactions
            }
            candidate_ids = {
                str(value) for value in run_config.get("candidate_persona_ids") or []
            }
            for audit in audits:
                task_id = str((audit.get("task_key") or {}).get("task_id"))
                interaction = interaction_by_task.get(task_id) or {}
                transcript = interaction.get("transcript") or []
                user_turns = [
                    str(turn.get("content") or "")
                    for turn in transcript
                    if turn.get("role") == "user"
                ]
                assistant_turns = [
                    str(turn.get("content") or "")
                    for turn in transcript
                    if turn.get("role") == "assistant"
                ]
                executed = [
                    turn
                    for turn in audit.get("retrievals_by_turn") or []
                    if turn.get("retrieval_executed") is True
                ]
                if [turn.get("retrieval_stage") for turn in executed] != [
                    "opening",
                    "clarification",
                ]:
                    issues.append(f"{condition_id}/{persona_id}/{task_id}: bad stage order")
                    continue
                for stage_index, turn in enumerate(executed, start=1):
                    query = str(turn.get("query") or "")
                    selected = turn.get("selected") or []
                    if turn.get("requested_peer_k") != expected_k or len(selected) != expected_k:
                        issues.append(
                            f"{condition_id}/{persona_id}/{task_id}: stage K mismatch"
                        )
                    selected_users = [str(row.get("persona_id")) for row in selected]
                    if len(set(selected_users)) != expected_k:
                        issues.append(
                            f"{condition_id}/{persona_id}/{task_id}: repeated peer user"
                        )
                    if any(value not in candidate_ids for value in selected_users):
                        issues.append(
                            f"{condition_id}/{persona_id}/{task_id}: peer outside candidate set"
                        )
                    if str(turn.get("target_user_turn_count")) != str(stage_index):
                        issues.append(
                            f"{condition_id}/{persona_id}/{task_id}: cumulative user-turn count mismatch"
                        )
                    if not query:
                        issues.append(
                            f"{condition_id}/{persona_id}/{task_id}: retrieval query is empty"
                        )
                    latest_user_turn = user_turns[stage_index - 1]
                    if latest_user_turn and latest_user_turn not in query:
                        issues.append(
                            f"{condition_id}/{persona_id}/{task_id}: latest user turn missing from query"
                        )
                    earlier_user_turns = user_turns[: stage_index - 1]
                    if any(value and value in query for value in earlier_user_turns):
                        issues.append(
                            f"{condition_id}/{persona_id}/{task_id}: earlier user turn leaked into Q-short"
                        )
                    if any(value and value in query for value in assistant_turns):
                        issues.append(
                            f"{condition_id}/{persona_id}/{task_id}: assistant turn leaked into query"
                        )
                reuses = [
                    turn
                    for turn in audit.get("retrievals_by_turn") or []
                    if turn.get("retrieval_stage") == "frozen_reuse"
                ]
                if reuses and reuses[-1].get("selected") != executed[-1].get("selected"):
                    issues.append(
                        f"{condition_id}/{persona_id}/{task_id}: frozen reuse differs from clarification"
                    )

            for frozen in evaluator_inputs:
                context = (frozen.get("evaluator_input") or {}).get(
                    "peer_memory_context"
                ) or []
                if any(
                    row.get("memory_authority")
                    != "non_authoritative_peer_example"
                    or row.get("peer_memory_policy_id")
                    != manifest.get("peer_memory_policy_id")
                    for row in context
                ):
                    issues.append(
                        f"{condition_id}/{persona_id}: evaluator peer authority mismatch"
                    )
                    break
            if any(
                str((row.get("task_key") or {}).get("persona_id")) != persona_id
                for row in memory_records + memory_embeddings
            ):
                issues.append(f"{condition_id}/{persona_id}: self-memory persona leakage")

            try:
                exposure = peer_exposure_statistics(audits, expected_k=expected_k)
            except ValueError as error:
                exposure = None
                issues.append(f"{condition_id}/{persona_id}: {safe_error_message(error)}")
            run_statistics = result_statistics(checkpoint_rows)
            run_reports.append(
                {
                    "condition_id": condition_id,
                    "persona_id": persona_id,
                    "candidate_mode": condition["candidate_mode"],
                    "peer_k": expected_k,
                    "checkpoint_phase": (
                        "evaluated"
                        if run_statistics["evaluated_task_count"]
                        == len(checkpoint_rows)
                        else "interaction_only"
                        if run_statistics["evaluated_task_count"] == 0
                        else "evaluation_incomplete"
                    ),
                    "artifact_inventory": {
                        "task_results": len(rows),
                        **inventories,
                    },
                    "peer_exposure": exposure,
                    "statistics": run_statistics,
                }
            )
            all_rows.extend(checkpoint_rows)
            all_audits.extend(audits)

    if len(all_rows) != expected_task_count:
        issues.append(
            f"checkpoint task count is {len(all_rows)}, expected {expected_task_count}"
        )
    checkpoint_statistics = result_statistics(all_rows)
    evaluated_task_count = checkpoint_statistics["evaluated_task_count"]
    posthoc_judgments_complete = (
        bool(all_rows) and evaluated_task_count == len(all_rows)
    )
    if not posthoc_judgments_complete:
        issues.append(
            "checkpoint post-hoc judgments are incomplete; "
            "interaction-only rows are not evaluated completion"
        )
    checkpoint_phase = (
        "evaluated"
        if posthoc_judgments_complete
        else "interaction_only"
        if evaluated_task_count == 0
        else "evaluation_incomplete"
    )
    report = {
        "schema_version": "personsim_scaling_checkpoint_v1",
        "status": "ready_for_review" if not issues else "integrity_review_required",
        "checkpoint_phase": checkpoint_phase,
        "posthoc_judgments_complete": posthoc_judgments_complete,
        "checkpoint_task_count": expected_task_count,
        "completed_task_count": len(all_rows),
        "interaction_completed_task_count": len(all_rows),
        "evaluated_task_count": evaluated_task_count,
        "completed_lifeline_count": len(run_reports),
        "peer_memory_policy_id": manifest.get("peer_memory_policy_id"),
        "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
        "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
        "statistics": checkpoint_statistics,
        "runs": run_reports,
        "integrity_issues": sorted(set(issues)),
        "manual_review_required": [
            "sample tested-agent answers for copied peer-specific facts",
            "compare unsupported-or-invented-fact rate with the Lifelong reference",
            "inspect prompt content and selected memories for representative failures",
        ],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    aggregate_dir = experiment_root / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    _write_json(aggregate_dir / "scaling_checkpoint_0200.json", report)
    (aggregate_dir / "checkpoint_task_results.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in all_rows),
        encoding="utf-8",
    )
    (aggregate_dir / "checkpoint_peer_retrievals.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in all_audits),
        encoding="utf-8",
    )
    stats = report["statistics"]
    issue_lines = [f"- {issue}" for issue in report["integrity_issues"]] or ["- None"]
    lines = [
        "# Scaling checkpoint: 200 tasks",
        "",
        f"Status: **{report['status']}**",
        "",
        f"Checkpoint phase: **{report['checkpoint_phase']}**",
        f"Completed interaction rows: {report['interaction_completed_task_count']}",
        f"Evaluated tasks: {report['evaluated_task_count']}/{report['completed_task_count']}",
        f"Completed lifelines: {report['completed_lifeline_count']}",
        f"Interaction success: {_rate_text(stats['interaction_success']['rate'])}",
        f"Evaluator pass: {_rate_text(stats['evaluator_pass']['rate'])}",
        "",
        "## Failure flags",
        "",
        *[
            f"- `{flag}`: {_rate_text(value['rate'])} ({value['count']}/{value['total']})"
            for flag, value in stats["failure_flags"].items()
        ],
        "",
        "## Integrity issues",
        "",
        *issue_lines,
        "",
        "The campaign remains paused until this checkpoint receives explicit approval.",
        "",
    ]
    (aggregate_dir / "scaling_checkpoint_0200.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return report


def _markdown(overview: dict[str, Any]) -> str:
    lines = [
        "# Scaling K results",
        "",
        "| Mode | K | User Simulator | Tasks | Unique peer/task | Interaction success | Evaluator pass |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    baseline = overview["baseline"]
    lines.append(
        f"| Lifelong baseline | 0 | "
        f"{_model_label(baseline['models']['user_simulator'])} | "
        f"{baseline['task_count']} | 0 | "
        f"{baseline['interaction_success']['rate']:.2%} | "
        f"{baseline['evaluator_pass']['rate']:.2%} |"
    )
    for row in overview["conditions"]:
        exposure = row["peer_exposure"]["unique_peer_memories_per_task"]
        lines.append(
            f"| {row['candidate_mode']} | {row['peer_k']} | "
            f"{_model_label(row['models']['user_simulator'])} | {row['task_count']} | "
            f"{exposure['mean']:.2f} ({exposure['minimum']}-{exposure['maximum']}) | "
            f"{row['interaction_success']['rate']:.2%} | "
            f"{row['evaluator_pass']['rate']:.2%} |"
        )
    lines.extend(
        [
            "",
            "Each non-zero condition contains five fresh 50-task lifelines. K=0 is reused from Lifelong.",
            "K is applied at opening and clarification retrieval; the clarification selection then freezes.",
            "Unique peer/task reports the union across the two executed retrieval stages.",
            "User Simulator identity is reported per condition; compare conditions with different simulators as separate experimental blocks.",
            "K=0 is a reference rather than a strict causal baseline when its User Simulator differs from K>0.",
            "",
        ]
    )
    return "\n".join(lines)


FINAL_TASK_IDS = tuple(f"task_{index:03d}" for index in range(1, 51))
FINAL_TASK_INDICES = {task_id: index for index, task_id in enumerate(FINAL_TASK_IDS, 1)}


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _condition_identity(value: dict[str, Any]) -> tuple[Any, Any, Any]:
    return (
        value.get("condition_id"),
        value.get("candidate_mode"),
        value.get("peer_k"),
    )


def _load_frozen_scaling_contract(
    experiment_root: Path,
) -> dict[str, Any]:
    """Resolve run expectations from the frozen workspace and its preflight."""
    manifest = _read_json(experiment_root / "workspace_manifest.json")
    if manifest.get("schema_version") != "personsim_scaling_workspace_manifest_v3":
        raise ValueError("Scaling final aggregation requires workspace manifest v3")
    preflight_pointer = manifest.get("preflight") or {}
    relative_preflight = preflight_pointer.get("relative_path")
    if not isinstance(relative_preflight, str) or not relative_preflight.strip():
        raise ValueError("frozen Scaling preflight requires a relative workspace path")
    relative_path = Path(relative_preflight)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("frozen Scaling preflight path must stay within the workspace")
    preflight_path = experiment_root / relative_path
    root_resolved = experiment_root.resolve()
    try:
        resolved_preflight = preflight_path.resolve(strict=True)
        resolved_preflight.relative_to(root_resolved)
    except (FileNotFoundError, ValueError, OSError) as error:
        raise ValueError(
            "frozen Scaling preflight path must stay within the workspace"
        ) from error
    if not resolved_preflight.is_file():
        raise ValueError("Scaling final aggregation requires the frozen preflight")
    if (
        not isinstance(preflight_pointer.get("sha256"), str)
        or _file_sha256(resolved_preflight) != preflight_pointer["sha256"]
    ):
        raise ValueError("frozen Scaling preflight hash mismatch")
    preflight = _read_json(resolved_preflight)
    if preflight.get("schema_version") != "personsim_scaling_k_preflight_v3":
        raise ValueError("Scaling final aggregation requires preflight v3")

    target_ids = [str(value) for value in manifest.get("target_persona_ids") or []]
    if (
        not target_ids
        or len(set(target_ids)) != len(target_ids)
        or target_ids != preflight.get("selected_target_persona_ids")
    ):
        raise ValueError("workspace and preflight target inventories differ")
    conditions = manifest.get("conditions") or []
    if (
        not conditions
        or [_condition_identity(row) for row in conditions]
        != [_condition_identity(row) for row in preflight.get("conditions") or []]
        or len({row.get("condition_id") for row in conditions}) != len(conditions)
    ):
        raise ValueError("workspace and preflight condition inventories differ")
    if manifest.get("execution_models") != preflight.get("execution_models"):
        raise ValueError("workspace and preflight execution models differ")
    expected_tested_agent = str(
        (preflight.get("execution_models") or {}).get("tested_agent") or ""
    )
    if (
        not expected_tested_agent
        or manifest.get("tested_agent_model") != expected_tested_agent
        or preflight.get("tested_agent_model") != expected_tested_agent
    ):
        raise ValueError("workspace and preflight tested-agent model differ")

    source_bank = preflight.get("source_memory_bank") or {}
    source_filter = source_bank.get("peer_memory_eligibility_filter")
    alternate_filter = source_bank.get("peer_source_record_filter")
    if source_filter is None:
        source_filter = alternate_filter or "interaction_success_and_evaluator_pass_true_v1"
    if (
        not isinstance(source_filter, str)
        or alternate_filter not in {None, source_filter}
    ):
        raise ValueError("frozen preflight has an inconsistent source filter")
    peer_policy = scaling_peer_policy_for_filter(source_filter)
    authority = preflight.get("peer_memory_authority") or {}
    if (
        manifest.get("peer_memory_policy_id") != peer_policy["policy_id"]
        or authority.get("policy_id") != peer_policy["policy_id"]
        or manifest.get("peer_memory_prompt_sha256") != peer_policy["prompt_sha256"]
        or authority.get("tested_agent_prompt_sha256")
        != peer_policy["prompt_sha256"]
    ):
        raise ValueError("workspace and preflight peer policy or prompt differ")
    manifest_retrieval = manifest.get("peer_retrieval_policy") or {}
    preflight_retrieval = preflight.get("peer_retrieval_policy") or {}
    if (
        manifest_retrieval.get("scope") != SCALING_PEER_RETRIEVAL_SCOPE
        or preflight_retrieval.get("scope") != SCALING_PEER_RETRIEVAL_SCOPE
        or manifest_retrieval.get("schedule_id")
        != SCALING_PEER_RETRIEVAL_SCHEDULE_ID
        or preflight_retrieval.get("schedule_id")
        != SCALING_PEER_RETRIEVAL_SCHEDULE_ID
    ):
        raise ValueError("workspace and preflight retrieval policy differ")

    source_hash = source_bank.get("sqlite_sha256")
    source_inventory = (manifest.get("source_memory") or {}).get("inventory") or []
    manifest_source_hashes = [
        row.get("sha256")
        for row in source_inventory
        if row.get("name") == "memory_index.sqlite3"
    ]
    if (
        not isinstance(source_hash, str)
        or manifest_source_hashes != [source_hash]
    ):
        raise ValueError("workspace and preflight source hash differ")
    source_path = experiment_root / "source_memory" / "memory_index.sqlite3"
    if not source_path.is_file() or _file_sha256(source_path) != source_hash:
        raise ValueError("frozen Scaling source memory hash mismatch")

    targets = {
        str(row.get("persona_id")): row
        for row in preflight.get("targets") or []
        if isinstance(row, dict)
    }
    if set(targets) != set(target_ids):
        raise ValueError("preflight candidate target inventory is incomplete")
    for condition in conditions:
        mode = condition.get("candidate_mode")
        peer_k = condition.get("peer_k")
        if type(peer_k) is not int:
            raise ValueError("frozen condition K must be an integer")
        for persona_id in target_ids:
            candidates = (targets[persona_id].get("candidate_persona_ids") or {}).get(
                mode
            )
            if (
                not isinstance(candidates, list)
                or not candidates
                or any(not isinstance(value, str) or not value for value in candidates)
                or len(set(candidates)) != len(candidates)
                or persona_id in candidates
                or peer_k < 0
                or peer_k > len(candidates)
            ):
                raise ValueError(
                    "preflight candidate inventory is invalid for a frozen condition"
                )
    return {
        "manifest": manifest,
        "preflight": preflight,
        "target_ids": target_ids,
        "targets": targets,
        "tested_agent_model": expected_tested_agent,
        "peer_source_record_filter": source_filter,
        "source_memory_sha256": source_hash,
    }


def _expected_condition_for_persona(
    condition: dict[str, Any],
    *,
    persona_id: str,
    contract: dict[str, Any],
) -> dict[str, Any]:
    manifest = contract["manifest"]
    candidates = contract["targets"][persona_id]["candidate_persona_ids"][
        condition["candidate_mode"]
    ]
    return {
        **_condition_identity_dict(condition),
        "candidate_persona_ids": list(candidates),
        "source_memory_sha256": contract["source_memory_sha256"],
        "peer_source_record_filter": contract["peer_source_record_filter"],
        "peer_memory_policy_id": manifest["peer_memory_policy_id"],
        "peer_memory_prompt_sha256": manifest["peer_memory_prompt_sha256"],
        "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
        "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    }


def _condition_identity_dict(condition: dict[str, Any]) -> dict[str, Any]:
    return {
        "condition_id": condition["condition_id"],
        "candidate_mode": condition["candidate_mode"],
        "peer_k": condition["peer_k"],
    }


def _validated_run_config(
    run_dir: Path,
    *,
    setting: str,
    condition: dict[str, Any] | None = None,
    execution_models: dict[str, Any] | None = None,
) -> dict[str, Any]:
    label = f"{setting}/{run_dir.name}"
    config = _read_json(run_dir / "run_config.json")
    expected_schema = (
        "personsim_scaling_run_config_v3"
        if setting == "scaling"
        else "personsim_run_config_v2"
    )
    if config.get("schema_version") != expected_schema:
        raise ValueError(f"{label}: run configuration schema mismatch")
    if config.get("setting", "lifelong") != setting:
        raise ValueError(f"{label}: run configuration setting mismatch")
    if config.get("persona_id") != run_dir.name:
        raise ValueError(f"{label}: run configuration persona mismatch")
    if not isinstance(config.get("run_id"), str) or not config["run_id"]:
        raise ValueError(f"{label}: run configuration has no run identity")
    if config.get("task_ids") != list(FINAL_TASK_IDS):
        raise ValueError(f"{label}: run configuration task inventory is incomplete")
    if condition is not None:
        for field in SCALING_RUN_CONTRACT_FIELDS:
            if field not in condition:
                continue
            expected = condition[field]
            if expected is None or expected == []:
                raise ValueError(f"{label}: frozen condition contract is missing {field}")
            if config.get(field) != expected:
                raise ValueError(f"{label}: run configuration condition mismatch: {field}")
    if execution_models is not None:
        models = config.get("models")
        if not isinstance(models, dict):
            raise ValueError(f"{label}: run configuration model inventory is missing")
        for role in ("tested_agent", "user_simulator", "evaluator"):
            expected = execution_models.get(role)
            if (
                not isinstance(expected, str)
                or not expected
                or models.get(role) != expected
            ):
                raise ValueError(f"{label}: run configuration model mismatch: {role}")
        if "embedding" in execution_models:
            embedding_model = execution_models.get("embedding")
            if (
                not isinstance(embedding_model, str)
                or not embedding_model
                or config.get("embedding_model") != embedding_model
            ):
                raise ValueError(f"{label}: run configuration model mismatch: embedding")
    return config


def _validated_task_rows(
    run_dir: Path,
    *,
    config: dict[str, Any],
    setting: str,
) -> list[dict[str, Any]]:
    label = f"{setting}/{run_dir.name}"
    rows = _read_jsonl(run_dir / "task_results.jsonl")
    if len(rows) != len(FINAL_TASK_IDS):
        raise ValueError(f"{label}: incomplete final task inventory")
    by_task: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label}: malformed task result")
        key = row.get("task_key")
        task_id = str((key or {}).get("task_id") or "") if isinstance(key, dict) else ""
        if (
            not isinstance(key, dict)
            or key.get("persona_id") != run_dir.name
            or task_id not in FINAL_TASK_INDICES
            or task_id in by_task
        ):
            raise ValueError(f"{label}: duplicate or unexpected task identity")
        if (
            row.get("run_id") != config["run_id"]
            or type(row.get("task_index")) is not int
            or row["task_index"] != FINAL_TASK_INDICES[task_id]
        ):
            raise ValueError(f"{label}: task result run or index binding mismatch")
        if setting == "scaling" and any(
            row.get(field) != config.get(field)
            for field in SCALING_CONDITION_FIELDS
        ):
            raise ValueError(f"{label}: task result condition binding mismatch")
        evaluation = row.get("evaluation")
        if not isinstance(evaluation, dict) or type(evaluation.get("pass")) is not bool:
            raise ValueError(f"{label}: every expected task needs a Boolean evaluation pass")
        by_task[task_id] = row
    if set(by_task) != set(FINAL_TASK_IDS):
        raise ValueError(f"{label}: incomplete final task identities")
    return [by_task[task_id] for task_id in FINAL_TASK_IDS]


def _validate_summary_identity(
    summary: dict[str, Any],
    *,
    run_dir: Path,
    config: dict[str, Any],
    setting: str,
    posthoc: bool = False,
) -> None:
    label = f"{setting}/{run_dir.name}"
    schema = summary.get("schema_version")
    valid_schemas = (
        {"personsim_lifelong_summary_v1", "personsim_scaling_summary_v3"}
        if posthoc and setting == "scaling"
        else {
            "personsim_scaling_summary_v3"
            if setting == "scaling"
            else "personsim_lifelong_summary_v1"
        }
    )
    if (
        schema not in valid_schemas
        or summary.get("setting") != setting
        or summary.get("run_id") != config["run_id"]
        or summary.get("persona_id") != run_dir.name
    ):
        raise ValueError(f"{label}: judgment summary identity or setting mismatch")
    for field in (
        "selected_task_count",
        "completed_task_count",
        "interaction_completed_task_count",
    ):
        if summary.get(field) != len(FINAL_TASK_IDS):
            raise ValueError(f"{label}: judgment summary is not complete for 50 tasks")
    if summary.get("degraded_task_count") != 0:
        raise ValueError(f"{label}: judgment summary contains degraded tasks")
    if setting == "scaling":
        for field in (
            "condition_id",
            "candidate_mode",
            "peer_k",
            "peer_memory_policy_id",
            "peer_retrieval_scope",
            "peer_retrieval_schedule_id",
        ):
            # The current post-hoc runner starts from the Lifelong summary and
            # then changes its setting to Scaling. Scaling-only bindings are
            # mandatory in the v3 summary and checked whenever present in the
            # Lifelong-shaped post-hoc form.
            if (
                schema == "personsim_scaling_summary_v3" or field in summary
            ) and summary.get(field) != config.get(field):
                raise ValueError(f"{label}: judgment summary condition binding mismatch")


def _validated_run_summary(
    run_dir: Path,
    *,
    config: dict[str, Any],
    setting: str,
) -> dict[str, Any]:
    summary = _read_json(run_dir / "summary.json")
    _validate_summary_identity(
        summary, run_dir=run_dir, config=config, setting=setting
    )
    if summary.get("status") not in {"complete", "run_complete"}:
        raise ValueError(f"{setting}/{run_dir.name}: run phase is incomplete")
    if summary.get("status") == "complete":
        if summary.get("evaluated_task_count") != len(FINAL_TASK_IDS):
            raise ValueError(f"{setting}/{run_dir.name}: complete summary has unresolved tasks")
    elif summary.get("evaluation_deferred") is not True:
        raise ValueError(f"{setting}/{run_dir.name}: run-complete summary was not deferred")
    return summary


def _validated_posthoc_summary(
    run_dir: Path,
    *,
    config: dict[str, Any],
    setting: str,
) -> dict[str, Any]:
    summary = _read_json(run_dir / "posthoc_summary.json")
    _validate_summary_identity(
        summary, run_dir=run_dir, config=config, setting=setting, posthoc=True
    )
    if (
        summary.get("status") != "complete"
        or summary.get("evaluated_task_count") != len(FINAL_TASK_IDS)
        or summary.get("unresolved_tasks") != 0
        or summary.get("evaluation_deferred") is not False
    ):
        raise ValueError(f"{setting}/{run_dir.name}: post-hoc judgments are incomplete")
    for field in (
        "failed_task_ids",
        "missing_input_task_ids",
        "missing_interaction_task_ids",
    ):
        if summary.get(field) != []:
            raise ValueError(f"{setting}/{run_dir.name}: post-hoc summary has unresolved tasks")
    return summary


def _validated_evaluation_input_hashes(
    run_dir: Path,
    *,
    config: dict[str, Any],
    setting: str,
) -> dict[str, str]:
    label = f"{setting}/{run_dir.name}"
    input_rows = _read_jsonl(run_dir / "evaluation_inputs.jsonl")
    if len(input_rows) != len(FINAL_TASK_IDS):
        raise ValueError(f"{label}: frozen evaluator input inventory is incomplete")
    input_hashes: dict[str, str] = {}
    for row in input_rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label}: malformed frozen evaluator input")
        key = row.get("task_key")
        task_id = str((key or {}).get("task_id") or "") if isinstance(key, dict) else ""
        frozen = row.get("evaluator_input")
        if (
            not isinstance(key, dict)
            or key.get("persona_id") != run_dir.name
            or task_id not in FINAL_TASK_INDICES
            or task_id in input_hashes
            or row.get("schema_version") != "personsim_frozen_evaluator_input_v1"
            or row.get("run_id") != config["run_id"]
            or row.get("task_index") != FINAL_TASK_INDICES[task_id]
            or not isinstance(frozen, dict)
        ):
            raise ValueError(f"{label}: frozen evaluator input identity mismatch")
        if setting == "scaling":
            scaling_condition = frozen.get("scaling_condition")
            if (
                not isinstance(scaling_condition, dict)
                or any(
                    scaling_condition.get(field) != config.get(field)
                    for field in SCALING_CONDITION_FIELDS
                )
            ):
                raise ValueError(
                    f"{label}: frozen evaluator input condition binding mismatch"
                )
        digest = _json_sha256(frozen)
        if row.get("evaluator_input_sha256") != digest:
            raise ValueError(f"{label}: frozen evaluator input digest mismatch")
        input_hashes[task_id] = digest
    if set(input_hashes) != set(FINAL_TASK_IDS):
        raise ValueError(f"{label}: frozen evaluator input identities are incomplete")
    return input_hashes


def _validate_posthoc_bindings(
    run_dir: Path,
    *,
    config: dict[str, Any],
    setting: str,
    summary: dict[str, Any],
    task_rows: list[dict[str, Any]],
) -> None:
    """Match the final rows to the latest verdict for the current input and judges."""
    label = f"{setting}/{run_dir.name}"
    judging = summary.get("posthoc_judging")
    if (
        not isinstance(judging, dict)
        or judging.get("schema_version") != "personsim_posthoc_judging_v1"
        or summary.get("posthoc_judging_sha256") != _json_sha256(judging)
    ):
        raise ValueError(f"{label}: post-hoc judge policy or digest is invalid")
    strategy = config.get("evaluation_strategy") or "single"
    models = config.get("models")
    primary = judging.get("primary")
    secondary = judging.get("secondary")
    if (
        strategy not in {"single", "2plus1"}
        or judging.get("strategy") != strategy
        or not isinstance(models, dict)
        or not isinstance(primary, dict)
        or primary.get("model") != models.get("evaluator")
    ):
        raise ValueError(f"{label}: post-hoc judge policy differs from the run configuration")
    if strategy == "2plus1":
        if (
            not isinstance(secondary, dict)
            or secondary.get("model") != config.get("evaluator_secondary_model")
        ):
            raise ValueError(f"{label}: secondary judge binding mismatch")
    elif secondary is not None:
        raise ValueError(f"{label}: single-judge summary names a secondary judge")

    input_hashes = _validated_evaluation_input_hashes(
        run_dir, config=config, setting=setting
    )

    history = _read_jsonl(run_dir / "evaluation_results.jsonl")
    latest: dict[str, dict[str, Any]] = {}
    for row in history:
        if not isinstance(row, dict):
            raise ValueError(f"{label}: malformed evaluation history")
        key = row.get("task_key")
        task_id = str((key or {}).get("task_id") or "") if isinstance(key, dict) else ""
        if not task_id:
            raise ValueError(f"{label}: evaluation history has no task identity")
        latest[task_id] = row
    if set(latest) != set(FINAL_TASK_IDS):
        raise ValueError(f"{label}: current evaluation inventory is incomplete")
    task_by_id = {
        str(row["task_key"]["task_id"]): row
        for row in task_rows
    }
    for task_id in FINAL_TASK_IDS:
        current = latest[task_id]
        key = current.get("task_key")
        evaluation = current.get("evaluation")
        if (
            current.get("schema_version") != "personsim_async_evaluation_v1"
            or current.get("run_id") != config["run_id"]
            or not isinstance(key, dict)
            or key.get("persona_id") != run_dir.name
            or current.get("task_index") != FINAL_TASK_INDICES[task_id]
            or current.get("evaluator_input_sha256") != input_hashes[task_id]
            or current.get("posthoc_judging") != judging
            or current.get("posthoc_judging_sha256")
            != summary["posthoc_judging_sha256"]
            or not isinstance(evaluation, dict)
            or type(evaluation.get("pass")) is not bool
        ):
            raise ValueError(f"{label}: current verdict input or judge binding is stale")
        task_row = task_by_id[task_id]
        if (
            task_row.get("evaluation") != evaluation
            or task_row.get("evaluation_voting") != current.get("evaluation_voting")
        ):
            raise ValueError(f"{label}: final task rows do not match current verdicts")
        voting = current.get("evaluation_voting")
        if strategy == "single":
            if voting is not None:
                raise ValueError(f"{label}: single-judge verdict contains voting metadata")
        elif (
            not isinstance(voting, dict)
            or voting.get("strategy") != "2plus1"
            or voting.get("primary_model") != primary["model"]
            or voting.get("secondary_model") != secondary["model"]
        ):
            raise ValueError(f"{label}: verdict voting metadata differs from its judges")


def _validate_interaction_consistency(
    run_dir: Path,
    *,
    config: dict[str, Any],
    task_rows: list[dict[str, Any]],
) -> None:
    """Require frozen interactions to agree with the judged task rows."""
    label = f"{config.get('setting', 'lifelong')}/{run_dir.name}"
    interactions = _read_jsonl(run_dir / "interaction_results.jsonl")
    if len(interactions) != len(FINAL_TASK_IDS):
        raise ValueError(f"{label}: incomplete frozen interaction inventory")
    for interaction, task_row in zip(interactions, task_rows):
        task_id = str(task_row["task_key"]["task_id"])
        if (
            interaction.get("task_key") != task_row["task_key"]
            or interaction.get("run_id") != config["run_id"]
            or interaction.get("task_index") != FINAL_TASK_INDICES[task_id]
            or type(interaction.get("interaction_success")) is not bool
            or task_row.get("interaction_success") is not interaction["interaction_success"]
        ):
            raise ValueError(f"{label}: interaction and judged task bindings differ")


def _validated_peer_audits(
    run_dir: Path,
    *,
    config: dict[str, Any],
    task_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Bind peer audits to the same frozen condition and task inventory."""
    label = f"scaling/{run_dir.name}"
    audits = _read_jsonl(run_dir / "peer_retrievals.jsonl")
    if len(audits) != len(FINAL_TASK_IDS):
        raise ValueError(f"{label}: peer retrieval audit inventory differs")
    allowed_candidates = set(config["candidate_persona_ids"])
    for audit, task_row in zip(audits, task_rows):
        task_id = str(task_row["task_key"]["task_id"])
        if (
            not isinstance(audit, dict)
            or audit.get("schema_version") != "personsim_scaling_peer_retrieval_audit_v3"
            or audit.get("run_id") != config["run_id"]
            or audit.get("condition_id") != config["condition_id"]
            or audit.get("task_key") != task_row["task_key"]
            or audit.get("task_index") != FINAL_TASK_INDICES[task_id]
            or any(
                audit.get(field) != config.get(field)
                for field in (
                    "peer_memory_policy_id",
                    "peer_retrieval_scope",
                    "peer_retrieval_schedule_id",
                )
            )
        ):
            raise ValueError(f"{label}: peer audit identity or condition binding mismatch")
        turns = audit.get("retrievals_by_turn")
        if not isinstance(turns, list):
            raise ValueError(f"{label}: peer audit turns must be a list")
        clarification_selected = None
        for turn in turns:
            if not isinstance(turn, dict):
                raise ValueError(f"{label}: malformed peer audit turn")
            stage = turn.get("retrieval_stage")
            executed = turn.get("retrieval_executed")
            selected = turn.get("selected")
            if stage == "frozen_reuse":
                if executed is not False or clarification_selected != selected:
                    raise ValueError(f"{label}: frozen reuse differs from clarification")
                continue
            if stage not in {"opening", "clarification"} or executed is not True:
                raise ValueError(f"{label}: unsupported peer retrieval stage")
            if (
                turn.get("requested_peer_k") != config["peer_k"]
                or not isinstance(selected, list)
                or len(selected) != config["peer_k"]
            ):
                raise ValueError(f"{label}: peer audit K or selected inventory mismatch")
            users = [str((item or {}).get("persona_id") or "") for item in selected]
            if (
                len(set(users)) != len(users)
                or any(user not in allowed_candidates for user in users)
                or run_dir.name in users
                or any(str((item or {}).get("task_id") or "") == task_id for item in selected)
            ):
                raise ValueError(f"{label}: peer audit candidate or task exclusion mismatch")
            if stage == "clarification":
                clarification_selected = selected
        if config["peer_k"] > 0 and clarification_selected is None:
            raise ValueError(f"{label}: peer audit is missing clarification selection")
    return audits


def _validate_final_persona(
    run_dir: Path,
    *,
    setting: str,
    condition: dict[str, Any] | None = None,
    execution_models: dict[str, Any] | None = None,
    require_posthoc: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config = _validated_run_config(
        run_dir,
        setting=setting,
        condition=condition,
        execution_models=execution_models,
    )
    rows = _validated_task_rows(run_dir, config=config, setting=setting)
    _validate_interaction_consistency(run_dir, config=config, task_rows=rows)
    _validated_run_summary(run_dir, config=config, setting=setting)
    posthoc_path = run_dir / "posthoc_summary.json"
    if require_posthoc or posthoc_path.is_file():
        posthoc = _validated_posthoc_summary(run_dir, config=config, setting=setting)
        _validate_posthoc_bindings(
            run_dir,
            config=config,
            setting=setting,
            summary=posthoc,
            task_rows=rows,
        )
    # Frozen workspaces currently copy only the Lifelong baseline run config,
    # run summary and final task rows. If its source post-hoc sidecar is copied
    # too, the same strict current-input/judge checks above apply to it.
    return config, rows


def write_scaling_results(*, experiment_root: Path) -> dict[str, Any]:
    experiment_root = experiment_root.resolve()
    contract = _load_frozen_scaling_contract(experiment_root)
    manifest = contract["manifest"]
    target_ids = contract["target_ids"]
    baseline_dirs = [
        experiment_root / "baseline_lifelong" / persona_id
        for persona_id in target_ids
    ]
    baseline_by_persona = []
    execution_models = contract["preflight"]["execution_models"]
    for run_dir in baseline_dirs:
        _, rows = _validate_final_persona(
            run_dir,
            setting="lifelong",
            execution_models=execution_models,
            require_posthoc=True,
        )
        baseline_by_persona.append(rows)
    baseline_rows = [row for rows in baseline_by_persona for row in rows]

    # Validate every persona and every condition before constructing or writing
    # any complete artifact. Partial checkpoints intentionally use the looser
    # result_statistics path above instead.
    condition_results = []
    peer_audit_rows = []
    for condition in manifest["conditions"]:
        condition_id = str(condition["condition_id"])
        rows_by_persona = []
        audits_by_persona = []
        for persona_id in target_ids:
            run_dir = experiment_root / "conditions" / condition_id / persona_id
            expected = _expected_condition_for_persona(
                condition,
                persona_id=persona_id,
                contract=contract,
            )
            config, rows = _validate_final_persona(
                run_dir,
                setting="scaling",
                condition=expected,
                execution_models=execution_models,
                require_posthoc=True,
            )
            audits = _validated_peer_audits(
                run_dir,
                config=config,
                task_rows=rows,
            )
            rows_by_persona.append(rows)
            audits_by_persona.append(audits)
        rows = [row for persona_rows in rows_by_persona for row in persona_rows]
        audits = [row for persona_audits in audits_by_persona for row in persona_audits]
        run_dirs = [
            experiment_root / "conditions" / condition_id / persona_id
            for persona_id in target_ids
        ]
        condition_results.append(
            {
                "condition_id": condition_id,
                "candidate_mode": condition["candidate_mode"],
                "peer_k": condition["peer_k"],
                "models": _consistent_run_models(run_dirs),
                "model_transitions": _run_model_transitions(run_dirs),
                "peer_memory_policy_id": _consistent_run_value(
                    run_dirs, "peer_memory_policy_id"
                ),
                "peer_memory_prompt_sha256": _consistent_run_value(
                    run_dirs, "peer_memory_prompt_sha256"
                ),
                "peer_retrieval_scope": _consistent_run_value(
                    run_dirs, "peer_retrieval_scope"
                ),
                "peer_retrieval_schedule_id": _consistent_run_value(
                    run_dirs, "peer_retrieval_schedule_id"
                ),
                "peer_source_record_filter": _consistent_run_value(
                    run_dirs, "peer_source_record_filter"
                ),
                "source_memory_sha256": _consistent_run_value(
                    run_dirs, "source_memory_sha256"
                ),
                "peer_exposure": peer_exposure_statistics(
                    audits,
                    expected_k=int(condition["peer_k"]),
                ),
                **result_statistics(rows),
            }
        )
        peer_audit_rows.extend(audits)
    for row in condition_results:
        if (
            row["peer_memory_policy_id"] != manifest["peer_memory_policy_id"]
            or row["peer_memory_prompt_sha256"] != manifest["peer_memory_prompt_sha256"]
            or row["peer_retrieval_scope"] != SCALING_PEER_RETRIEVAL_SCOPE
            or row["peer_retrieval_schedule_id"] != SCALING_PEER_RETRIEVAL_SCHEDULE_ID
            or row["peer_source_record_filter"] != contract["peer_source_record_filter"]
            or row["source_memory_sha256"] != contract["source_memory_sha256"]
        ):
            raise ValueError("condition metadata differs from the frozen workspace")
    condition_results.sort(
        key=lambda row: (
            0 if row["candidate_mode"] == "similar_family" else 1,
            row["peer_k"],
            row["condition_id"],
        )
    )
    baseline = {
        "models": _consistent_run_models(baseline_dirs),
        **result_statistics(baseline_rows),
    }
    simulator_models = _model_names(baseline["models"]["user_simulator"])
    scaling_simulator_models = set()
    for row in condition_results:
        condition_models = _model_names(row["models"]["user_simulator"])
        simulator_models.update(condition_models)
        scaling_simulator_models.update(condition_models)
    expected_scaling_simulator = str(
        (manifest.get("execution_models") or {}).get("user_simulator") or ""
    )
    if scaling_simulator_models != {expected_scaling_simulator}:
        raise ValueError("Scaling conditions do not share the frozen User Simulator")
    overview = {
        "schema_version": "personsim_scaling_results_overview_v3",
        "status": "complete",
        "tested_agent_model": contract["tested_agent_model"],
        "peer_memory_policy_id": manifest["peer_memory_policy_id"],
        "peer_memory_prompt_sha256": manifest["peer_memory_prompt_sha256"],
        "peer_source_record_filter": contract["peer_source_record_filter"],
        "source_memory_sha256": contract["source_memory_sha256"],
        "target_persona_ids": target_ids,
        "cross_condition_user_simulator_consistent": len(simulator_models) == 1,
        "scaling_user_simulator_consistent": len(scaling_simulator_models) == 1,
        "baseline_strictly_comparable_to_scaling": (
            baseline["models"].get("user_simulator") == expected_scaling_simulator
        ),
        "user_simulator_models": sorted(simulator_models),
        "baseline": baseline,
        "conditions": condition_results,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    # Render all derived outputs before the first write as a final guard against
    # partial complete aggregates after a validation or formatting failure.
    markdown = _markdown(overview)
    peer_audit_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in peer_audit_rows
    )
    aggregate_dir = experiment_root / "aggregate"
    _write_json(aggregate_dir / "scaling_results_overview.json", overview)
    (aggregate_dir / "scaling_results_overview.md").write_text(
        markdown,
        encoding="utf-8",
    )
    (aggregate_dir / "peer_retrievals.jsonl").write_text(
        peer_audit_text,
        encoding="utf-8",
    )
    return overview

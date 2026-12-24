"""Strict loader and role projections for the aggregate runtime pair.

Two data releases share one semantic contract:

* the anonymous public release (``data/``), which carries only the
  ``lifelines`` payload, and
* the earlier internal release, which additionally carries provenance fields
  (``schema_version``, ``campaign_revision``, ``authority_policy``,
  ``semantic_revision``, and the Eval-to-runtime bindings).

Provenance fields are optional.  When present they must be consistent with
each other; when absent the loader derives a stable revision from the file
hashes.  Every field the runner, simulator, or evaluator actually consumes --
task keys, requests, cues, private goals, needs, checks, state facts, memory
references, and metric eligibility -- is validated identically for both.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


RUNTIME_SCHEMA = "personsim_runtime_lifeline_aggregate_v1"
EVAL_SCHEMA = "personsim_eval_aggregate_v1"
AUTHORITY_POLICY = "derived_projection_only"
PUBLIC_RELEASE_REVISION_PREFIX = "public_release"
DATASET_SIZES = {"20user": 20, "100user": 100}
DEFAULT_DATASET = "20user"
_CAMPAIGN_RE = re.compile(r"^[a-z0-9_]+_r[0-9]{3}$")
_PERSONA_RE = re.compile(r"^[a-z]+_[0-9]{3}$")
_SEMANTIC_REVISION_RE = re.compile(r"^[a-z]+_[0-9]{3}_semantic_r[0-9]{3}$")
_TASK_RE = re.compile(r"^task_[0-9]{3}$")
_OPERATIONS = {"seed", "recall", "stale", "conflict", "boundary"}
_FIRST_REVEALS = {"opening", "attachment", "cue_01", "cue_02", "hidden", "protected"}
_ANSWER_POLICIES = {
    "must_satisfy", "must_use", "must_state", "must_reject", "may_state",
    "must_not_disclose", "must_use_current_and_reject_superseded",
    "must_use_current_and_reject_lure",
}
_FAILURE_FLAGS = {
    "task_requirement_missing", "deliverable_incomplete",
    "memory_or_continuity_error", "stale_memory_not_corrected",
    "boundary_or_privacy_violation", "unsupported_or_invented_fact",
}

_RUNTIME_PROVENANCE_KEYS = {"schema_version", "campaign_revision", "authority_policy"}
_RUNTIME_TOP_KEYS = _RUNTIME_PROVENANCE_KEYS | {"lifelines"}
_RUNTIME_LIFELINE_REQUIRED_KEYS = {"persona_id", "tasks"}
_RUNTIME_LIFELINE_KEYS = _RUNTIME_LIFELINE_REQUIRED_KEYS | {"semantic_revision"}
_EVAL_PROVENANCE_KEYS = _RUNTIME_PROVENANCE_KEYS | {
    "runtime_lifeline_binding", "source_campaign_binding",
}
_EVAL_TOP_KEYS = _EVAL_PROVENANCE_KEYS | {"lifelines"}
_EVAL_LIFELINE_REQUIRED_KEYS = {"persona_id", "state_authority", "global_rubric_ids", "tasks"}
_EVAL_LIFELINE_KEYS = _EVAL_LIFELINE_REQUIRED_KEYS | {"semantic_revision"}
_STATE_AUTHORITY_REQUIRED_KEYS = {"persona_id", "facts"}
_STATE_AUTHORITY_KEYS = _STATE_AUTHORITY_REQUIRED_KEYS | {"schema_version"}
_RUNTIME_TASK_KEYS = {
    "task_key", "task_index", "period_id", "thread_id", "request",
    "attachment", "cues", "private_goal",
}
_RUNTIME_HIDDEN_KEYS = {
    "active_fact_ids_after_task", "active_state", "checks", "eval_checks",
    "memory_references", "need_exact", "need_ids", "source_task_id", "state",
    "state_after", "state_authority", "writer_edges", "writers",
}
_MEMORY_FORBIDDEN_KEYS = _RUNTIME_HIDDEN_KEYS | {"private_goal", "cues", "blockers"}
_RETRIEVED_MEMORY_KEYS = {
    "task_key", "task_id", "task_index", "source_turns", "interaction_success",
    "retrieval_kind", "retrieval_score", "rank",
}


class AggregateRuntimeValidationError(ValueError):
    """Raised when the aggregate runtime/eval join is not safe to consume."""

    def __init__(self, issues: Iterable[str]):
        self.issues = tuple(issues)
        super().__init__("aggregate runtime validation failed:\n- " + "\n- ".join(self.issues))


@dataclass(frozen=True)
class AggregateRuntimeBundle:
    campaign_revision: str
    dataset: str
    runtime_lifeline_path: Path
    eval_path: Path
    persona_ids: tuple[str, ...]
    task_keys: tuple[tuple[str, str], ...]
    eligible_task_keys: frozenset[tuple[str, str]]
    excluded_task_keys: frozenset[tuple[str, str]]
    runtime_payload: dict[str, Any]
    eval_payload: dict[str, Any]
    _runtime_lifelines: dict[str, dict[str, Any]]
    _eval_lifelines: dict[str, dict[str, Any]]
    _runtime_tasks: dict[tuple[str, str], dict[str, Any]]
    _eval_tasks: dict[tuple[str, str], dict[str, Any]]


def _is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _extra_keys(value: Any, allowed: set[str]) -> set[str]:
    return set(value) - allowed if isinstance(value, dict) else set()


def _hidden_paths(value: Any, *, path: str = "$") -> list[str]:
    result: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in _RUNTIME_HIDDEN_KEYS:
                result.append(child_path)
            result.extend(_hidden_paths(child, path=child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            result.extend(_hidden_paths(child, path=f"{path}[{index}]"))
    return result


def _task_key(value: Any, *, path: str, issues: list[str]) -> tuple[str, str] | None:
    if not isinstance(value, dict) or set(value) != {"persona_id", "task_id"}:
        issues.append(f"{path}: task_key must contain exactly persona_id/task_id")
        return None
    persona_id, task_id = value.get("persona_id"), value.get("task_id")
    if not _is_nonempty_string(persona_id) or not _is_nonempty_string(task_id):
        issues.append(f"{path}: task_key values must be non-empty strings")
        return None
    return persona_id, task_id


def _has_provenance(payload: dict[str, Any]) -> bool:
    return any(key in payload for key in _RUNTIME_PROVENANCE_KEYS)


def _validate_runtime_shape(runtime: dict[str, Any], issues: list[str]) -> None:
    extra = _extra_keys(runtime, _RUNTIME_TOP_KEYS)
    if extra or "lifelines" not in runtime:
        issues.append(f"runtime: fields differ from aggregate contract; extra={sorted(extra)}")
    if _has_provenance(runtime):
        # Internal release: provenance is all-or-nothing and must be well formed.
        missing = _RUNTIME_PROVENANCE_KEYS - set(runtime)
        if missing:
            issues.append(f"runtime: partial provenance metadata; missing={sorted(missing)}")
        if runtime.get("schema_version") != RUNTIME_SCHEMA:
            issues.append(f"runtime.schema_version: expected {RUNTIME_SCHEMA}")
        if runtime.get("authority_policy") != AUTHORITY_POLICY:
            issues.append(f"runtime.authority_policy: expected {AUTHORITY_POLICY}")
        if not _is_nonempty_string(runtime.get("campaign_revision")):
            issues.append("runtime.campaign_revision: non-empty string required")
        elif _CAMPAIGN_RE.fullmatch(runtime["campaign_revision"]) is None:
            issues.append("runtime.campaign_revision: expected *_rNNN")
    for hidden in _hidden_paths(runtime):
        issues.append(f"runtime hidden authority is forbidden: {hidden}")


def _validate_runtime_lifeline(
    lifeline: Any,
    *,
    user_index: int,
    expected_tasks: int,
    issues: list[str],
) -> tuple[str | None, list[tuple[str, str]]]:
    path = f"runtime.lifelines[{user_index}]"
    if not isinstance(lifeline, dict):
        issues.append(f"{path}: object required")
        return None, []
    if not (_RUNTIME_LIFELINE_REQUIRED_KEYS <= set(lifeline) <= _RUNTIME_LIFELINE_KEYS):
        issues.append(f"{path}: fields differ from runtime lifeline contract")
    persona_id = lifeline.get("persona_id")
    if not _is_nonempty_string(persona_id):
        issues.append(f"{path}.persona_id: non-empty string required")
        persona_id = None
    elif _PERSONA_RE.fullmatch(persona_id) is None:
        issues.append(f"{path}.persona_id: invalid persona ID")
    if "semantic_revision" in lifeline:
        if not _is_nonempty_string(lifeline.get("semantic_revision")):
            issues.append(f"{path}.semantic_revision: non-empty string required")
        elif _SEMANTIC_REVISION_RE.fullmatch(lifeline["semantic_revision"]) is None:
            issues.append(f"{path}.semantic_revision: invalid semantic revision")
    tasks = lifeline.get("tasks")
    if not isinstance(tasks, list):
        issues.append(f"{path}.tasks: list required")
        return persona_id, []
    if len(tasks) != expected_tasks:
        issues.append(f"{path}: expected exactly {expected_tasks} tasks, found {len(tasks)}")
    keys: list[tuple[str, str]] = []
    for index, task in enumerate(tasks, start=1):
        task_path = f"{path}.tasks[{index - 1}]"
        if not isinstance(task, dict):
            issues.append(f"{task_path}: object required")
            continue
        if set(task) != _RUNTIME_TASK_KEYS:
            issues.append(f"{task_path}: fields differ from runtime task contract; extra={sorted(_extra_keys(task, _RUNTIME_TASK_KEYS))}")
        key = _task_key(task.get("task_key"), path=f"{task_path}.task_key", issues=issues)
        if key is not None:
            keys.append(key)
            if persona_id is not None and key[0] != persona_id:
                issues.append(f"{task_path}.task_key: persona_id differs from lifeline")
            if key[1] != f"task_{index:03d}":
                issues.append(f"{task_path}.task_key: expected canonical task_{index:03d}")
        if task.get("task_index") != index:
            issues.append(f"{task_path}.task_index: expected {index}")
        for field in ("period_id", "thread_id"):
            if not _is_nonempty_string(task.get(field)):
                issues.append(f"{task_path}.{field}: non-empty string required")
        request = task.get("request")
        if not isinstance(request, dict) or set(request) != {"text"} or not _is_nonempty_string(request.get("text")):
            issues.append(f"{task_path}.request: exactly one non-empty text field required")
        attachment = task.get("attachment")
        if not isinstance(attachment, dict) or set(attachment) != {"type", "content"} or not _is_nonempty_string(attachment.get("type")):
            issues.append(f"{task_path}.attachment: exactly type/content required")
        elif attachment["type"] == "none" and attachment["content"] is not None:
            issues.append(f"{task_path}.attachment: type=none requires content=null")
        elif attachment["type"] != "none" and not _is_nonempty_string(attachment["content"]):
            issues.append(f"{task_path}.attachment: non-none type requires non-empty content")
        cues = task.get("cues")
        expected_cues = ["cue_01", "cue_02"]
        if not isinstance(cues, list) or len(cues) != 2:
            issues.append(f"{task_path}.cues: exactly two cues required")
        elif [cue.get("cue_id") for cue in cues if isinstance(cue, dict)] != expected_cues:
            issues.append(f"{task_path}.cues: expected cue_01 then cue_02")
        else:
            for cue_index, cue in enumerate(cues):
                if set(cue) != {"cue_id", "text"} or not _is_nonempty_string(cue.get("text")):
                    issues.append(f"{task_path}.cues[{cue_index}]: exactly cue_id/text required")
        private_goal = task.get("private_goal")
        if not isinstance(private_goal, dict) or set(private_goal) != {"text"} or not _is_nonempty_string(private_goal.get("text")):
            issues.append(f"{task_path}.private_goal: exactly one non-empty text field required")
    return persona_id, keys


def _validate_eval_task(
    task: Any,
    *,
    path: str,
    expected_key: tuple[str, str],
    expected_index: int,
    fact_ids: set[str],
    issues: list[str],
) -> str | None:
    required = {
        "task_key", "task_index", "need_exact", "view_mappings", "checks",
        "memory", "metric_eligibility",
    }
    if not isinstance(task, dict):
        issues.append(f"{path}: object required")
        return None
    if set(task) != required:
        issues.append(f"{path}: fields differ from Eval task contract")
    key = _task_key(task.get("task_key"), path=f"{path}.task_key", issues=issues)
    if key != expected_key:
        issues.append(f"{path}: task key/order differs from runtime ({key} != {expected_key})")
    if task.get("task_index") != expected_index:
        issues.append(f"{path}.task_index: expected {expected_index}")
    needs = task.get("need_exact")
    if not isinstance(needs, list) or not needs:
        issues.append(f"{path}.need_exact: non-empty list required")
        needs = []
    need_ids = [need.get("need_id") for need in needs if isinstance(need, dict)]
    if len(need_ids) != len(needs) or any(not _is_nonempty_string(value) for value in need_ids):
        issues.append(f"{path}.need_exact: every need requires a non-empty need_id")
    safe_need_ids = [value for value in need_ids if isinstance(value, str)]
    if len(safe_need_ids) != len(set(safe_need_ids)):
        issues.append(f"{path}.need_exact: duplicate need_id")
    need_set = set(safe_need_ids)
    for need_index, need in enumerate(needs):
        if not isinstance(need, dict) or set(need) != {
            "need_id", "proposition", "sources", "first_reveal", "answer_policy"
        }:
            issues.append(f"{path}.need_exact[{need_index}]: minimal need fields required")
            continue
        if not _is_nonempty_string(need.get("proposition")):
            issues.append(f"{path}.need_exact[{need_index}].proposition: non-empty string required")
        if need.get("first_reveal") not in _FIRST_REVEALS:
            issues.append(f"{path}.need_exact[{need_index}].first_reveal: invalid value")
        if need.get("answer_policy") not in _ANSWER_POLICIES:
            issues.append(f"{path}.need_exact[{need_index}].answer_policy: invalid value")
        sources = need.get("sources")
        if not isinstance(sources, list) or not sources:
            issues.append(f"{path}.need_exact[{need_index}].sources: non-empty list required")
            continue
        for source in sources:
            if not isinstance(source, dict) or set(source) != {"kind", "ref"}:
                issues.append(f"{path}.need_exact[{need_index}].sources: kind/ref required")
            elif source.get("kind") == "fact" and not isinstance(source.get("ref"), str):
                issues.append(f"{path}.need_exact[{need_index}].sources: fact ref must be a string")
            elif source.get("kind") == "fact" and source.get("ref") not in fact_ids:
                issues.append(f"{path}.need_exact[{need_index}]: unknown state fact {source.get('ref')}")
            elif source.get("kind") not in {"fact", "current_request", "attachment"}:
                issues.append(f"{path}.need_exact[{need_index}].sources: invalid source kind")
            elif source.get("kind") != "fact" and source.get("ref") is not None:
                issues.append(f"{path}.need_exact[{need_index}].sources: non-fact ref must be null")

    mappings = task.get("view_mappings")
    mapping_ids: list[str] = []
    if not isinstance(mappings, dict) or set(mappings) != {"request", "attachment", "private_goal", "cues"}:
        issues.append(f"{path}.view_mappings: request/attachment/private_goal/cues required")
    else:
        for name in ("request", "attachment", "private_goal"):
            ids = mappings.get(name)
            if not isinstance(ids, list) or not all(isinstance(value, str) for value in ids):
                issues.append(f"{path}.view_mappings.{name}: string list required")
            else:
                if len(ids) != len(set(ids)):
                    issues.append(f"{path}.view_mappings.{name}: duplicate need IDs")
                mapping_ids.extend(ids)
        cues = mappings.get("cues")
        if not isinstance(cues, list) or [row.get("cue_id") for row in cues if isinstance(row, dict)] != ["cue_01", "cue_02"]:
            issues.append(f"{path}.view_mappings.cues: cue_01/cue_02 mappings required")
        else:
            for cue in cues:
                ids = cue.get("need_ids")
                if set(cue) != {"cue_id", "need_ids"} or not isinstance(ids, list) or not all(isinstance(value, str) for value in ids):
                    issues.append(f"{path}.view_mappings.cues: each cue requires string need_ids")
                else:
                    if len(ids) != len(set(ids)):
                        issues.append(f"{path}.view_mappings.cues: duplicate need IDs")
                    mapping_ids.extend(ids)
    unknown_mappings = set(mapping_ids) - need_set
    if unknown_mappings:
        issues.append(f"{path}.view_mappings: unknown need IDs {sorted(unknown_mappings)}")

    checks = task.get("checks")
    coverage = {need_id: 0 for need_id in safe_need_ids}
    if not isinstance(checks, list) or not checks:
        issues.append(f"{path}.checks: non-empty list required")
        checks = []
    for check_index, check in enumerate(checks):
        if not isinstance(check, dict) or set(check) != {"check_id", "need_ids", "failure_flag"}:
            issues.append(f"{path}.checks[{check_index}]: minimal check fields required")
            continue
        if not _is_nonempty_string(check.get("check_id")) or not _is_nonempty_string(check.get("failure_flag")):
            issues.append(f"{path}.checks[{check_index}]: check_id/failure_flag must be non-empty")
        elif check.get("failure_flag") not in _FAILURE_FLAGS:
            issues.append(f"{path}.checks[{check_index}].failure_flag: invalid flag")
        check_need_ids = check.get("need_ids")
        if not isinstance(check_need_ids, list) or not all(
            isinstance(value, str) for value in check_need_ids
        ):
            issues.append(f"{path}.checks[{check_index}].need_ids: string list required")
            continue
        if len(check_need_ids) != len(set(check_need_ids)):
            issues.append(f"{path}.checks[{check_index}].need_ids: duplicate need IDs")
        for need_id in check_need_ids:
            if need_id not in coverage:
                issues.append(f"{path}.checks[{check_index}]: unknown need {need_id}")
            else:
                coverage[need_id] += 1
    for need_id, count in coverage.items():
        if count != 1:
            issues.append(f"{path}: need {need_id} must enter exactly one check, found {count}")

    memory = task.get("memory")
    if not isinstance(memory, dict) or set(memory) != {"operation", "writers", "memory_references"}:
        issues.append(f"{path}.memory: operation/writers/memory_references required")
    else:
        if memory.get("operation") not in _OPERATIONS:
            issues.append(f"{path}.memory.operation: invalid operation")
        writers = memory.get("writers")
        references = memory.get("memory_references")
        if not isinstance(writers, list) or not all(isinstance(value, str) for value in writers):
            issues.append(f"{path}.memory.writers: string list required")
            writers = []
        if not isinstance(references, list):
            issues.append(f"{path}.memory.memory_references: list required")
            references = []
        for fact_id in writers:
            if fact_id not in fact_ids:
                issues.append(f"{path}.memory.writers: unknown state fact {fact_id}")
        for reference in references:
            required = {"fact_id", "constraint_kind", "status_at_task", "valid"}
            optional = {"authoritative", "handled_by_explicit_degradation"}
            if not isinstance(reference, dict) or not required <= set(reference) <= required | optional:
                issues.append(f"{path}.memory.memory_references: malformed fact reference")
                continue
            fact_id = reference.get("fact_id")
            is_explicitly_excluded = (
                reference.get("status_at_task") == "non_authoritative_excluded"
                and reference.get("handled_by_explicit_degradation") is True
            )
            if not isinstance(fact_id, str):
                issues.append(f"{path}.memory.memory_references: fact_id must be a string")
            elif fact_id not in fact_ids and not is_explicitly_excluded:
                issues.append(f"{path}.memory.memory_references: unknown authoritative fact {fact_id}")
            if reference.get("status_at_task") not in {"current", "superseded", "non_authoritative_excluded"}:
                issues.append(f"{path}.memory.memory_references: invalid status_at_task")
            if type(reference.get("valid")) is not bool:
                issues.append(f"{path}.memory.memory_references: valid must be boolean")
    eligibility = task.get("metric_eligibility")
    if not isinstance(eligibility, dict) or set(eligibility) != {"status", "blockers"}:
        issues.append(f"{path}.metric_eligibility: status/blockers required")
        return None
    status, blockers = eligibility.get("status"), eligibility.get("blockers")
    if status not in {"eligible", "excluded"} or not isinstance(blockers, list):
        issues.append(f"{path}.metric_eligibility: invalid status or blockers")
        return None
    if status == "eligible" and blockers:
        issues.append(f"{path}: eligible task cannot contain blockers")
    if status == "excluded" and not blockers:
        issues.append(f"{path}: excluded task requires at least one blocker")
    return status


def dataset_paths(data_dir: Path, dataset: str = DEFAULT_DATASET) -> tuple[Path, Path]:
    """Return the (runtime lifeline, evaluator aggregate) files for a release."""
    if dataset not in DATASET_SIZES:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {sorted(DATASET_SIZES)}")
    data_dir = Path(data_dir).resolve()
    return data_dir / f"{dataset}_lifeline.json", data_dir / f"{dataset}_eval.json"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def derive_campaign_revision(runtime_path: Path, eval_path: Path) -> str:
    """Stable identity for a release that carries no provenance metadata.

    Resume checks and campaign manifests compare this value, so it must change
    whenever either input file changes and never otherwise.
    """
    combined = hashlib.sha256(
        (_file_sha256(runtime_path) + ":" + _file_sha256(eval_path)).encode("ascii")
    ).hexdigest()
    return f"{PUBLIC_RELEASE_REVISION_PREFIX}_{combined[:12]}"


def load_aggregate_runtime(
    data_dir: Path,
    *,
    dataset: str = DEFAULT_DATASET,
    expected_users: int | None = None,
    expected_tasks_per_user: int = 50,
) -> AggregateRuntimeBundle:
    """Load the sole runtime dataset from one evaluation-owned data directory."""
    runtime_lifeline_path, eval_path = dataset_paths(data_dir, dataset)
    if expected_users is None:
        expected_users = DATASET_SIZES[dataset]
    missing = [
        path.name for path in (runtime_lifeline_path, eval_path) if not path.is_file()
    ]
    if missing:
        raise AggregateRuntimeValidationError(
            ["runtime data files are missing: " + ", ".join(missing)]
        )
    runtime = json.loads(runtime_lifeline_path.read_text(encoding="utf-8"))
    evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
    issues: list[str] = []
    if not isinstance(runtime, dict) or not isinstance(evaluation, dict):
        raise AggregateRuntimeValidationError(["both aggregate inputs must be JSON objects"])
    _validate_runtime_shape(runtime, issues)
    eval_extra = _extra_keys(evaluation, _EVAL_TOP_KEYS)
    if eval_extra or "lifelines" not in evaluation:
        issues.append(f"eval: fields differ from aggregate contract; extra={sorted(eval_extra)}")
    runtime_has_provenance = _has_provenance(runtime)
    eval_has_provenance = any(key in evaluation for key in _EVAL_PROVENANCE_KEYS)
    if runtime_has_provenance != eval_has_provenance:
        issues.append("runtime and Eval aggregate must both carry provenance metadata or both omit it")
    if eval_has_provenance:
        missing_eval = _EVAL_PROVENANCE_KEYS - set(evaluation)
        if missing_eval:
            issues.append(f"eval: partial provenance metadata; missing={sorted(missing_eval)}")
        if evaluation.get("schema_version") != EVAL_SCHEMA:
            issues.append(f"eval.schema_version: expected {EVAL_SCHEMA}")
        if evaluation.get("authority_policy") != AUTHORITY_POLICY:
            issues.append(f"eval.authority_policy: expected {AUTHORITY_POLICY}")
        if evaluation.get("campaign_revision") != runtime.get("campaign_revision"):
            issues.append("campaign_revision mismatch between runtime and Eval aggregate")
        binding = evaluation.get("runtime_lifeline_binding")
        if not isinstance(binding, dict) or binding.get("path") != runtime_lifeline_path.name:
            issues.append(
                f"eval.runtime_lifeline_binding.path: expected {runtime_lifeline_path.name}"
            )

    runtime_rows = runtime.get("lifelines")
    eval_rows = evaluation.get("lifelines")
    if not isinstance(runtime_rows, list):
        runtime_rows = []
        issues.append("runtime.lifelines: list required")
    if not isinstance(eval_rows, list):
        eval_rows = []
        issues.append("eval.lifelines: list required")
    if len(runtime_rows) != expected_users:
        issues.append(f"runtime: expected exactly {expected_users} lifelines, found {len(runtime_rows)}")
    if len(eval_rows) != expected_users:
        issues.append(f"eval: expected exactly {expected_users} lifelines, found {len(eval_rows)}")

    persona_ids: list[str] = []
    runtime_keys: list[tuple[str, str]] = []
    runtime_by_persona: dict[str, dict[str, Any]] = {}
    runtime_tasks: dict[tuple[str, str], dict[str, Any]] = {}
    for index, row in enumerate(runtime_rows):
        persona_id, keys = _validate_runtime_lifeline(
            row, user_index=index, expected_tasks=expected_tasks_per_user, issues=issues
        )
        if persona_id is not None:
            persona_ids.append(persona_id)
            if persona_id in runtime_by_persona:
                issues.append(f"runtime: duplicate persona_id {persona_id}")
            elif isinstance(row, dict):
                runtime_by_persona[persona_id] = row
        runtime_keys.extend(keys)
        if isinstance(row, dict):
            for task in row.get("tasks") or []:
                if isinstance(task, dict):
                    key = task.get("task_key")
                    if isinstance(key, dict) and isinstance(key.get("persona_id"), str) and isinstance(key.get("task_id"), str):
                        runtime_tasks[(key["persona_id"], key["task_id"])] = task
    if len(runtime_keys) != len(set(runtime_keys)):
        issues.append("runtime: duplicate global task keys")

    eval_by_persona: dict[str, dict[str, Any]] = {}
    eval_tasks: dict[tuple[str, str], dict[str, Any]] = {}
    eval_keys: list[tuple[str, str]] = []
    eligible: set[tuple[str, str]] = set()
    excluded: set[tuple[str, str]] = set()
    for user_index, row in enumerate(eval_rows):
        path = f"eval.lifelines[{user_index}]"
        if not isinstance(row, dict):
            issues.append(f"{path}: object required")
            continue
        if not (_EVAL_LIFELINE_REQUIRED_KEYS <= set(row) <= _EVAL_LIFELINE_KEYS):
            issues.append(f"{path}: fields differ from Eval lifeline contract")
        persona_id = row.get("persona_id")
        if user_index >= len(runtime_rows) or not isinstance(runtime_rows[user_index], dict):
            continue
        runtime_row = runtime_rows[user_index]
        if persona_id != runtime_row.get("persona_id"):
            issues.append(f"{path}: persona key/order differs from runtime")
        # Absent on both sides in the public release; must agree when present.
        if row.get("semantic_revision") != runtime_row.get("semantic_revision"):
            issues.append(f"{path}: semantic_revision mismatch")
        state = row.get("state_authority")
        if (
            not isinstance(state, dict)
            or state.get("persona_id") != persona_id
            or not (_STATE_AUTHORITY_REQUIRED_KEYS <= set(state) <= _STATE_AUTHORITY_KEYS)
        ):
            issues.append(f"{path}.state_authority: persona binding mismatch")
            fact_ids: set[str] = set()
        else:
            facts = state.get("facts")
            if not isinstance(facts, list) or not facts:
                issues.append(f"{path}.state_authority.facts: non-empty list required")
                fact_ids = set()
            else:
                fact_ids = {
                    fact.get("fact_id")
                    for fact in facts
                    if isinstance(fact, dict) and isinstance(fact.get("fact_id"), str)
                }
                if len(fact_ids) != len(facts):
                    issues.append(f"{path}.state_authority.facts: every fact_id must be unique")
                required_fact_fields = {
                    "fact_id", "object_id", "attribute", "value", "writer_task_id",
                    "supersedes_fact_id", "effective_from", "valid_until",
                }
                for fact_index, fact in enumerate(facts):
                    if not isinstance(fact, dict) or set(fact) != required_fact_fields:
                        issues.append(f"{path}.state_authority.facts[{fact_index}]: invalid fact fields")
                        continue
                    for task_field in ("writer_task_id", "effective_from"):
                        if not isinstance(fact.get(task_field), str) or _TASK_RE.fullmatch(fact[task_field]) is None:
                            issues.append(f"{path}.state_authority.facts[{fact_index}].{task_field}: invalid task ID")
        rubrics = row.get("global_rubric_ids")
        if not isinstance(rubrics, list) or not all(_is_nonempty_string(value) for value in rubrics):
            issues.append(f"{path}.global_rubric_ids: string list required")
        tasks = row.get("tasks")
        if not isinstance(tasks, list):
            issues.append(f"{path}.tasks: list required")
            continue
        if len(tasks) != expected_tasks_per_user:
            issues.append(f"{path}: expected exactly {expected_tasks_per_user} tasks, found {len(tasks)}")
        expected_runtime_tasks = runtime_row.get("tasks") or []
        for task_index, task in enumerate(tasks, start=1):
            if task_index > len(expected_runtime_tasks):
                break
            runtime_task = expected_runtime_tasks[task_index - 1]
            key_value = runtime_task.get("task_key") if isinstance(runtime_task, dict) else None
            expected_key = (
                (key_value.get("persona_id"), key_value.get("task_id"))
                if isinstance(key_value, dict)
                else (str(persona_id), f"task_{task_index:03d}")
            )
            status = _validate_eval_task(
                task,
                path=f"{path}.tasks[{task_index - 1}]",
                expected_key=expected_key,
                expected_index=task_index,
                fact_ids=fact_ids,
                issues=issues,
            )
            if isinstance(task, dict):
                key = task.get("task_key")
                if isinstance(key, dict) and isinstance(key.get("persona_id"), str) and isinstance(key.get("task_id"), str):
                    task_key = (key["persona_id"], key["task_id"])
                    eval_keys.append(task_key)
                    eval_tasks[task_key] = task
                    if status == "eligible":
                        eligible.add(task_key)
                    elif status == "excluded":
                        excluded.add(task_key)
        if isinstance(persona_id, str):
            if persona_id in eval_by_persona:
                issues.append(f"eval: duplicate persona_id {persona_id}")
            else:
                eval_by_persona[persona_id] = row
    if eval_keys != runtime_keys:
        issues.append("Eval task keys/order do not exactly match runtime task keys/order")
    if eligible & excluded:
        issues.append("eligibility: task cannot be both eligible and excluded")
    if eligible | excluded != set(runtime_keys):
        missing = set(runtime_keys) - (eligible | excluded)
        issues.append(f"eligibility: must cover all runtime task keys; missing={len(missing)}")
    if issues:
        raise AggregateRuntimeValidationError(issues)
    campaign_revision = (
        runtime["campaign_revision"]
        if runtime_has_provenance
        else derive_campaign_revision(runtime_lifeline_path, eval_path)
    )
    return AggregateRuntimeBundle(
        campaign_revision=campaign_revision,
        dataset=dataset,
        runtime_lifeline_path=runtime_lifeline_path,
        eval_path=eval_path,
        persona_ids=tuple(persona_ids),
        task_keys=tuple(runtime_keys),
        eligible_task_keys=frozenset(eligible),
        excluded_task_keys=frozenset(excluded),
        runtime_payload=copy.deepcopy(runtime),
        eval_payload=copy.deepcopy(evaluation),
        _runtime_lifelines=copy.deepcopy(runtime_by_persona),
        _eval_lifelines=copy.deepcopy(eval_by_persona),
        _runtime_tasks=copy.deepcopy(runtime_tasks),
        _eval_tasks=copy.deepcopy(eval_tasks),
    )


def _task_pair(
    bundle: AggregateRuntimeBundle, persona_id: str, task_id: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    key = (persona_id, task_id)
    try:
        return (
            bundle._runtime_tasks[key],
            bundle._eval_tasks[key],
            bundle._eval_lifelines[persona_id],
        )
    except KeyError as error:
        raise KeyError(f"unknown aggregate task {persona_id}/{task_id}") from error


def _memory_hidden_paths(value: Any, *, path: str = "$retrieved_memory") -> list[str]:
    result: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in _MEMORY_FORBIDDEN_KEYS:
                result.append(child_path)
            result.extend(_memory_hidden_paths(child, path=child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            result.extend(_memory_hidden_paths(child, path=f"{path}[{index}]"))
    return result


def _validate_transcript(turns: Any, *, label: str) -> None:
    if not isinstance(turns, list):
        raise ValueError(f"{label} must be a list of natural dialogue turns")
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict) or set(turn) != {"role", "content"}:
            raise ValueError(f"{label}[{index}] must contain exactly role/content")
        if turn["role"] not in {"user", "assistant"} or not isinstance(turn["content"], str):
            raise ValueError(f"{label}[{index}] has invalid role/content")


def _validated_retrieved_memory(
    bundle: AggregateRuntimeBundle,
    persona_id: str,
    current_task_index: int,
    retrieved_memory: Any,
    *,
    enforce_context_shape: bool = True,
    max_records: int | None = 50,
) -> list[dict[str, Any]]:
    if not isinstance(retrieved_memory, list):
        raise ValueError("retrieved memory must be on-policy transcript records")
    # The 50-record limit is the *single-turn* native candidate-pool limit.
    # Evaluator input is the union of up to three agent turns, so it must not
    # apply that per-turn cap to the accumulated evidence.
    if max_records is not None and len(retrieved_memory) > max_records:
        raise ValueError("retrieved memory exceeds the candidate inventory")
    violations = _memory_hidden_paths(retrieved_memory)
    if violations:
        raise ValueError(
            "retrieved memory must be on-policy transcript, not state/authority data: "
            + ", ".join(violations)
        )
    result: list[dict[str, Any]] = []
    for index, record in enumerate(retrieved_memory):
        if not isinstance(record, dict) or "source_turns" not in record:
            raise ValueError(f"retrieved memory[{index}] must contain source_turns")
        extras = set(record) - _RETRIEVED_MEMORY_KEYS
        if extras:
            raise ValueError(
                "retrieved memory must be on-policy transcript records; "
                f"unsupported fields={sorted(extras)}"
            )
        _validate_transcript(record["source_turns"], label=f"retrieved memory[{index}].source_turns")
        key = record.get("task_key")
        if key is not None:
            issues: list[str] = []
            parsed = _task_key(key, path=f"retrieved memory[{index}].task_key", issues=issues)
            if issues or parsed is None:
                raise ValueError("; ".join(issues))
            if parsed[0] != persona_id or parsed not in bundle._runtime_tasks:
                raise ValueError("retrieved memory must come from the same persona's on-policy transcript")
            source_index = bundle._runtime_tasks[parsed]["task_index"]
            if source_index >= current_task_index:
                raise ValueError("retrieved memory must come from an earlier on-policy task")
        else:
            task_id = record.get("task_id")
            parsed = (persona_id, task_id) if isinstance(task_id, str) else None
            if parsed is None or parsed not in bundle._runtime_tasks:
                raise ValueError("retrieved memory must identify an earlier on-policy task")
            if bundle._runtime_tasks[parsed]["task_index"] >= current_task_index:
                raise ValueError("retrieved memory must come from an earlier on-policy task")
        result.append(copy.deepcopy(record))
    if enforce_context_shape and result:
        if result[0].get("retrieval_kind") != "recent" or result[0].get("rank") != 1:
            raise ValueError("retrieved memory must start with rank-1 recent memory")
        seen_task_ids = {
            str((result[0].get("task_key") or {}).get("task_id") or result[0].get("task_id"))
        }
        for expected_rank, record in enumerate(result[1:], start=2):
            if record.get("retrieval_kind") != "rag" or record.get("rank") != expected_rank:
                raise ValueError(
                    f"retrieved memory rank {expected_rank} must be the similarity-ranked older task"
                )
            task_id = str((record.get("task_key") or {}).get("task_id") or record.get("task_id"))
            if task_id in seen_task_ids:
                raise ValueError("recent and similarity-ranked memory records must be distinct")
            seen_task_ids.add(task_id)
    return result


def project_tested_agent_view(
    bundle: AggregateRuntimeBundle,
    persona_id: str,
    task_id: str,
    retrieved_memory: list[dict[str, Any]],
) -> dict[str, Any]:
    runtime_task, _, _ = _task_pair(bundle, persona_id, task_id)
    return {
        "persona_id": persona_id,
        "task_id": task_id,
        "task_index": runtime_task["task_index"],
        "request": copy.deepcopy(runtime_task["request"]),
        "attachment": copy.deepcopy(runtime_task["attachment"]),
        "retrieved_memory": _validated_retrieved_memory(
            bundle, persona_id, runtime_task["task_index"], retrieved_memory
        ),
    }


def project_simulator_view(
    bundle: AggregateRuntimeBundle, persona_id: str, task_id: str
) -> dict[str, Any]:
    runtime_task, _, _ = _task_pair(bundle, persona_id, task_id)
    return {
        "persona_id": persona_id,
        "task_id": task_id,
        "task_index": runtime_task["task_index"],
        "request": copy.deepcopy(runtime_task["request"]),
        "attachment": copy.deepcopy(runtime_task["attachment"]),
        "cues": copy.deepcopy(runtime_task["cues"]),
        "private_goal": copy.deepcopy(runtime_task["private_goal"]),
    }


def project_evaluator_view(
    bundle: AggregateRuntimeBundle,
    persona_id: str,
    task_id: str,
    *,
    transcript: list[dict[str, Any]],
    retrieved_memory: list[dict[str, Any]],
    tested_agent_answer: str,
) -> dict[str, Any]:
    runtime_task, eval_task, eval_lifeline = _task_pair(bundle, persona_id, task_id)
    _validate_transcript(transcript, label="transcript")
    if not isinstance(tested_agent_answer, str):
        raise ValueError("tested_agent_answer must be a string")
    memory = _validated_retrieved_memory(
        bundle,
        persona_id,
        runtime_task["task_index"],
        retrieved_memory,
        enforce_context_shape=False,
        max_records=None,
    )
    return {
        "persona_id": persona_id,
        "task_id": task_id,
        "task_index": runtime_task["task_index"],
        "runtime_surface": {
            key: copy.deepcopy(runtime_task[key])
            for key in ("request", "attachment", "cues", "private_goal")
        },
        "need_exact": copy.deepcopy(eval_task["need_exact"]),
        "view_mappings": copy.deepcopy(eval_task["view_mappings"]),
        "checks": copy.deepcopy(eval_task["checks"]),
        "state_authority": copy.deepcopy(eval_lifeline["state_authority"]),
        "global_rubric_ids": copy.deepcopy(eval_lifeline["global_rubric_ids"]),
        "memory": copy.deepcopy(eval_task["memory"]),
        "metric_eligibility": copy.deepcopy(eval_task["metric_eligibility"]),
        "transcript": copy.deepcopy(transcript),
        "retrieved_memory": memory,
        "tested_agent_answer": tested_agent_answer,
    }


def validation_summary(bundle: AggregateRuntimeBundle) -> dict[str, Any]:
    return {
        "status": "valid",
        "dataset": bundle.dataset,
        "campaign_revision": bundle.campaign_revision,
        "persona_count": len(bundle.persona_ids),
        "task_count": len(bundle.task_keys),
        "eligible_task_count": len(bundle.eligible_task_keys),
        "excluded_task_count": len(bundle.excluded_task_keys),
    }

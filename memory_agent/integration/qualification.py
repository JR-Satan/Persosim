from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .freeze import verify_population_manifest


QUALIFICATION_FILTER_ID = "interaction_success_and_evaluator_pass_true_v1"
QUALIFIED_POOL_SCHEMA_VERSION = "personsim_qualified_population_pool_v1"
PROVENANCE_POLICY_ID = "all_source_task_ids_evaluator_pass_true_v1"
SOURCE_ARTIFACT_NAMES = frozenset({
    "run_config.json", "summary.json", "posthoc_summary.json",
    "interaction_results.jsonl", "evaluation_inputs.jsonl",
    "task_results.jsonl", "evaluation_results.jsonl", "memory_records.jsonl",
})


def _file_sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"required Lifelong artifact is missing: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Lifelong artifact contains a non-object row: {path}")
    return rows


def _task_id(row: dict[str, Any]) -> str:
    task_key = row.get("task_key") or {}
    value = task_key.get("task_id") or row.get("task_id") or (row.get("evaluation") or {}).get("task_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Lifelong row is missing task identity")
    return value


def _task_map(rows: list[dict[str, Any]], *, label: str,
              source_run_id: str, persona_id: str, latest: bool = False) -> dict[str, dict[str, Any]]:
    mapped: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = _task_id(row)
        key = row.get("task_key")
        if not isinstance(key, dict) or key.get("persona_id") != persona_id:
            raise ValueError(f"{label} persona identity differs from its source")
        # Memory records use the enclosing immutable run binding rather than a
        # redundant run_id. Other runtime evidence carries an explicit run_id.
        if ((label != "memory" and row.get("run_id") != source_run_id)
                or ("run_id" in row and row["run_id"] != source_run_id)):
            raise ValueError(f"{label} run identity differs from its source")
        if task_id in mapped and not latest:
            raise ValueError(f"duplicate {label} task identity: {task_id}")
        mapped[task_id] = row
    return mapped


def _source_inventory(runtime_dir: Path, *, source_run_id: str, persona_id: str,
                      required_task_count: int) -> list[str]:
    def document(name: str) -> dict[str, Any]:
        value = json.loads((runtime_dir / name).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Lifelong source document must be an object")
        if (value.get("run_id") != source_run_id or value.get("persona_id") != persona_id
                or value.get("setting") != "lifelong"):
            raise ValueError("Lifelong source document identity differs from frozen pool")
        return value

    from personsim_eval.aggregate_runner import AggregateLifelineRunner
    from personsim_eval.posthoc import (POSTHOC_JUDGING_SCHEMA_VERSION, _artifact_identity,
        _frozen_inputs, _history_binding_matches, _interaction_inventory, _transcript_view)

    config = document("run_config.json")
    if config.get("schema_version") != "personsim_run_config_v2":
        raise ValueError("Lifelong run configuration schema mismatch")
    task_ids = config.get("task_ids")
    if (not isinstance(task_ids, list) or len(task_ids) != required_task_count
            or any(not isinstance(t, str) or not t.strip() for t in task_ids)
            or len(set(task_ids)) != len(task_ids)):
        raise ValueError("Lifelong configured task inventory is incomplete")
    run = document("summary.json")
    posthoc = document("posthoc_summary.json")
    if any(value.get("schema_version") != "personsim_lifelong_summary_v1" for value in (run, posthoc)):
        raise ValueError("Lifelong summary schema mismatch")
    judging = posthoc.get("posthoc_judging")
    if (not isinstance(judging, dict) or judging.get("schema_version") != POSTHOC_JUDGING_SCHEMA_VERSION
            or posthoc.get("posthoc_judging_sha256") != AggregateLifelineRunner._json_sha256(judging)
            or judging.get("strategy") != config.get("evaluation_strategy")
            or (judging.get("primary") or {}).get("model") != (config.get("models") or {}).get("evaluator")
            or (judging.get("secondary") or {}).get("model") != config.get("evaluator_secondary_model")):
        raise ValueError("Lifelong judge identity differs from frozen run configuration")
    if any(type(document.get(field)) is not int for document, fields in (
            (run, ("selected_task_count", "interaction_completed_task_count")),
            (posthoc, ("selected_task_count", "evaluated_task_count"))) for field in fields):
        raise ValueError("Lifelong phase counts must be integer inventories")
    if (run.get("status") not in {"run_complete", "complete"}
            or run.get("selected_task_count") != required_task_count
            or run.get("interaction_completed_task_count") != required_task_count):
        raise ValueError("Lifelong run phase is incomplete")
    if (posthoc.get("status") != "complete"
            or posthoc.get("selected_task_count") != required_task_count
            or posthoc.get("evaluated_task_count") != required_task_count
            or any(posthoc.get(field) != [] for field in (
                "failed_task_ids", "missing_input_task_ids", "missing_interaction_task_ids"))):
        raise ValueError("Lifelong post-hoc phase is incomplete")
    maps = {}
    for name, label in (("task_results.jsonl", "task-result"),
                        ("evaluation_results.jsonl", "evaluation"),
                        ("memory_records.jsonl", "memory"),
                        ("interaction_results.jsonl", "interaction"),
                        ("evaluation_inputs.jsonl", "frozen-input")):
        maps[label] = _task_map(_read_jsonl(runtime_dir / name), label=label,
                               source_run_id=source_run_id, persona_id=persona_id,
                               latest=label == "evaluation")
        if set(maps[label]) != set(task_ids):
            raise ValueError("Lifelong task/evaluation/memory inventory is incomplete")
    inputs, input_hashes, indices = _frozen_inputs(
        list(maps["frozen-input"].values()), run_id=source_run_id, persona_id=persona_id)
    interactions = _interaction_inventory(list(maps["interaction"].values()), run_id=source_run_id, persona_id=persona_id)
    qualified = []
    for task_id in task_ids:
        row = maps["evaluation"][task_id]
        _artifact_identity(row, run_id=source_run_id, persona_id=persona_id,
                           schema="personsim_async_evaluation_v1", label="native evaluation")
        if not _history_binding_matches(row, input_hash=input_hashes[task_id], judging=judging,
                                        task_index=indices[task_id]):
            raise ValueError("Lifelong evaluation input/judge binding drift")
        for label in ("task-result", "memory", "interaction"):
            if (type(maps[label][task_id].get("task_index")) is not int
                    or maps[label][task_id]["task_index"] != indices[task_id]):
                raise ValueError("Lifelong source task indices differ")
        if _transcript_view(interactions[task_id]["transcript"], label="interaction") != _transcript_view(
                inputs[task_id]["current_transcript"], label="frozen input"):
            raise ValueError("Lifelong frozen input differs from interaction transcript")
        current = maps["evaluation"][task_id].get("evaluation")
        merged = maps["task-result"][task_id].get("evaluation")
        frozen = maps["frozen-input"][task_id].get("evaluator_input")
        if not isinstance(frozen, dict) or frozen.get("task_id") != task_id:
            raise ValueError("Lifelong frozen-input task identity differs from inventory")
        if (not isinstance(current, dict) or type(current.get("pass")) is not bool
                or not isinstance(merged, dict) or merged.get("pass") is not current["pass"]):
            raise ValueError("Lifelong current evaluation is unresolved or differs from task result")
        successes = [maps[label][task_id].get("interaction_success")
                     for label in ("task-result", "memory", "interaction")]
        if any(type(value) is not bool for value in successes) or len(set(successes)) != 1:
            raise ValueError("Lifelong interaction-success inventory differs")
        if successes[0] and current["pass"]:
            qualified.append(task_id)
    return sorted(qualified)


def _evaluation_pass(row: dict[str, Any]) -> bool:
    evaluation = row.get("evaluation") or row
    return evaluation.get("pass") is True


def _resolve_reference(manifest_path: Path, reference: str) -> Path:
    path = (manifest_path.parent / reference).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"qualified-pool reference is missing: {path}")
    return path


def build_qualified_population_manifest(
    *,
    frozen_population_manifest_path: Path,
    lifelong_run_root: Path,
    output_path: Path,
    required_task_count: int = 50,
) -> dict[str, Any]:
    """Freeze evaluator-qualified task provenance beside an immutable native pool.

    Native candidates may be summaries backed by multiple task IDs.  The runtime
    therefore admits a candidate only when *every* listed source task is in this
    manifest, preventing an ineligible source from leaking through aggregation.
    """
    if required_task_count < 1:
        raise ValueError("required_task_count must be positive")
    frozen_population_manifest_path = frozen_population_manifest_path.resolve()
    lifelong_run_root = lifelong_run_root.resolve()
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"qualified population manifest already exists: {output_path}")
    base = verify_population_manifest(frozen_population_manifest_path)
    if not lifelong_run_root.is_dir():
        raise FileNotFoundError(f"Lifelong run root is missing: {lifelong_run_root}")
    source_run_id = str(base["source_run_id"])
    memory_system = str(base["memory_system"])
    users = []
    for pool_user in base["users"]:
        persona_id = str(pool_user["persona_id"])
        runtime_dir = lifelong_run_root / "users" / persona_id / "runtime" / source_run_id
        if (type(pool_user.get("completed_task_count")) is not int
                or pool_user["completed_task_count"] != required_task_count):
            raise ValueError("frozen pool task inventory differs from source run")
        qualified_task_ids = _source_inventory(
            runtime_dir, source_run_id=source_run_id, persona_id=persona_id,
            required_task_count=required_task_count,
        )
        users.append(
            {
                "persona_id": persona_id,
                "source_runtime_dir": str(runtime_dir),
                "source_artifacts": {
                    name: _file_sha256(runtime_dir / name)
                    for name in sorted(SOURCE_ARTIFACT_NAMES)
                },
                "source_task_count": required_task_count,
                "eligible_task_count": len(qualified_task_ids),
                "eligible_task_ids": qualified_task_ids,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": QUALIFIED_POOL_SCHEMA_VERSION,
        "memory_system": memory_system,
        "source_run_id": source_run_id,
        "frozen_population_manifest": {
            "path": str(frozen_population_manifest_path),
            "sha256": _file_sha256(frozen_population_manifest_path),
        },
        "eligibility_filter": {
            "id": QUALIFICATION_FILTER_ID,
            "requires": ["interaction_success=true", "evaluator.pass=true"],
        },
        "candidate_provenance_policy_id": PROVENANCE_POLICY_ID,
        "user_count": len(users),
        "source_task_count": sum(row["source_task_count"] for row in users),
        "eligible_task_count": sum(row["eligible_task_count"] for row in users),
        "users": users,
    }
    output_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_qualified_population_manifest(path: Path) -> dict[str, Any]:
    path = path.resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != QUALIFIED_POOL_SCHEMA_VERSION:
        raise ValueError("unsupported qualified population manifest schema")
    if (manifest.get("eligibility_filter") or {}).get("id") != QUALIFICATION_FILTER_ID:
        raise ValueError("qualified population manifest does not enforce evaluator-pass-only eligibility")
    if manifest.get("candidate_provenance_policy_id") != PROVENANCE_POLICY_ID:
        raise ValueError("qualified population manifest has an unsupported provenance policy")
    frozen = manifest.get("frozen_population_manifest") or {}
    frozen_path = Path(str(frozen.get("path") or "")).resolve()
    if not frozen_path.is_file() or _file_sha256(frozen_path) != frozen.get("sha256"):
        raise ValueError("qualified population manifest frozen-pool binding drift")
    base = verify_population_manifest(frozen_path)
    if base.get("memory_system") != manifest.get("memory_system") or base.get("source_run_id") != manifest.get("source_run_id"):
        raise ValueError("qualified population manifest differs from its frozen pool")
    expected_users = [str(row["persona_id"]) for row in base["users"]]
    users = manifest.get("users")
    if not isinstance(users, list) or [row.get("persona_id") for row in users] != expected_users:
        raise ValueError("qualified population user inventory differs from frozen pool")
    if type(manifest.get("user_count")) is not int or manifest["user_count"] != len(users):
        raise ValueError("qualified population user count differs from inventory")
    total = 0
    source_total = 0
    for row, pool_user in zip(users, base["users"]):
        task_ids = row.get("eligible_task_ids")
        if (not isinstance(task_ids, list) or any(not isinstance(t, str) or not t for t in task_ids)
                or task_ids != sorted(set(task_ids))):
            raise ValueError("qualified population task inventory is invalid")
        if type(row.get("eligible_task_count")) is not int or row["eligible_task_count"] != len(task_ids):
            raise ValueError("qualified population eligible-task count differs from inventory")
        count = row.get("source_task_count")
        if type(count) is not int or count < 1 or count != pool_user.get("completed_task_count"):
            raise ValueError("qualified population source-task count differs from frozen inventory")
        runtime_dir = Path(str(row.get("source_runtime_dir") or ""))
        artifacts = row.get("source_artifacts")
        if not isinstance(artifacts, dict) or set(artifacts) != SOURCE_ARTIFACT_NAMES:
            raise ValueError("qualified population source-artifact inventory is incomplete")
        for name, digest in artifacts.items():
            artifact = runtime_dir / name
            if not artifact.is_file() or _file_sha256(artifact) != digest:
                raise ValueError("qualified population source-artifact hash drift")
        actual = _source_inventory(runtime_dir, source_run_id=str(base["source_run_id"]),
                                   persona_id=str(row["persona_id"]), required_task_count=count)
        if task_ids != actual:
            raise ValueError("qualified population eligibility differs from current source evaluations")
        total += len(task_ids)
        source_total += count
    if type(manifest.get("eligible_task_count")) is not int or manifest["eligible_task_count"] != total:
        raise ValueError("qualified population total eligibility count differs from user inventories")
    if type(manifest.get("source_task_count")) is not int or manifest["source_task_count"] != source_total:
        raise ValueError("qualified population total source count differs from user inventories")
    return manifest


def qualified_task_ids_by_user(manifest: dict[str, Any]) -> dict[str, frozenset[str]]:
    return {
        str(row["persona_id"]): frozenset(str(task_id) for task_id in row["eligible_task_ids"])
        for row in manifest["users"]
    }

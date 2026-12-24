from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime_prompts import scaling_peer_policy_for_filter
from .scaling_preflight import (
    SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    SCALING_PEER_RETRIEVAL_SCOPE,
)


SOURCE_MEMORY_FILES = (
    "memory_bank.json",
    "memory_bank.jsonl",
    "memory_index.sqlite3",
    "model_summary.json",
    "results_overview.json",
    "results_overview.md",
    "peer_memory_eligibility.jsonl",
)
BASELINE_FILES = (
    "run_config.json",
    "summary.json",
    "task_results.jsonl",
    "posthoc_summary.json",
    "evaluation_inputs.jsonl",
    "evaluation_results.jsonl",
    "interaction_results.jsonl",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _copy_verified(
    source: Path,
    destination: Path,
    *,
    workspace_root: Path,
) -> dict[str, Any]:
    if not source.is_file():
        raise ValueError(f"required source file is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_hash = _sha256(source)
    shutil.copy2(source, destination)
    copied_hash = _sha256(destination)
    if copied_hash != source_hash:
        raise RuntimeError(f"copied artifact hash mismatch: {destination}")
    return {
        "name": destination.name,
        "source_path": str(source),
        "workspace_path": destination.relative_to(workspace_root).as_posix(),
        "bytes": destination.stat().st_size,
        "sha256": copied_hash,
    }


def _workspace_readme(manifest: dict[str, Any]) -> str:
    conditions = "\n".join(
        f"- `{row['condition_id']}`: {row['candidate_mode']}, K={row['peer_k']}"
        for row in manifest["conditions"]
    )
    targets = ", ".join(f"`{value}`" for value in manifest["target_persona_ids"])
    return f"""# DeepSeek Scaling K workspace

Status: **prepared, not started**

This directory is isolated from the Lifelong source run. Files under
`source_memory/` are verified copies and must be opened read-only during Scaling.
No model, evaluator, simulator, or query-embedding calls have been made here.

## Targets

{targets}

## Conditions

{conditions}

`K=0` is copied under `baseline_lifelong/` and is not rerun.
Its User Simulator is `{manifest['baseline']['models']['user_simulator']}`, while guarded
K>0 uses `{manifest['execution_models']['user_simulator']}`. Treat K=0 as a reference,
not a strict single-variable causal baseline.

Each condition/persona directory starts empty. Its self-memory must be created only
from that condition's own new on-policy Scaling lifeline. Selecting one peer memory
deletes every remaining candidate memory from that peer before the next Top-K pick.

Peer memories are cross-user, non-authoritative work examples. They may transfer only
procedure, structure, formatting, or generic reasoning. Their personal facts must never
be copied, inferred, confirmed, or substituted for the target user's facts. This is
enforced by policy `{manifest['peer_memory_policy_id']}` and frozen in every run config.

K applies to each of two retrieval stages. Stage one uses the opening user turn. Stage
two uses both user turns and replaces stage one. Any later tested-agent turn reuses the
stage-two selection. Each prompt sees exactly K peer users; task-level union is K to 2K.

The campaign pauses after the four frozen pilot lifelines (200 evaluated task runs).
It writes a checkpoint report and requires an explicit continue command before any
remaining lifeline can start.

Planned lifelines: {manifest['planned_user_lifeline_runs']}

Planned tasks: {manifest['planned_task_runs']}
"""


def initialize_scaling_workspace(
    *,
    preflight_path: Path,
    experiment_root: Path,
) -> dict[str, Any]:
    preflight_path = preflight_path.resolve()
    experiment_root = experiment_root.resolve()
    if experiment_root.exists():
        raise FileExistsError(f"Scaling experiment root already exists: {experiment_root}")
    stage = experiment_root.with_name(experiment_root.name + ".preparing")
    if stage.exists():
        raise FileExistsError(f"Scaling preparation directory already exists: {stage}")
    preflight = _read_json(preflight_path)
    peer_policy = scaling_peer_policy_for_filter(
        str((preflight.get("source_memory_bank") or {}).get("peer_memory_eligibility_filter") or "interaction_success_and_evaluator_pass_true_v1")
    )
    if (
        preflight.get("schema_version") != "personsim_scaling_k_preflight_v3"
        or preflight.get("status") != "ready"
        or (preflight.get("peer_memory_authority") or {}).get("policy_id")
        != peer_policy["policy_id"]
        or (preflight.get("peer_memory_authority") or {}).get(
            "tested_agent_prompt_sha256"
        )
        != peer_policy["prompt_sha256"]
        or (preflight.get("peer_retrieval_policy") or {}).get("scope")
        != SCALING_PEER_RETRIEVAL_SCOPE
        or (preflight.get("peer_retrieval_policy") or {}).get("schedule_id")
        != SCALING_PEER_RETRIEVAL_SCHEDULE_ID
        or int((preflight.get("checkpoint_policy") or {}).get("first_pause_after_task_runs") or 0)
        not in {0, 200}
    ):
        raise ValueError("Scaling preflight is not ready")

    bank_source = Path(preflight["source_memory_bank"]["json_path"]).resolve().parent
    if experiment_root == bank_source or bank_source in experiment_root.parents:
        raise ValueError("Scaling output must not be placed inside the Lifelong source model directory")
    stage.mkdir(parents=True)
    (stage / "source_memory").mkdir()
    (stage / "baseline_lifelong").mkdir()
    (stage / "conditions").mkdir()
    (stage / "aggregate").mkdir()
    (stage / "logs").mkdir()
    (stage / "config").mkdir()

    source_inventory = []
    for name in SOURCE_MEMORY_FILES:
        source_inventory.append(
            _copy_verified(
                bank_source / name,
                stage / "source_memory" / name,
                workspace_root=stage,
            )
        )
    expected_hashes = {
        str(row.get("name")): row.get("sha256")
        for row in preflight["source_memory_bank"].get("artifact_inventory") or []
    }
    if set(expected_hashes) != set(SOURCE_MEMORY_FILES) or any(
        not value for value in expected_hashes.values()
    ):
        raise ValueError("Scaling preflight is missing its frozen source inventory")
    for row in source_inventory:
        expected = expected_hashes[row["name"]]
        if row["sha256"] != expected:
            raise ValueError(f"frozen preflight hash mismatch: {row['name']}")
    preflight_copy = _copy_verified(
        preflight_path,
        stage / "config" / "scaling_preflight.json",
        workspace_root=stage,
    )

    target_ids = [str(value) for value in preflight["selected_target_persona_ids"]]
    baseline_inventory: dict[str, list[dict[str, Any]]] = {}
    frozen_baselines = preflight.get("baseline_source_inventory") or {}
    for persona_id in target_ids:
        expected_baseline = {
            str(row.get("name")): row.get("sha256")
            for row in frozen_baselines.get(persona_id) or []
        }
        if set(expected_baseline) != set(BASELINE_FILES) or any(
            not value for value in expected_baseline.values()
        ):
            raise ValueError(f"{persona_id}: frozen baseline judgment inventory is incomplete")
        rows = []
        for name in BASELINE_FILES:
            copied = _copy_verified(
                bank_source / persona_id / name,
                stage / "baseline_lifelong" / persona_id / name,
                workspace_root=stage,
            )
            if copied["sha256"] != expected_baseline[name]:
                raise ValueError(f"frozen preflight hash mismatch: {persona_id}/{name}")
            rows.append(copied)
        baseline_inventory[persona_id] = rows

    condition_rows = []
    for condition in preflight["conditions"]:
        condition_id = str(condition["condition_id"])
        condition_dir = stage / "conditions" / condition_id
        condition_dir.mkdir()
        condition_manifest = {
            "schema_version": "personsim_scaling_condition_manifest_v3",
            "status": "pending",
            "condition_id": condition_id,
            "candidate_mode": condition["candidate_mode"],
            "peer_k": condition["peer_k"],
            "target_persona_ids": target_ids,
            "initial_self_memory": "empty",
            "peer_memory_source": "../../source_memory/memory_index.sqlite3",
            "semantic_evaluations_per_task": (preflight.get("evaluation_policy") or {}).get("semantic_evaluations_per_task", 1),
            "maximum_semantic_evaluations_per_task": (preflight.get("evaluation_policy") or {}).get("maximum_semantic_evaluations_per_task", 1),
            "disagreement_test": bool((preflight.get("evaluation_policy") or {}).get("disagreement_test")),
            "execution_models": preflight["execution_models"],
            "peer_memory_policy_id": peer_policy["policy_id"],
            "peer_memory_prompt_sha256": peer_policy["prompt_sha256"],
            "peer_memory_authority": "non_authoritative_procedure_only",
            "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
            "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
        }
        _write_json(condition_dir / "condition_manifest.json", condition_manifest)
        for persona_id in target_ids:
            (condition_dir / persona_id).mkdir()
        condition_rows.append(
            {
                "condition_id": condition_id,
                "candidate_mode": condition["candidate_mode"],
                "peer_k": condition["peer_k"],
                "relative_path": f"conditions/{condition_id}",
                "status": "pending",
            }
        )

    manifest = {
        "schema_version": "personsim_scaling_workspace_manifest_v3",
        "status": "prepared_not_started",
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "tested_agent_model": preflight["tested_agent_model"],
        "execution_models": preflight["execution_models"],
        "peer_memory_policy_id": peer_policy["policy_id"],
        "peer_memory_prompt_sha256": peer_policy["prompt_sha256"],
        "peer_memory_authority": preflight["peer_memory_authority"],
        "peer_retrieval_policy": preflight["peer_retrieval_policy"],
        "checkpoint_policy": preflight["checkpoint_policy"],
        "model_calls_made": 0,
        "target_persona_ids": target_ids,
        "conditions": condition_rows,
        "baseline": {
            **preflight["baseline"],
            "relative_path": "baseline_lifelong",
            "inventory": baseline_inventory,
        },
        "source_memory": {
            "relative_path": "source_memory",
            "access_policy": "read_only",
            "inventory": source_inventory,
        },
        "preflight": {
            "relative_path": "config/scaling_preflight.json",
            "sha256": preflight_copy["sha256"],
        },
        "planned_user_lifeline_runs": preflight["planned_user_lifeline_runs"],
        "planned_task_runs": preflight["planned_task_runs"],
        "planned_semantic_evaluator_results": preflight.get(
            "planned_semantic_evaluator_results"
        ),
        "aggregate_output_directory": "aggregate",
        "log_directory": "logs",
    }
    _write_json(stage / "workspace_manifest.json", manifest)
    (stage / "README.md").write_text(
        _workspace_readme(manifest),
        encoding="utf-8",
    )
    stage.replace(experiment_root)
    return manifest


def audit_scaling_workspace(*, experiment_root: Path) -> dict[str, Any]:
    experiment_root = experiment_root.resolve()
    manifest_path = experiment_root / "workspace_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Scaling workspace manifest is missing: {manifest_path}")
    manifest = _read_json(manifest_path)
    issues = []
    verified_files = 0
    target_ids = [str(value) for value in manifest["target_persona_ids"]]
    source_inventory = manifest["source_memory"]["inventory"]
    source_names = [str(row.get("name")) for row in source_inventory]
    if len(source_names) != len(set(source_names)) or set(source_names) != set(SOURCE_MEMORY_FILES):
        issues.append("source-memory inventory does not contain every frozen artifact exactly once")
    for persona_id in target_ids:
        baseline_rows = manifest["baseline"]["inventory"].get(persona_id) or []
        baseline_names = [str(row.get("name")) for row in baseline_rows]
        if len(baseline_names) != len(set(baseline_names)) or set(baseline_names) != set(BASELINE_FILES):
            issues.append(f"baseline judgment inventory is incomplete: {persona_id}")
    inventories = [source_inventory]
    inventories.extend(manifest["baseline"]["inventory"].values())
    for inventory in inventories:
        for row in inventory:
            relative = Path(str(row["workspace_path"]))
            if relative.is_absolute() or ".." in relative.parts:
                issues.append(f"unsafe workspace path: {row['workspace_path']}")
                continue
            path = experiment_root / relative
            if not path.is_file():
                issues.append(f"workspace file is missing: {relative.as_posix()}")
                continue
            if _sha256(path) != row["sha256"]:
                issues.append(f"workspace file hash changed: {relative.as_posix()}")
                continue
            verified_files += 1
    ledger_path = experiment_root / "source_memory" / "peer_memory_eligibility.jsonl"
    overview_path = experiment_root / "source_memory" / "results_overview.json"
    if ledger_path.is_file() and overview_path.is_file():
        overview = _read_json(overview_path)
        if overview.get("eligibility_ledger_sha256") != _sha256(ledger_path):
            issues.append("eligibility ledger hash differs from the frozen source overview")
    empty_lifeline_directories = 0
    for condition in manifest["conditions"]:
        condition_dir = experiment_root / str(condition["relative_path"])
        condition_manifest_path = condition_dir / "condition_manifest.json"
        if not condition_manifest_path.is_file():
            issues.append(f"condition manifest is missing: {condition['condition_id']}")
            continue
        condition_manifest = _read_json(condition_manifest_path)
        if condition_manifest.get("status") != "pending":
            issues.append(f"condition is not pending: {condition['condition_id']}")
        if condition_manifest.get("peer_memory_policy_id") != manifest.get("peer_memory_policy_id"):
            issues.append(f"condition peer-memory policy differs: {condition['condition_id']}")
        if (
            condition_manifest.get("peer_memory_prompt_sha256")
            != manifest.get("peer_memory_prompt_sha256")
        ):
            issues.append(f"condition prompt hash differs: {condition['condition_id']}")
        if condition_manifest.get("execution_models") != manifest.get("execution_models"):
            issues.append(f"condition execution models differ: {condition['condition_id']}")
        if condition_manifest.get("peer_retrieval_scope") != SCALING_PEER_RETRIEVAL_SCOPE:
            issues.append(f"condition retrieval scope differs: {condition['condition_id']}")
        if (
            condition_manifest.get("peer_retrieval_schedule_id")
            != SCALING_PEER_RETRIEVAL_SCHEDULE_ID
        ):
            issues.append(f"condition retrieval schedule differs: {condition['condition_id']}")
        for persona_id in target_ids:
            lifeline_dir = condition_dir / persona_id
            if not lifeline_dir.is_dir():
                issues.append(
                    f"condition target directory is missing: {condition['condition_id']}/{persona_id}"
                )
            elif any(lifeline_dir.iterdir()):
                issues.append(
                    f"condition target directory is not empty: {condition['condition_id']}/{persona_id}"
                )
            else:
                empty_lifeline_directories += 1
    if manifest.get("status") != "prepared_not_started":
        issues.append("workspace status is not prepared_not_started")
    if manifest.get("model_calls_made") != 0:
        issues.append("workspace reports model calls before experiment start")
    return {
        "schema_version": "personsim_scaling_workspace_audit_v1",
        "status": "ready_for_user_review" if not issues else "failed",
        "experiment_root": str(experiment_root),
        "verified_file_count": verified_files,
        "condition_count": len(manifest["conditions"]),
        "target_persona_count": len(target_ids),
        "empty_lifeline_directory_count": empty_lifeline_directories,
        "model_calls_made": manifest.get("model_calls_made"),
        "issues": issues,
    }

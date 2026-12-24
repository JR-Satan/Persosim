from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401

from personsim_eval import posthoc  # noqa: E402
from personsim_eval.aggregate_runner import AggregateLifelineRunner  # noqa: E402


SYSTEMS = ("a_mem", "mem0", "lightmem", "structmem")


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Scaling K=2 summary requires {label}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Scaling K=2 {label} must be a JSON object")
    return value


def _summary_count(summary: dict[str, Any], field: str, expected: int) -> None:
    if type(summary.get(field)) is not int or summary[field] != expected:
        raise ValueError(f"Scaling K=2 post-hoc completion count drift: {field}")


def _validate_user(
    *,
    runtime: Path,
    system: str,
    run_id: str,
    persona_id: str,
    scaling_preflight_path: Path | None = None,
    pool_manifest_path: Path | None = None,
) -> dict[str, Any]:
    config = _read_json(runtime / "run_config.json", "run_config.json")
    if (
        config.get("schema_version") != "personsim_run_config_v2"
        or config.get("run_id") != run_id
        or config.get("persona_id") != persona_id
        or config.get("memory_system") != system
        or not config.get("native_protocol")
        or config.get("evaluation_deferred") is not True
        or not posthoc.is_native_k2_run_config(config)
    ):
        raise ValueError(
            "Scaling K=2 summary refuses smoke, non-native, or identity-drifted run configs"
        )
    strategy = config.get("evaluation_strategy") or "single"
    if scaling_preflight_path is None or pool_manifest_path is None:
        raise ValueError(
            "Scaling K=2 summary requires explicit --scaling-preflight and --pool-manifest"
        )
    from integration.scaling_preflight import validate_scaling_preflight_artifact

    validated_preflight = validate_scaling_preflight_artifact(
        scaling_preflight_path=scaling_preflight_path,
        pool_manifest_path=pool_manifest_path,
        memory_system=system,
        target_user_id=persona_id,
        peer_k=2,
        run_config=config,
        evaluation_strategy=strategy,
    )
    native_binding = posthoc.native_k2_judging_binding(config, strategy=strategy)
    if native_binding["native_scaling_preflight_sha256"] != validated_preflight.sha256:
        raise ValueError("Scaling K=2 validated preflight identity mismatch")
    selected = config.get("task_ids")
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(task_id, str) or not task_id for task_id in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Scaling K=2 run config has an invalid task inventory")
    task_ids = tuple(selected)

    inputs, input_hashes, input_indices = posthoc._frozen_inputs(
        _rows(runtime / "evaluation_inputs.jsonl"),
        run_id=run_id,
        persona_id=persona_id,
    )
    if set(inputs) != set(task_ids):
        raise ValueError("Scaling K=2 frozen-input inventory is incomplete or drifted")

    judged = _read_json(runtime / "posthoc_summary.json", "posthoc_summary.json")
    if (
        judged.get("status") != "complete"
        or judged.get("run_id") != run_id
        or judged.get("persona_id") != persona_id
        or judged.get("setting") != "scaling"
        or judged.get("evaluation_deferred") is not False
        or judged.get("unresolved_tasks") != 0
        or judged.get("failed_task_ids") != []
        or judged.get("missing_input_task_ids") != []
        or judged.get("missing_interaction_task_ids") != []
    ):
        raise ValueError("Scaling K=2 summary requires complete post-hoc judging")
    for field in (
        "selected_task_count",
        "completed_task_count",
        "interaction_completed_task_count",
        "evaluated_task_count",
    ):
        _summary_count(judged, field, len(task_ids))
    _summary_count(judged, "degraded_task_count", 0)

    judging = judged.get("posthoc_judging")
    judging_hash = judged.get("posthoc_judging_sha256")
    if (
        not isinstance(judging, dict)
        or judging_hash != AggregateLifelineRunner._json_sha256(judging)
        or judging.get("strategy") != strategy
        or not posthoc.native_k2_binding_matches(config, judging, strategy=strategy)
    ):
        raise ValueError("Scaling K=2 post-hoc judge/preflight binding is missing or drifted")

    current_rows = _rows(runtime / "task_results.jsonl")
    current_by_task: dict[str, dict[str, Any]] = {}
    for row in current_rows:
        task_id = posthoc._artifact_identity(
            row,
            run_id=run_id,
            persona_id=persona_id,
            schema="personsim_task_run_v1",
            label="current task result",
        )
        if task_id in current_by_task:
            raise ValueError("Scaling K=2 current task results contain duplicates")
        if type(row.get("interaction_success")) is not bool or row.get("degraded") is True:
            raise ValueError("Scaling K=2 current task result is incomplete")
        current_by_task[task_id] = row
    if set(current_by_task) != set(task_ids):
        raise ValueError("Scaling K=2 current task inventory is incomplete or drifted")

    history_by_task: dict[str, list[dict[str, Any]]] = {}
    for row in _rows(runtime / "evaluation_results.jsonl"):
        task_id = posthoc._artifact_identity(
            row,
            run_id=run_id,
            persona_id=persona_id,
            schema="personsim_async_evaluation_v1",
            label="evaluation history",
        )
        if not isinstance(row.get("evaluation"), dict):
            raise ValueError("Scaling K=2 evaluation history has an invalid verdict")
        history_by_task.setdefault(task_id, []).append(row)
    if set(history_by_task) != set(task_ids):
        raise ValueError("Scaling K=2 evaluation-history inventory is incomplete or drifted")

    passed = 0
    interactions = 0
    for task_id in task_ids:
        current = current_by_task[task_id]
        latest = history_by_task[task_id][-1]
        evaluation = current.get("evaluation")
        latest_evaluation = latest.get("evaluation")
        if (
            not isinstance(evaluation, dict)
            or type(evaluation.get("pass")) is not bool
            or type(latest_evaluation.get("pass")) is not bool
            or current.get("task_index") != input_indices[task_id]
            or evaluation != latest_evaluation
            or current.get("evaluation_voting") != latest.get("evaluation_voting")
            or not posthoc._history_binding_matches(
                latest,
                input_hash=input_hashes[task_id],
                judging=judging,
                task_index=input_indices[task_id],
            )
        ):
            raise ValueError(
                "Scaling K=2 requires exactly one current, resolved, bound verdict per task"
            )
        passed += evaluation["pass"] is True
        interactions += current["interaction_success"] is True

    return {
        "task_count": len(task_ids),
        "evaluated_task_count": len(task_ids),
        "passed_task_count": passed,
        "interaction_success_count": interactions,
        "native_binding": native_binding,
    }


def summarize_run(
    *,
    output_root: Path,
    run_id: str,
    scaling_preflights: dict[str, Path] | None = None,
    pool_manifests: dict[str, Path] | None = None,
) -> dict[str, dict[str, Any]]:
    output_root = output_root.resolve()
    summary: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        user_root = output_root / system / "scaling" / run_id / "users"
        users = sorted(path for path in user_root.glob("*") if path.is_dir())
        if not users:
            raise ValueError(
                f"Scaling K=2 summary has no included native users for system: {system}"
            )
        totals = {
            "completed_users": 0,
            "expected_user_count": len(users),
            "task_count": 0,
            "evaluated_task_count": 0,
            "passed_task_count": 0,
            "interaction_success_count": 0,
        }
        preflight_path = (scaling_preflights or {}).get(system)
        pool_path = (pool_manifests or {}).get(system)
        bindings: list[dict[str, Any]] = []
        for user in users:
            runtime = user / "runtime" / run_id
            row = _validate_user(
                runtime=runtime,
                system=system,
                run_id=run_id,
                persona_id=user.name,
                scaling_preflight_path=preflight_path,
                pool_manifest_path=pool_path,
            )
            totals["completed_users"] += 1
            for field in (
                "task_count",
                "evaluated_task_count",
                "passed_task_count",
                "interaction_success_count",
            ):
                totals[field] += row[field]
            bindings.append(row["native_binding"])
        first_binding = bindings[0]
        if any(binding != first_binding for binding in bindings[1:]):
            raise ValueError(
                f"Scaling K=2 preflight/evaluator binding differs within system: {system}"
            )
        totals["expected_task_count"] = totals["task_count"]
        totals["scaling_preflight_schema_version"] = first_binding[
            "native_scaling_preflight_schema_version"
        ]
        totals["scaling_preflight_sha256"] = first_binding[
            "native_scaling_preflight_sha256"
        ]
        totals["pass_rate"] = (
            totals["passed_task_count"] / totals["evaluated_task_count"]
        )
        totals["interaction_success_rate"] = (
            totals["interaction_success_count"] / totals["task_count"]
        )
        summary[system] = totals
    return summary


def _system_paths(
    values: list[str] | None,
    *,
    systems: tuple[str, ...],
    label: str,
    required: bool,
) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values or []:
        system, separator, raw_path = value.partition("=")
        if not separator or system not in systems or not raw_path:
            raise ValueError(f"{label} must be SYSTEM=/path/to/file")
        if system in parsed:
            raise ValueError(f"{label} repeats system: {system}")
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{label} file is missing: {path}")
        parsed[system] = path
    missing = [system for system in systems if required and system not in parsed]
    if missing:
        raise ValueError(f"{label} is required for system(s): " + ", ".join(missing))
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize completely post-hoc-judged native Scaling K=2 runs"
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scaling-preflight",
        action="append",
        dest="scaling_preflights",
        help="SYSTEM=/path/to/validated/native_scaling_preflight.json",
    )
    parser.add_argument(
        "--pool-manifest",
        action="append",
        dest="pool_manifests",
        help="SYSTEM=/path/to/qualified_population_manifest.json",
    )
    args = parser.parse_args(argv)
    scaling_preflights = _system_paths(
        args.scaling_preflights, systems=SYSTEMS, label="--scaling-preflight", required=True
    )
    pool_manifests = _system_paths(
        args.pool_manifests, systems=SYSTEMS, label="--pool-manifest", required=True
    )
    summary = summarize_run(
        output_root=args.output_root,
        run_id=args.run_id,
        scaling_preflights=scaling_preflights,
        pool_manifests=pool_manifests,
    )

    lines = [
        "# Scaling K=2 Results",
        "",
        f"Run ID: `{args.run_id}`",
        "",
        "Scope: validated native K=2 only; denominators use the included run inventory.",
        "",
        "| System | Complete users | Tasks | Evaluated | Pass rate | Interaction success |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        row = summary[system]
        lines.append(
            f"| {system} | {row['completed_users']}/{row['expected_user_count']} | "
            f"{row['task_count']}/{row['expected_task_count']} | "
            f"{row['evaluated_task_count']}/{row['expected_task_count']} | "
            f"{row['pass_rate']:.2%} | {row['interaction_success_rate']:.2%} |"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

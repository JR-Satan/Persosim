from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from integration.freeze import freeze_store, write_population_manifest
from personsim_eval.aggregate_runner import AggregateLifelineRunner
from personsim_eval.models import RoleSettings
from personsim_eval.posthoc import _judging_fingerprint


def write_source_runtime(runtime: Path, *, persona_id: str, run_id: str,
                         verdicts: dict[str, list[bool | None]],
                         successes: dict[str, bool] | None = None) -> None:
    runtime.mkdir(parents=True, exist_ok=True)
    task_ids = list(verdicts)
    count = len(task_ids)
    successes = successes or {task: True for task in task_ids}
    config = {"schema_version": "personsim_run_config_v2", "run_id": run_id,
              "persona_id": persona_id, "setting": "lifelong", "task_ids": task_ids,
              "evaluation_strategy": "single", "models": {"evaluator": "fixture"}}
    summary = {"schema_version": "personsim_lifelong_summary_v1", "run_id": run_id,
               "persona_id": persona_id, "setting": "lifelong", "status": "complete",
               "selected_task_count": count, "interaction_completed_task_count": count,
               "evaluated_task_count": sum(type(v[-1]) is bool for v in verdicts.values()),
               "failed_task_ids": [], "missing_input_task_ids": [], "missing_interaction_task_ids": []}
    judging = _judging_fingerprint(strategy="single", primary=RoleSettings(role="evaluator", model="fixture"),
                                   secondary=None, offline=True)
    judging_hash = AggregateLifelineRunner._json_sha256(judging)
    summary["posthoc_judging"] = judging
    summary["posthoc_judging_sha256"] = judging_hash
    for name, document in {"run_config.json": config, "summary.json": summary,
                           "posthoc_summary.json": summary}.items():
        (runtime / name).write_text(json.dumps(document))
    inventories: dict[str, list[dict[str, Any]]] = {name: [] for name in (
        "task_results.jsonl", "evaluation_results.jsonl", "memory_records.jsonl",
        "interaction_results.jsonl", "evaluation_inputs.jsonl")}
    for index, task in enumerate(task_ids, 1):
        key = {"persona_id": persona_id, "task_id": task}
        base = {"run_id": run_id, "task_key": key, "task_index": index}
        transcript = [{"role": "user", "content": "Synthetic task request"},
                      {"role": "assistant", "content": "Synthetic task answer"}]
        evaluator_input = {"task_id": task, "persona_id": persona_id, "task_index": index,
                           "checks": [], "retrieval_diagnostics": {"memory_checks": {}},
                           "current_transcript": transcript}
        input_hash = AggregateLifelineRunner._json_sha256(evaluator_input)
        success = {"interaction_success": successes[task]}
        inventories["task_results.jsonl"].append({**base, **success, "evaluation": {"pass": verdicts[task][-1]}})
        inventories["interaction_results.jsonl"].append({**base, **success, "schema_version": "personsim_task_run_v1", "transcript": transcript})
        inventories["memory_records.jsonl"].append({"task_key": key, "task_index": index, **success})
        inventories["evaluation_inputs.jsonl"].append({**base, "schema_version": "personsim_frozen_evaluator_input_v1", "evaluator_input": evaluator_input, "evaluator_input_sha256": input_hash})
        for verdict in verdicts[task]:
            inventories["evaluation_results.jsonl"].append({**base, "schema_version": "personsim_async_evaluation_v1", "evaluation": {"pass": verdict}, "evaluator_input_sha256": input_hash, "posthoc_judging": judging, "posthoc_judging_sha256": judging_hash})
    for name, rows in inventories.items():
        (runtime / name).write_text("".join(json.dumps(row) + "\n" for row in rows))


def frozen_source(tmp_path: Path, *, verdicts: dict[str, list[bool | None]]) -> tuple[Path, Path, Path]:
    pool = tmp_path / "pool"
    runs = tmp_path / "runs"
    run = "synthetic_run"
    user = "synthetic_user"
    native = tmp_path / "native"
    native.mkdir()
    (native / "store.bin").write_bytes(b"synthetic native store")
    freeze_store(source_dir=native, frozen_dir=pool / "users" / user,
                 memory_system="fixture", persona_id=user, source_run_id=run,
                 completed_task_count=len(verdicts))
    write_population_manifest(pool_root=pool, memory_system="fixture", source_run_id=run,
                              expected_user_ids=(user,), vendor_version="fixture",
                              adapter_version="fixture", llm_model="fixture", embedding_model="fixture")
    runtime = runs / "users" / user / "runtime" / run
    write_source_runtime(runtime, persona_id=user, run_id=run, verdicts=verdicts)
    return pool / "population_manifest.json", runs, runtime

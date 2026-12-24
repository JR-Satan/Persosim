from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import (  # noqa: E402
    DATA_DIR,
    OUTPUT_ROOT,
    configure_tokenizer_cache,
)

configure_tokenizer_cache()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _task_key(row: dict[str, Any]) -> tuple[str, str]:
    value = row.get("task_key") or {}
    return str(value.get("persona_id")), str(value.get("task_id"))


def _failure_shape(evaluation: dict[str, Any]) -> tuple[tuple[str, bool], ...]:
    return tuple(sorted((str(key), bool(value)) for key, value in (evaluation.get("failures") or {}).items()))


def _check_shape(evaluation: dict[str, Any]) -> tuple[tuple[str, bool], ...]:
    return tuple(sorted((str(key), bool(value)) for key, value in (evaluation.get("check_failures") or {}).items()))


def _authority_writers(data: dict[str, Any]) -> dict[tuple[str, str], set[str]]:
    writers: dict[tuple[str, str], set[str]] = {}
    for lifeline in data.get("lifelines") or []:
        persona_id = str(lifeline.get("persona_id"))
        fact_writers = {
            str(fact.get("fact_id")): str(fact.get("writer_task_id"))
            for fact in ((lifeline.get("state_authority") or {}).get("facts") or [])
            if fact.get("fact_id") and fact.get("writer_task_id")
        }
        for task in lifeline.get("tasks") or []:
            task_id = str((task.get("task_key") or {}).get("task_id"))
            refs = (task.get("memory") or {}).get("memory_references") or []
            writers[(persona_id, task_id)] = {
                fact_writers[str(reference.get("fact_id"))]
                for reference in refs
                if str(reference.get("fact_id")) in fact_writers
            }
    return writers


def _retrieved_task_ids(row: dict[str, Any]) -> set[str]:
    return {
        str((record.get("task_key") or {}).get("task_id"))
        for turn in row.get("retrievals_by_turn") or []
        for record in turn.get("records") or []
        if (record.get("task_key") or {}).get("task_id")
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize canonical lifelong runs and frozen V4-Pro stability rechecks.")
    parser.add_argument("--run-id", action="append", required=True)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--dataset", choices=("20user", "100user"), default="20user")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    data = _read_json(args.data_dir / f"{args.dataset}_eval.json")
    expected_writers = _authority_writers(data)
    initial: dict[tuple[str, str], dict[str, Any]] = {}
    rechecks: dict[tuple[str, str], list[dict[str, Any]]] = {}
    simulator_rechecks: dict[tuple[str, str], list[dict[str, Any]]] = {}
    duplicate_receipts: list[dict[str, Any]] = []

    for run_id in args.run_id:
        run_dir = args.output_root / run_id
        for row in _read_jsonl(run_dir / "canonical_task_results.jsonl"):
            key = _task_key(row)
            if key in initial:
                raise ValueError(f"duplicate canonical task key: {key}")
            initial[key] = row
        for row in _read_jsonl(run_dir / "evaluator_stability_rechecks.jsonl"):
            rechecks.setdefault((str(row.get("persona_id")), str(row.get("task_id"))), []).append(row)
        for row in _read_jsonl(run_dir / "simulator_stability_rechecks.jsonl"):
            simulator_rechecks.setdefault((str(row.get("persona_id")), str(row.get("task_id"))), []).append(row)
        duplicate_receipts.append(_read_json(run_dir / "canonicalization_receipt.json"))

    if not initial:
        raise ValueError("no canonical task results")
    failure_counts: Counter[str] = Counter()
    terminal_counts: Counter[str] = Counter()
    retrieval_task_count = 0
    dependency_tasks = 0
    dependency_writer_retrieved = 0
    flips: list[dict[str, Any]] = []
    evaluator_agreement = 0
    failure_shape_agreement = 0
    check_shape_agreement = 0
    simulator_agreement = 0
    for key, row in sorted(initial.items()):
        evaluation = row.get("evaluation") or {}
        for flag, failed in (evaluation.get("failures") or {}).items():
            if failed:
                failure_counts[str(flag)] += 1
        terminal_counts[str(row.get("terminal_signal"))] += 1
        retrieved = _retrieved_task_ids(row)
        retrieval_task_count += int(bool(retrieved))
        expected = expected_writers.get(key, set())
        if expected:
            dependency_tasks += 1
            dependency_writer_retrieved += int(bool(retrieved.intersection(expected)))
        for repeat in rechecks.get(key, []):
            repeated = repeat.get("evaluation") or {}
            pass_same = evaluation.get("pass") == repeated.get("pass")
            evaluator_agreement += int(pass_same)
            failure_shape_agreement += int(_failure_shape(evaluation) == _failure_shape(repeated))
            check_shape_agreement += int(_check_shape(evaluation) == _check_shape(repeated))
            if not pass_same:
                flips.append(
                    {
                        "persona_id": key[0],
                        "task_id": key[1],
                        "initial_pass": evaluation.get("pass"),
                        "repeat": repeat.get("repeat"),
                        "recheck_pass": repeated.get("pass"),
                    }
                )
        for repeat in simulator_rechecks.get(key, []):
            simulator_agreement += int(row.get("terminal_signal") == repeat.get("terminal_signal"))

    evaluator_recheck_count = sum(len(value) for value in rechecks.values())
    simulator_recheck_count = sum(len(value) for value in simulator_rechecks.values())
    summary = {
        "schema_version": "personsim_v4pro_lifelong_experiment_summary_v1",
        "setting": "lifelong",
        "run_ids": args.run_id,
        "task_count": len(initial),
        "initial": {
            "evaluator_pass_count": sum((row.get("evaluation") or {}).get("pass") is True for row in initial.values()),
            "interaction_success_count": sum(row.get("interaction_success") is True for row in initial.values()),
            "terminal_signal_counts": dict(sorted(terminal_counts.items())),
            "failure_counts": dict(sorted(failure_counts.items())),
        },
        "retrieval": {
            "memory_count_limit": 3,
            "tasks_with_any_retrieval": retrieval_task_count,
            "dependency_tasks": dependency_tasks,
            "dependency_writer_retrieved": dependency_writer_retrieved,
            "dependency_writer_retrieval_rate": dependency_writer_retrieved / dependency_tasks if dependency_tasks else None,
        },
        "evaluator_stability": {
            "recheck_count": evaluator_recheck_count,
            "pass_agreement_rate": evaluator_agreement / evaluator_recheck_count if evaluator_recheck_count else None,
            "failure_vector_agreement_rate": failure_shape_agreement / evaluator_recheck_count if evaluator_recheck_count else None,
            "check_vector_agreement_rate": check_shape_agreement / evaluator_recheck_count if evaluator_recheck_count else None,
            "pass_flips": flips,
        },
        "simulator_stability": {
            "recheck_count": simulator_recheck_count,
            "terminal_signal_agreement_rate": simulator_agreement / simulator_recheck_count if simulator_recheck_count else None,
        },
        "canonicalization": duplicate_receipts,
        "interpretation": {
            "evaluator": "Agreement compares the frozen initial transcript with an independent V4-Pro recheck.",
            "simulator": "Agreement compares the initial terminal decision with a fresh V4-Pro terminal decision on the same frozen transcript.",
            "retrieval": "Writer retrieval is a diagnostic only: correct answers may arise from the current request or another valid memory record.",
        },
    }
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

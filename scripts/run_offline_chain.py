"""Verify the whole core pipeline offline with one command.

    python scripts/run_offline_chain.py                 # one tested model
    python scripts/run_offline_chain.py --all-models    # four-model axis

Stages (each is the same script you run for the formal experiment, with
``--offline``):

1. Lifelong campaign: every 20-user lifeline, 50 tasks each.
2. Population Experience: explicitly filter the frozen Lifelong source bank.
3. Scaling preflight: full-population, all-user K=2.
4. Scaling workspace: frozen, isolated, hash-checked.
5. Scaling campaign: every target re-runs 50 tasks with read-only peers.

It finishes by auditing the peer-retrieval log: every retrieval stage must
select exactly K distinct peer users, never the target.  Nothing contacts a
provider; reported rates come from scripted contract checks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


# Explicit source bootstrap also works with python -I and a non-repo cwd.
_script_dir = str(Path(__file__).resolve().parent)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import DATA_DIR, LLM_CONFIG_DIR, OUTPUT_ROOT  # noqa: E402
from personsim_eval.safe_diagnostics import safe_error_message  # noqa: E402
from personsim_eval.population_experience import (  # noqa: E402
    ELIGIBILITY_FILTER,
    FILTER_CHOICES,
    FILTER_POLICIES,
    UNFILTERED_FILTER,
)
import os
from functools import partial


SCRIPTS = Path(__file__).resolve().parent
PHASE1_MODELS = ("deepseek_v4_flash", "gpt_5_4_mini", "gemini_3_flash", "claude_haiku_4_5")


def _run(name: str, *args: str, environment: dict[str, str] | None = None) -> None:
    command = [sys.executable, "-B", str(SCRIPTS / name), *args]
    print(f"\n$ {' '.join(command[2:])}", flush=True)
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, env=environment)
    if result.returncode != 0:
        diagnostic = safe_error_message(RuntimeError(result.stdout[-4000:] + result.stderr[-4000:]))
        sys.stderr.write(diagnostic + "\n")
        raise SystemExit(f"{name} failed with exit code {result.returncode}")
    print(f"  ok ({time.perf_counter() - started:.1f}s)", flush=True)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_peer_retrievals(
    workspace: Path, *, peer_k: int,
    qualified_source_keys: set[tuple[str, str]] | None = None,
) -> dict:
    stages = leaks = duplicates = wrong_k = current_task_leaks = budget_excesses = unqualified = 0
    for path in sorted(workspace.glob("conditions/*/*/peer_retrievals.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            target = row["task_key"]["persona_id"]
            current_task = str(row["task_key"]["task_id"])
            for turn in row.get("retrievals_by_turn") or []:
                if not turn.get("retrieval_executed"):
                    continue
                stages += 1
                selected = turn.get("selected") or []
                users = [str(item["persona_id"]) for item in selected]
                leaks += target in users
                duplicates += len(users) != len(set(users))
                wrong_k += len(users) != peer_k
                current_task_leaks += sum(str(item.get("task_id")) == current_task for item in selected)
                budget = turn.get("peer_token_budget_per_source_user")
                for item in selected:
                    visible_tokens = item.get("visible_token_count")
                    budget_excesses += not (
                        type(budget) is int and budget > 0 and type(visible_tokens) is int
                        and 0 <= visible_tokens <= budget
                    )
                    if qualified_source_keys is not None:
                        unqualified += (str(item["persona_id"]), str(item.get("task_id"))) not in qualified_source_keys
    return {
        "executed_retrieval_stages": stages,
        "target_user_leaks": leaks,
        "duplicate_peer_users": duplicates,
        "stages_without_k_peers": wrong_k,
        "current_task_leaks": current_task_leaks,
        "peer_budget_excesses": budget_excesses,
        "unqualified_peer_records": unqualified,
        "passed": stages > 0 and not (leaks or duplicates or wrong_k or current_task_leaks or budget_excesses or unqualified),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Bundled or external runtime/evaluator/persona inputs")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT / "offline_chain")
    parser.add_argument("--all-models", action="store_true", help="Run all four model-axis conditions")
    parser.add_argument("--resume", action="store_true", help="Resume an existing output root")
    parser.add_argument("--scaling-model", choices=PHASE1_MODELS, default="deepseek_v4_flash")
    parser.add_argument("--source-filter", choices=FILTER_CHOICES, default="evaluator-pass")
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("concurrency must be positive")
    from personsim_eval import config as api_config
    if not callable(getattr(api_config, "resolve_api_credentials", None)):
        parser.error("the core campaign requires the shared config.resolve_api_credentials helper")
    environment = dict(os.environ)
    environment.update({"PERSOSIM_DATA_DIR": str(args.data_dir.expanduser().resolve()),
                        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                        "PYTHONDONTWRITEBYTECODE": "1"})
    run = partial(_run, environment=environment)

    root = args.output_root.expanduser().resolve()
    if root.exists() and not args.resume:
        raise SystemExit(f"refusing to reuse an existing output root: {root}")
    lifelong = root / "lifelong"
    source = root / "population_experience" / args.scaling_model
    preflight = root / "scaling_preflight" / f"{args.scaling_model}_k2.json"
    workspace = root / "scaling" / f"{args.scaling_model}_k2"

    models = PHASE1_MODELS if args.all_models else (args.scaling_model,)
    model_args = [item for slug in models for item in ("--model", slug)]
    run(
        "run_lifelong_phase1_campaign.py", "--offline", "--run-only",
        "--phase-root", str(lifelong), *model_args,
    )
    for slug in models:
        run(
            "run_posthoc.py",
            "--root", str(lifelong / "models" / slug),
            "--api-config", str(LLM_CONFIG_DIR / "api.local.md"),
            "--concurrency", str(args.concurrency),
            "--max-rounds", "1",
            "--offline",
        )
    for slug in models:
        run(
            "build_model_artifacts.py",
            "--model-dir", str(lifelong / "models" / slug),
        )
    run(
        "filter_scaling_source.py",
        "--source-model-dir", str(lifelong / "models" / args.scaling_model),
        "--output-root", str(source),
        "--filter", args.source_filter,
    )
    if not preflight.is_file():
        run(
            "prepare_population_k2_scaling.py", "--offline", "--model-dir", str(source),
            "--source-protocol", str(lifelong / "formal_protocol.json"),
            "--output", str(preflight),
        )
    if not (workspace / "workspace_manifest.json").is_file():
        run("initialize_scaling_k_workspace.py", "--preflight", str(preflight), "--experiment-root", str(workspace))
    run(
        "run_scaling_k_campaign.py", "--offline", "--run-only", "--experiment-root", str(workspace),
        "--concurrency", str(args.concurrency), "--retry-cooldown", "0",
    )
    run(
        "run_posthoc.py",
        "--root", str(workspace / "conditions"),
        "--api-config", str(LLM_CONFIG_DIR / "api.local.md"),
        "--concurrency", str(args.concurrency),
        "--max-rounds", "1",
        "--offline",
    )
    # Finalize Scaling aggregates after post-hoc fills task_results.
    run(
        "run_scaling_k_campaign.py", "--offline", "--experiment-root", str(workspace),
        "--concurrency", str(args.concurrency), "--retry-cooldown", "0",
    )

    lifelong_rows = {}
    for slug in models:
        summary = _read_json(lifelong / "models" / slug / "model_summary.json")
        lifelong_rows[slug] = {
            "tasks": summary["task_count"],
            "evaluated": summary["evaluated_task_count"],
            "evaluator_pass_rate": summary["evaluator_pass_rate"],
        }
    bank = _read_json(source / "memory_bank.json")
    scaling = _read_json(workspace / "aggregate" / "scaling_results_overview.json")
    condition = scaling["conditions"][0]
    records = bank["records"]
    expected_filter = FILTER_POLICIES[args.source_filter]
    if expected_filter == ELIGIBILITY_FILTER:
        qualification_passed = (
            bank["record_count"] == len(records)
            and bank["peer_memory_eligibility_filter"] == expected_filter
            and bool(records)
            and all(row.get("evaluator_pass") is True and row.get("interaction_success") is True for row in records)
        )
        qualified_source_keys = {(str(row["persona_id"]), str(row["task_id"])) for row in records}
    else:
        qualification_passed = (
            expected_filter == UNFILTERED_FILTER
            and bank["peer_memory_eligibility_filter"] == expected_filter
            and bank["source_task_count"] == bank["record_count"] == len(records) == 1000
        )
        # Every frozen record is eligible under the explicit unfiltered policy.
        qualified_source_keys = None
    report = {
        "offline": True,
        "note": "scripted responses; rates verify plumbing, not model quality",
        "lifelong": lifelong_rows,
        "population_experience": {
            "source_tasks": bank["source_task_count"],
            "source_record_count": bank["record_count"],
            "evaluator_pass_records": sum(row.get("evaluator_pass") is True for row in records),
            "filter": bank["peer_memory_eligibility_filter"],
            "qualification_passed": qualification_passed,
        },
        "scaling": {
            "condition": condition["condition_id"],
            "peer_k": condition["peer_k"],
            "tasks": condition["task_count"],
            "evaluated": condition["evaluated_task_count"],
            "workspace_status": _read_json(workspace / "workspace_manifest.json")["status"],
        },
        "peer_retrieval_audit": audit_peer_retrievals(
            workspace, peer_k=int(condition["peer_k"]), qualified_source_keys=qualified_source_keys,
        ),
        "output_root": str(root),
    }
    report["pipeline_complete"] = (
        all(row["tasks"] == row["evaluated"] == 1000 for row in lifelong_rows.values())
        and bank["source_task_count"] == 1000 and qualification_passed
        and report["scaling"]["tasks"] == report["scaling"]["evaluated"] == 1000
        and report["scaling"]["workspace_status"] == "complete"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["pipeline_complete"] and report["peer_retrieval_audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

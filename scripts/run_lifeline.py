from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import (  # noqa: E402
    DATA_DIR,
    LLM_CONFIG_DIR,
    OUTPUT_ROOT,
    configure_tokenizer_cache,
)

configure_tokenizer_cache()

from personsim_eval.aggregate_runner import (  # noqa: E402
    AggregateLifelineRunner,
    AggregateRunConfig,
    CANARY_TASK_IDS,
)
from personsim_eval.config import load_role_settings  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the current PersonSim aggregate lifeline protocol."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--dataset", choices=("20user", "100user"), default="20user")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--persona-id", default="cap_002")
    task_scope = parser.add_mutually_exclusive_group()
    task_scope.add_argument(
        "--task-id",
        action="append",
        dest="task_ids",
        help="Repeat to override the dependency-closed 10-task canary.",
    )
    task_scope.add_argument(
        "--all-tasks",
        action="store_true",
        help="Run the persona's complete ordered 50-task lifeline.",
    )
    parser.add_argument(
        "--memory-count-limit",
        type=int,
        default=2,
        choices=(2,),
        help="Fixed protocol: recent memory plus one distinct older RAG memory.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Required for provider-backed interaction.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--evaluation-workers",
        type=int,
        default=2,
        help="Run Judge calls asynchronously after each interaction is frozen.",
    )
    parser.add_argument("--recent-token-budget", type=int, default=None,
                        help="Opt in to independent recent budget; older retains 2048 tokens.")
    parser.add_argument("--user-simulator-model")
    parser.add_argument("--tested-agent-model")
    parser.add_argument("--evaluator-model")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.live:
        raise SystemExit("run_lifeline requires --live; use preflight_aggregate_runner for offline validation")
    config = AggregateRunConfig(
        data_dir=args.data_dir,
        output_root=args.output_root,
        run_id=args.run_id,
        persona_id=args.persona_id,
        task_ids=(
            tuple(f"task_{index:03d}" for index in range(1, 51))
            if args.all_tasks
            else tuple(args.task_ids or CANARY_TASK_IDS)
        ),
        dataset=args.dataset,
        memory_count_limit=args.memory_count_limit,
        live=True,
        resume=args.resume,
        evaluation_workers=args.evaluation_workers,
        recent_token_budget=args.recent_token_budget,
    )
    model_args = {
        "user_simulator": args.user_simulator_model,
        "tested_agent": args.tested_agent_model,
        "evaluator": args.evaluator_model,
    }
    overrides = {
        role: {"model": model}
        for role, model in model_args.items()
        if model
    }
    role_settings = load_role_settings(LLM_CONFIG_DIR, overrides)
    summary = AggregateLifelineRunner(config, role_settings=role_settings).run()
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

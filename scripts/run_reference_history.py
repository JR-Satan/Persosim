"""Generate a reference prefix once, or continue a target from its sealed history."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

from personsim_eval.aggregate_runner import AggregateRunConfig
from personsim_eval.config import load_embedding_settings, load_role_settings
from personsim_eval.paths import DATA_DIR, LLM_CONFIG_DIR, OUTPUT_ROOT, configure_tokenizer_cache
from personsim_eval.reference_history import (
    PREFIX_TASK_IDS, TARGET_TASK_IDS, ReferenceHistoryRunner, ReferencePrefixRunner, history_protocol,
    load_reference, prepare_history, seal_reference,
)
from personsim_eval.safe_diagnostics import safe_error_message


@contextmanager
def exclusive_run(runner):
    """Refuse concurrent writers for the same reference or target user."""
    runner.config.output_root.mkdir(parents=True, exist_ok=True)
    path = runner.config.output_root / (runner.config.run_id + ".history.lock")
    with path.open("x", encoding="utf-8") as stream:
        stream.write("reference-history writer\n")
    try:
        yield
    finally:
        path.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    for phase in ("prefix", "continue"):
        sub = subparsers.add_parser(phase)
        sub.add_argument("--data-dir", type=Path, default=DATA_DIR)
        sub.add_argument("--dataset", choices=("20user", "100user"), default="20user")
        sub.add_argument("--output-root", type=Path, default=OUTPUT_ROOT / "reference-history")
        sub.add_argument("--run-id", required=True)
        sub.add_argument("--persona-id", required=True)
        sub.add_argument("--reference-id", required=True)
        sub.add_argument("--api-config", type=Path)
        sub.add_argument("--user-simulator-model", default="dashscope.deepseek-v4.1-flash-1017")
        sub.add_argument("--evaluator-model", default="dashscope.deepseek-v4.1-flash-1017")
        sub.add_argument("--evaluator-secondary-model", default="dashscope.kimi-k3.1-pro")
        sub.add_argument("--task-end", type=int, default=25 if phase == "prefix" else 50,
                         help="Bound the ordered task horizon; resume may extend it within this phase.")
        sub.add_argument("--resume", action="store_true")
        mode = sub.add_mutually_exclusive_group()
        mode.add_argument("--live", action="store_true", help="Run provider calls; otherwise read-only preflight.")
        mode.add_argument("--preflight-only", action="store_true", help="Validate without calls or writes (the default).")
        if phase == "prefix":
            sub.add_argument("--reference-model", required=True)
        else:
            sub.add_argument("--reference-dir", type=Path, required=True,
                             help="Existing complete directory containing reference_seal.json.")
            sub.add_argument("--tested-agent-model", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    low, high = (1, 25) if args.phase == "prefix" else (26, 50)
    if not low <= args.task_end <= high:
        raise SystemExit(f"--task-end must be between {low} and {high}")
    configure_tokenizer_cache()
    tested_model = args.reference_model if args.phase == "prefix" else args.tested_agent_model
    roles = load_role_settings(LLM_CONFIG_DIR, {
        "tested_agent": {"model": tested_model, "max_output_tokens": 8192},
        "user_simulator": {"model": args.user_simulator_model, "max_output_tokens": 2048},
        "evaluator": {"model": args.evaluator_model, "max_output_tokens": 32768,
                      "response_format_json": True},
    }, config_path=args.api_config)
    secondary = load_role_settings(LLM_CONFIG_DIR, {
        "evaluator": {"model": args.evaluator_secondary_model, "max_output_tokens": 32768,
                      "response_format_json": True},
    }, config_path=args.api_config)["evaluator"]
    embedding = load_embedding_settings(LLM_CONFIG_DIR, config_path=args.api_config)
    tasks = PREFIX_TASK_IDS[:args.task_end] if args.phase == "prefix" else TARGET_TASK_IDS[:args.task_end - 25]
    config = AggregateRunConfig(
        data_dir=args.data_dir, dataset=args.dataset, output_root=args.output_root,
        run_id=args.run_id, persona_id=args.persona_id, task_ids=tasks,
        # Preflight checks the planned live identity without executing run().
        live=True, resume=args.resume, evaluation_workers=1,
        evaluation_strategy="2plus1", evaluator_secondary_model=args.evaluator_secondary_model,
        defer_evaluation=True, recent_token_budget=2048,
    )
    kwargs = {"role_settings": roles, "embedding_settings": embedding,
              "secondary_evaluator_settings": secondary}
    try:
        if args.phase == "prefix":
            runner = ReferencePrefixRunner(config, reference_id=args.reference_id, **kwargs)
            protocol = history_protocol(runner, phase="prefix", reference_id=args.reference_id)
        else:
            runner = ReferenceHistoryRunner(config, reference_dir=args.reference_dir,
                                            reference_id=args.reference_id, **kwargs)
            protocol = history_protocol(runner, phase="continue", reference_id=args.reference_id,
                                        reference=runner.reference, reference_dir=args.reference_dir)
        report = runner.preflight()
        prepare_history(runner, protocol, write=False)
        if not args.live:
            print(json.dumps({"status": "preflight_complete", "model_call_count": 0,
                              "report": report, "provenance": protocol}, indent=2, sort_keys=True))
            return 0
        with exclusive_run(runner):
            # A completed sealed reference can be reused without rerunning it.
            if args.phase == "prefix" and (runner.output_dir / "reference_seal.json").exists():
                load_reference(runner.output_dir, data_dir=args.data_dir, dataset=args.dataset,
                               persona_id=args.persona_id, reference_id=args.reference_id)
                summary = {"status": "reference_complete", "reference_task_count": 25, "model_call_count": 0}
            else:
                prepare_history(runner, protocol, write=True)
                summary = runner.run()
                if args.phase == "prefix" and args.task_end == 25 and summary.get("status") == "run_complete":
                    seal_reference(runner.output_dir, reference_id=args.reference_id)
                    summary["reference_sealed"] = True
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if summary.get("status") in {"run_complete", "reference_complete"} else 1
    except Exception as error:
        print(json.dumps({"status": "error", "message": safe_error_message(error)}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

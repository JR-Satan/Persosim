from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401  (adds memory_agent/ and src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401
from personsim_eval import paths as repo_paths  # noqa: E402
MEMORY_AGENT_ROOT = repo_paths.MEMORY_AGENT_ROOT

from integration.api_routing import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_SECONDARY_EVALUATOR_MODEL,
    DEFAULT_USER_SIMULATOR_MODEL,
    load_api_routing,
)
from integration.runtime_factory import build_condition_resources, build_task_metadata


# The handoff bundle keeps its local (gitignored) API config with the
# PersonSim role/embedding configs, not directly under ``project/``.
DEFAULT_API_CONFIG = repo_paths.API_CONFIG_PATH


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one PersonSim user under one native memory condition"
    )
    parser.add_argument(
        "--system",
        choices=("mem0", "a_mem", "structmem", "lightmem"),
        required=True,
    )
    parser.add_argument("--setting", choices=("lifelong", "scaling"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--persona-id", required=True)
    parser.add_argument("--task-limit", type=int, default=50)
    parser.add_argument("--pool-manifest", type=Path)
    parser.add_argument("--scaling-preflight", type=Path)
    parser.add_argument("--peer-k", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-incomplete-pool", action="store_true")
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--api-config", type=Path, default=DEFAULT_API_CONFIG)
    parser.add_argument("--relay-slot", type=int, default=1)
    parser.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL)
    parser.add_argument("--user-simulator-model", default=DEFAULT_USER_SIMULATOR_MODEL)
    parser.add_argument("--evaluator-model", default=DEFAULT_EVALUATOR_MODEL)
    parser.add_argument(
        "--secondary-evaluator-model", default=DEFAULT_SECONDARY_EVALUATOR_MODEL
    )
    parser.add_argument(
        "--evaluation-strategy", choices=("single", "2plus1"), default="2plus1"
    )
    parser.add_argument("--defer-evaluation", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.setting == "scaling" and args.peer_k == 2 and args.scaling_preflight is None:
        raise ValueError("native Scaling K=2 requires --scaling-preflight")
    if args.scaling_preflight is not None and (
        args.setting != "scaling" or args.peer_k != 2
    ):
        raise ValueError("--scaling-preflight requires --setting scaling --peer-k 2")
    if args.api_key_env:
        api_key = os.getenv(args.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"missing API key environment variable: {args.api_key_env}")
        role_settings = None
        embedding_settings = None
        memory_base_url = None
    else:
        routing = load_api_routing(
            args.api_config,
            relay_slot=args.relay_slot,
            agent_model=args.agent_model,
            user_simulator_model=args.user_simulator_model,
            evaluator_model=args.evaluator_model,
        )
        api_key = routing.memory_api_key
        role_settings = routing.role_settings
        embedding_settings = routing.embedding_settings
        memory_base_url = routing.memory_base_url
    metadata = build_task_metadata(args.data_dir, args.persona_id)
    ordered_task_ids = tuple(
        task_id
        for task_id, _ in sorted(
            metadata.items(),
            key=lambda row: int(row[1]["task_index"]),
        )
    )
    if args.task_limit < 1 or args.task_limit > len(ordered_task_ids):
        raise ValueError("task-limit is outside the persona task inventory")
    user_root = (
        args.output_root.resolve()
        / args.system
        / args.setting
        / args.run_id
        / "users"
        / args.persona_id
    )
    resources = build_condition_resources(
        memory_system=args.system,
        setting=args.setting,
        data_dir=args.data_dir,
        runtime_output_root=user_root / "runtime",
        native_store_dir=user_root / "native_store",
        audit_dir=user_root / "audit",
        run_id=args.run_id,
        persona_id=args.persona_id,
        task_ids=ordered_task_ids[: args.task_limit],
        api_key=api_key,
        pool_manifest_path=args.pool_manifest,
        scaling_preflight_path=args.scaling_preflight,
        peer_k=args.peer_k,
        require_complete_pool=not args.allow_incomplete_pool,
        live=True,
        resume=args.resume,
        role_settings=role_settings,
        embedding_settings=embedding_settings,
        memory_base_url=memory_base_url,
        evaluation_strategy=args.evaluation_strategy,
        secondary_evaluator_model=args.secondary_evaluator_model,
        defer_evaluation=args.defer_evaluation,
    )
    summary = resources.run()
    print(
        json.dumps(
            {
                "status": summary.get("status"),
                "memory_system": args.system,
                "setting": args.setting,
                "run_id": args.run_id,
                "persona_id": args.persona_id,
                "task_count": args.task_limit,
                "relay_slot": args.relay_slot,
                "user_root": str(user_root),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return (
        0
        if summary.get("status") in {"complete", "run_complete"}
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())

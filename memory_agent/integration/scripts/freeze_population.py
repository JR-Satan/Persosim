from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401  (adds memory_agent/ and src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401
from personsim_eval import paths as repo_paths  # noqa: E402
MEMORY_AGENT_ROOT = repo_paths.MEMORY_AGENT_ROOT

from integration.freeze import freeze_store, write_population_manifest
from integration.registry import ADAPTER_VERSION, SYSTEM_RELEASES


def _jsonl_count(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"completed-task ledger is missing: {path}")
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def freeze_population(
    *,
    memory_system: str,
    source_users_root: Path,
    pool_root: Path,
    source_run_id: str,
    persona_ids: tuple[str, ...],
    required_task_count: int = 50,
) -> dict:
    for persona_id in persona_ids:
        user_root = source_users_root.resolve() / persona_id
        count = _jsonl_count(user_root / "audit" / "task_ledger.jsonl")
        if count != required_task_count:
            raise ValueError(
                f"{persona_id}: expected {required_task_count} completed tasks, found {count}"
            )
        freeze_store(
            source_dir=user_root / "native_store",
            frozen_dir=pool_root.resolve() / "users" / persona_id,
            memory_system=memory_system,
            persona_id=persona_id,
            source_run_id=source_run_id,
            completed_task_count=count,
        )
    return write_population_manifest(
        pool_root=pool_root,
        memory_system=memory_system,
        source_run_id=source_run_id,
        expected_user_ids=persona_ids,
        adapter_version=ADAPTER_VERSION,
        **SYSTEM_RELEASES[memory_system],
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze one memory system's Lifelong native stores without re-ingestion"
    )
    parser.add_argument(
        "--system",
        choices=("mem0", "a_mem", "structmem", "lightmem"),
        required=True,
    )
    parser.add_argument("--source-users-root", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--source-run-id", required=True)
    parser.add_argument("--persona-id", action="append", dest="persona_ids")
    parser.add_argument("--required-task-count", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    persona_ids = tuple(args.persona_ids or sorted(
        path.name
        for path in args.source_users_root.resolve().iterdir()
        if path.is_dir()
    ))
    if not persona_ids:
        raise ValueError("source-users-root contains no persona directories")
    manifest = freeze_population(
        memory_system=args.system,
        source_users_root=args.source_users_root,
        pool_root=args.pool_root,
        source_run_id=args.source_run_id,
        persona_ids=persona_ids,
        required_task_count=args.required_task_count,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "memory_system": manifest["memory_system"],
                "source_run_id": manifest["source_run_id"],
                "user_count": manifest["user_count"],
                "pool_root": str(args.pool_root.resolve()),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

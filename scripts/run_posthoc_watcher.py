from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

from personsim_eval.paths import API_CONFIG_PATH, configure_tokenizer_cache  # noqa: E402
from personsim_eval.posthoc import evaluate_root  # noqa: E402
from personsim_eval.safe_diagnostics import (  # noqa: E402
    safe_diagnostics, safe_error_details, safe_error_message,
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run post-hoc repeatedly over available frozen inputs while run is active"
    )
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--api-config", type=Path, default=API_CONFIG_PATH)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--persona-workers", type=int, default=1)
    parser.add_argument("--max-rounds", type=int, default=1)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--parent-pid", type=int, default=0)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--scaling-preflight", type=Path)
    parser.add_argument("--pool-manifest", type=Path)
    args = parser.parse_args(argv)
    if args.poll_seconds < 1:
        raise ValueError("poll-seconds must be positive")
    try:
        configure_tokenizer_cache()
        roots = [path.resolve() for path in args.root]
    except Exception as error:
        print(json.dumps({
            "status": "error",
            "evaluator_calls": 0,
            "error": safe_error_message(error),
            "diagnostics": safe_diagnostics(safe_error_details(error).get("diagnostics")),
        }), flush=True)
        return 1
    root_complete: dict[Path, bool] = {}
    while True:
        if args.parent_pid and not _alive(args.parent_pid):
            break
        for root in roots:
            try:
                results = evaluate_root(
                    root=root,
                    api_config=args.api_config,
                    concurrency=args.concurrency,
                    max_rounds=args.max_rounds,
                    persona_workers=args.persona_workers,
                    offline=args.offline,
                    scaling_preflight_path=args.scaling_preflight,
                    pool_manifest_path=args.pool_manifest,
                )
                root_complete[root] = bool(results) and all(
                    row.get("status") == "complete" for row in results
                )
                print(
                    json.dumps(
                        {
                            "root": str(root),
                            "status": "complete" if root_complete[root] else "posthoc_incomplete",
                            "personas": sum(
                                bool(row.get("persona_id") or row.get("persona_dir")) for row in results
                            ),
                            "complete": sum(row.get("status") == "complete" for row in results),
                            "evaluator_calls": sum(int(row.get("evaluator_calls") or 0) for row in results),
                            "errors": [
                                {
                                    "error": row.get("error"),
                                    "reason": row.get("reason"),
                                    "diagnostics": safe_diagnostics(row.get("diagnostics")),
                                }
                                for row in results if row.get("status") == "error"
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            except Exception as error:
                root_complete[root] = False
                # A transient provider failure or a partially written input
                # must not kill the watcher; the next poll retries it.
                print(
                    json.dumps(
                        {
                            "root": str(root),
                            "status": "error",
                            "evaluator_calls": 0,
                            "error": safe_error_message(error),
                            "diagnostics": safe_diagnostics(safe_error_details(error).get("diagnostics")),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        time.sleep(args.poll_seconds)
    return 0 if root_complete and all(root_complete.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
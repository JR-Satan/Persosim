from __future__ import annotations

import argparse
import json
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Post-hoc judge over frozen evaluation inputs")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--api-config", type=Path, default=API_CONFIG_PATH)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--persona-workers", type=int, default=1)
    parser.add_argument("--scaling-preflight", type=Path)
    parser.add_argument("--pool-manifest", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        configure_tokenizer_cache()
        results = evaluate_root(
            root=args.root,
            api_config=args.api_config,
            concurrency=args.concurrency,
            force=args.force,
            max_rounds=args.max_rounds,
            offline=args.offline,
            persona_workers=args.persona_workers,
            scaling_preflight_path=args.scaling_preflight,
            pool_manifest_path=args.pool_manifest,
        )
    except Exception as error:
        results = [{
            "status": "error",
            "evaluator_calls": 0,
            "error": safe_error_message(error),
            "diagnostics": safe_diagnostics(safe_error_details(error).get("diagnostics")),
        }]
    payload = {"root": str(args.root.resolve()), "personas": results}
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text)
    return 0 if results and all(row.get("status") == "complete" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
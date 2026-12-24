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

from integration.qualification import build_qualified_population_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build immutable evaluator-pass-only eligibility for one frozen native peer pool"
    )
    parser.add_argument("--frozen-population-manifest", type=Path, required=True)
    parser.add_argument("--lifelong-run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = build_qualified_population_manifest(
        frozen_population_manifest_path=args.frozen_population_manifest,
        lifelong_run_root=args.lifelong_run_root,
        output_path=args.output,
    )
    print(json.dumps({
        "status": "qualified_pool_ready",
        "memory_system": manifest["memory_system"],
        "eligible_task_count": manifest["eligible_task_count"],
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

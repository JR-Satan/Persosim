from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import configure_tokenizer_cache  # noqa: E402

configure_tokenizer_cache()

from personsim_eval.scaling_workspace import initialize_scaling_workspace  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create an isolated, not-started Scaling K=2 workspace"
    )
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = initialize_scaling_workspace(
        preflight_path=args.preflight,
        experiment_root=args.experiment_root,
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "experiment_root": str(args.experiment_root.resolve()),
                "model_calls_made": manifest["model_calls_made"],
                "planned_user_lifeline_runs": manifest["planned_user_lifeline_runs"],
                "planned_task_runs": manifest["planned_task_runs"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

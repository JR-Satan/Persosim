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
    OUTPUT_ROOT,
    configure_tokenizer_cache,
)

configure_tokenizer_cache()

from personsim_eval.scaling_workspace import initialize_scaling_workspace  # noqa: E402


DEFAULT_PREFLIGHT = (
    OUTPUT_ROOT
    / "scaling-preflight"
    / "deepseek_v4_flash_5family_k_two_stage_guarded_preflight.json"
)
DEFAULT_EXPERIMENT_ROOT = (
    OUTPUT_ROOT
    / "scaling_k_two_stage_guarded_deepseek_v4_flash_20260721"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create an isolated, not-started DeepSeek Scaling K workspace"
    )
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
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

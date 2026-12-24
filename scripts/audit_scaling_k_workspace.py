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

from personsim_eval.scaling_workspace import audit_scaling_workspace  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit an unstarted Scaling K=2 workspace"
    )
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args(argv)
    report = audit_scaling_workspace(experiment_root=args.experiment_root)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "ready_for_user_review" else 1


if __name__ == "__main__":
    raise SystemExit(main())

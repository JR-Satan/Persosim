from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import DATA_DIR, configure_tokenizer_cache  # noqa: E402

configure_tokenizer_cache()

from personsim_eval.aggregate_runtime import (  # noqa: E402
    DATASET_SIZES,
    DEFAULT_DATASET,
    AggregateRuntimeValidationError,
    load_aggregate_runtime,
    validation_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a PersoSim aggregate runtime/Eval pair without model calls."
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_SIZES),
        default=DEFAULT_DATASET,
        help="Which released lifeline/eval pair to validate.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing the released lifeline, eval, and persona files.",
    )
    parser.add_argument(
        "--expected-users",
        type=int,
        default=None,
        help="Defaults to the dataset size (20 or 100).",
    )
    parser.add_argument("--expected-tasks-per-user", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bundle = load_aggregate_runtime(
            args.data_dir,
            dataset=args.dataset,
            expected_users=args.expected_users,
            expected_tasks_per_user=args.expected_tasks_per_user,
        )
    except AggregateRuntimeValidationError as error:
        report = {"status": "invalid", "issues": list(error.issues)}
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 1
    except (OSError, json.JSONDecodeError) as error:
        report = {
            "status": "invalid",
            "issues": [f"{type(error).__name__}: {error}"],
        }
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 1
    print(json.dumps(validation_summary(bundle), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

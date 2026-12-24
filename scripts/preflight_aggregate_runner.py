from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


# Explicit source bootstrap also works with python -I and a non-repo cwd.
_script_dir = str(Path(__file__).resolve().parent)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import DATA_DIR, OUTPUT_ROOT, configure_tokenizer_cache  # noqa: E402
from personsim_eval.offline import (  # noqa: E402
    OfflineEmbeddingClient, offline_embedding_settings, offline_role_settings,
)

configure_tokenizer_cache()

from personsim_eval.aggregate_runner import (  # noqa: E402
    AggregateLifelineRunner,
    AggregateRunConfig,
)


class OfflineNoModelClient:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, *_args: Any, **_kwargs: Any) -> Any:
        self.calls += 1
        raise RuntimeError("aggregate preflight is offline and cannot call a model")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the current aggregate runtime and selected canary tasks."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--dataset", choices=("20user", "100user"), default="20user")
    parser.add_argument("--persona-id", default="cap_002")
    parser.add_argument(
        "--all-tasks",
        action="store_true",
        help="Check the complete 50-task lifeline instead of the 10-task canary.",
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--run-id", default="aggregate-preflight")
    parser.add_argument("--report", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = OfflineNoModelClient()
    runner = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=args.data_dir,
            output_root=args.output_root,
            run_id=args.run_id,
            persona_id=args.persona_id,
            dataset=args.dataset,
            **(
                {"task_ids": tuple(f"task_{index:03d}" for index in range(1, 51))}
                if args.all_tasks
                else {}
            ),
        ),
        client=client,
        role_settings=offline_role_settings(),
        embedding_client=OfflineEmbeddingClient(),
        embedding_settings=offline_embedding_settings(),
    )
    report = runner.preflight()
    summary = dict(report)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        summary["report_path"] = str(args.report.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

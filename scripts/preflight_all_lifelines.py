"""Zero-call preflight for every lifeline in a released dataset.

For each persona this checks, without any model call, that the complete
ordered 50-task lifeline loads, that the persona profile exists, and that
every memory-dependent task's evidence writer precedes it in the lifeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import DATA_DIR, configure_tokenizer_cache  # noqa: E402

configure_tokenizer_cache()

from personsim_eval.aggregate_runner import (  # noqa: E402
    AggregateLifelineRunner,
    AggregateRunConfig,
)
from personsim_eval.aggregate_runtime import (  # noqa: E402
    DATASET_SIZES,
    DEFAULT_DATASET,
    load_aggregate_runtime,
)


ALL_TASK_IDS = tuple(f"task_{index:03d}" for index in range(1, 51))


class _NoModelClient:
    calls = 0

    def complete(self, *_args, **_kwargs):  # pragma: no cover - must never run
        raise RuntimeError("lifeline preflight is offline and cannot call a model")


def preflight_all(*, data_dir: Path, dataset: str) -> dict:
    bundle = load_aggregate_runtime(data_dir, dataset=dataset)
    operations: dict[str, int] = {}
    for task in bundle._eval_tasks.values():
        operation = str(task["memory"]["operation"])
        operations[operation] = operations.get(operation, 0) + 1
    rows = []
    for persona_id in bundle.persona_ids:
        report = AggregateLifelineRunner(
            AggregateRunConfig(
                data_dir=data_dir,
                dataset=dataset,
                output_root=Path("outputs") / "preflight",
                run_id=f"preflight-{persona_id}",
                persona_id=persona_id,
                task_ids=ALL_TASK_IDS,
            ),
            client=_NoModelClient(),
        ).preflight()
        rows.append(
            {
                "persona_id": persona_id,
                "selected_task_count": report["selected_task_count"],
                "dependency_closed": report["dependency_closed"],
                "model_call_count": report["model_call_count"],
            }
        )
    return {
        "status": "valid",
        "dataset": dataset,
        "campaign_revision": bundle.campaign_revision,
        "persona_count": len(rows),
        "task_count": sum(row["selected_task_count"] for row in rows),
        "all_dependency_closed": all(row["dependency_closed"] for row in rows),
        "model_call_count": sum(row["model_call_count"] for row in rows),
        "task_operations": dict(sorted(operations.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--dataset", choices=sorted(DATASET_SIZES), default=DEFAULT_DATASET)
    args = parser.parse_args(argv)
    print(json.dumps(preflight_all(data_dir=args.data_dir, dataset=args.dataset), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
from pathlib import Path


try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import configure_tokenizer_cache  # noqa: E402

configure_tokenizer_cache()

from personsim_eval.population_experience import (  # noqa: E402
    FILTER_CHOICES,
    build_scaling_source,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze a Lifelong source bank for Scaling with an explicit filter. "
            "Run after Lifelong and before Scaling preflight."
        )
    )
    parser.add_argument("--source-model-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--filter",
        dest="filter_choice",
        choices=FILTER_CHOICES,
        default="evaluator-pass",
        help=(
            "evaluator-pass keeps successful interactions with passing current "
            "judgments; none/unfiltered keeps all complete frozen records"
        ),
    )
    parser.add_argument("--include-persona", action="append", default=[])
    args = parser.parse_args(argv)
    result = build_scaling_source(
        source_model_dir=args.source_model_dir,
        output_root=args.output_root,
        filter_choice=args.filter_choice,
        include_personas=args.include_persona,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

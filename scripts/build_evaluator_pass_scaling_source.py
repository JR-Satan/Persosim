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

from personsim_eval.population_experience import build_evaluator_pass_source  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a read-only Scaling peer bank containing only Evaluator-pass Lifelong memories"
    )
    parser.add_argument("--source-model-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--include-persona", action="append", default=[])
    args = parser.parse_args(argv)
    result = build_evaluator_pass_source(
        source_model_dir=args.source_model_dir,
        output_root=args.output_root,
        include_personas=args.include_persona,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

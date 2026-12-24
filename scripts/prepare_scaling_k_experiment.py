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

from personsim_eval.scaling_preflight import build_scaling_preflight  # noqa: E402


DEFAULT_MODEL_DIR = (
    OUTPUT_ROOT
    / "lifelong_phase1_20260721"
    / "models"
    / "deepseek_v4_flash"
)
DEFAULT_OUTPUT = (
    OUTPUT_ROOT
    / "scaling-preflight"
    / "deepseek_v4_flash_5family_k_two_stage_guarded_preflight.json"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze the DeepSeek five-family Scaling K preflight"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    preflight = build_scaling_preflight(model_dir=args.model_dir)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(output.name + ".tmp")
    stage.write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stage.replace(output)
    print(json.dumps({"status": "ready", "preflight_path": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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

from personsim_eval.phase1_campaign import build_model_artifacts  # noqa: E402


def _discover_personas(model_dir: Path) -> list[str]:
    discovered = {
        path.name
        for path in model_dir.iterdir()
        if path.is_dir()
        and (path / "memory_records.jsonl").is_file()
        and (path / "memory_embeddings.jsonl").is_file()
        and (path / "task_results.jsonl").is_file()
    }
    protocol_path = model_dir.parents[1] / "formal_protocol.json"
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        ordered = [
            str(persona_id)
            for persona_id in protocol.get("persona_order") or []
            if str(persona_id) in discovered
        ]
        if len(ordered) == len(discovered):
            return ordered
    return sorted(discovered)


def _tested_model(model_dir: Path, personas: list[str]) -> str:
    config = json.loads(
        (model_dir / personas[0] / "run_config.json").read_text(encoding="utf-8")
    )
    model = str((config.get("models") or {}).get("tested_agent") or "")
    if not model:
        raise ValueError("tested agent model is missing from the first run config")
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a model-level Scaling memory bank and readable results"
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--persona", action="append", dest="personas")
    parser.add_argument("--tested-model")
    args = parser.parse_args(argv)

    model_dir = args.model_dir.resolve()
    personas = args.personas or _discover_personas(model_dir)
    if not personas:
        raise ValueError("no complete per-persona memory and embedding artifacts found")
    tested_model = args.tested_model or _tested_model(model_dir, personas)
    result = build_model_artifacts(
        model_dir=model_dir,
        personas=personas,
        tested_model=tested_model,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

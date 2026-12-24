from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import configure_tokenizer_cache  # noqa: E402

configure_tokenizer_cache()

from personsim_eval.phase1_campaign import FAILURE_FLAGS, PHASE1_MODELS  # noqa: E402


REQUIRED_PERSONA_FILES = (
    "run_config.json",
    "summary.json",
    "interaction_results.jsonl",
    "evaluation_results.jsonl",
    "task_results.jsonl",
    "memory_records.jsonl",
    "memory_embeddings.jsonl",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _format_rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _parse_include(values: list[str]) -> dict[str, list[str]]:
    included = {slug: [] for slug in PHASE1_MODELS}
    for value in values:
        slug, separator, persona_id = value.partition(":")
        if not separator or slug not in PHASE1_MODELS or not persona_id:
            raise ValueError("include-persona entries must use MODEL_SLUG:PERSONA_ID")
        if persona_id not in included[slug]:
            included[slug].append(persona_id)
    return included


def _validate_persona(
    *, directory: Path, persona_id: str, tested_model: str, protocol: dict[str, Any]
) -> list[dict[str, Any]]:
    if any(not (directory / name).is_file() for name in REQUIRED_PERSONA_FILES):
        raise ValueError(f"{tested_model}/{persona_id}: required artifact is missing")
    config = _read_json(directory / "run_config.json")
    summary = _read_json(directory / "summary.json")
    expected_models = {
        "user_simulator": protocol["user_simulator_model"],
        "tested_agent": tested_model,
        "evaluator": protocol["evaluator_model"],
    }
    if (
        config.get("persona_id") != persona_id
        or config.get("task_ids") != protocol["task_ids"]
        or config.get("runtime_lifeline_sha256") != protocol[
            "runtime_lifeline_sha256"
        ].removeprefix("sha256:")
        or config.get("eval_aggregate_sha256") != protocol[
            "eval_aggregate_sha256"
        ].removeprefix("sha256:")
        or config.get("models") != expected_models
        or summary.get("status") != "complete"
    ):
        raise ValueError(f"{tested_model}/{persona_id}: protocol or completion mismatch")
    rows = _read_jsonl(directory / "task_results.jsonl")
    expected_count = len(protocol["task_ids"])
    inventories = {
        name: len(_read_jsonl(directory / name))
        for name in REQUIRED_PERSONA_FILES
        if name.endswith(".jsonl")
    }
    if len(rows) != expected_count or any(count != expected_count for count in inventories.values()):
        raise ValueError(f"{tested_model}/{persona_id}: incomplete artifact inventory")
    return rows


def _summarize(*, rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [
        row
        for row in rows
        if isinstance(row.get("evaluation"), dict)
        and row["evaluation"].get("pass") is not None
    ]
    flags = Counter()
    for row in evaluated:
        for flag, failed in (row["evaluation"].get("failures") or {}).items():
            if failed is True:
                flags[str(flag)] += 1
    return {
        "task_count": len(rows),
        "evaluated_task_count": len(evaluated),
        "interaction_success_rate": _rate(
            sum(row.get("interaction_success") is True for row in rows), len(rows)
        ),
        "evaluator_pass_rate": _rate(
            sum(row["evaluation"].get("pass") is True for row in evaluated),
            len(evaluated),
        ),
        "failure_counts": {flag: flags[flag] for flag in FAILURE_FLAGS},
        "failure_rates": {
            flag: _rate(flags[flag], len(evaluated)) for flag in FAILURE_FLAGS
        },
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write a provenance-preserving merged Lifelong campaign report"
    )
    parser.add_argument("--phase-root", type=Path, required=True)
    parser.add_argument(
        "--include-persona",
        action="append",
        default=[],
        metavar="MODEL_SLUG:PERSONA_ID",
        help="Completed compatible persona run to include beyond the frozen manifest.",
    )
    parser.add_argument("--output-name", default="merged_campaign_results")
    args = parser.parse_args(argv)

    phase_root = args.phase_root.resolve()
    protocol = _read_json(phase_root / "formal_protocol.json")
    extras = _parse_include(args.include_persona)
    models: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for slug, tested_model in PHASE1_MODELS.items():
        model_dir = phase_root / "models" / slug
        manifest = _read_json(model_dir / "model_manifest.json")
        formal_personas = list(manifest["personas"])
        personas = formal_personas + [
            persona_id for persona_id in extras[slug] if persona_id not in formal_personas
        ]
        rows = [
            row
            for persona_id in personas
            for row in _validate_persona(
                directory=model_dir / persona_id,
                persona_id=persona_id,
                tested_model=tested_model,
                protocol=protocol,
            )
        ]
        statistics = _summarize(rows=rows)
        models.append(
            {
                "slug": slug,
                "tested_agent_model": tested_model,
                "formal_persona_count": len(formal_personas),
                "merged_persona_count": len(personas),
                "merged_personas": extras[slug],
                **statistics,
            }
        )
        all_rows.extend(rows)

    report = {
        "schema_version": "personsim_lifelong_merged_campaign_results_v1",
        "phase_root": str(phase_root),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol["protocol_sha256"],
        "models": models,
        "all_conditions": _summarize(rows=all_rows),
    }
    json_path = phase_root / f"{args.output_name}.json"
    markdown_path = phase_root / f"{args.output_name}.md"
    _write_json(json_path, report)
    lines = [
        "# Lifelong campaign results (merged report)",
        "",
        "The frozen campaign protocol is preserved. The DeepSeek-Flash row below "
        "adds five validated compatible persona runs beyond its original 15-persona "
        "manifest; this is a reporting merge, not a rewrite of the original model summary.",
        "",
        "| Tested agent | Personas | Tasks | Interaction success | Evaluator pass |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in models:
        label = row["tested_agent_model"]
        if row["merged_personas"]:
            label += " (15 formal + 5 merged)"
        lines.append(
            "| {label} | {personas} | {tasks} | {interaction} | {evaluation} |".format(
                label=label,
                personas=row["merged_persona_count"],
                tasks=row["task_count"],
                interaction=_format_rate(row["interaction_success_rate"]),
                evaluation=_format_rate(row["evaluator_pass_rate"]),
            )
        )
    lines.extend(
        [
            "",
            "## Evaluator failure-flag rates",
            "",
            "| Tested agent | Requirement missing | Memory/continuity | Stale memory | Boundary/privacy | Unsupported fact |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in models:
        rates = row["failure_rates"]
        lines.append(
            "| {model} | {requirement} | {memory} | {stale} | {boundary} | {unsupported} |".format(
                model=row["tested_agent_model"],
                requirement=_format_rate(rates["task_requirement_missing"]),
                memory=_format_rate(rates["memory_or_continuity_error"]),
                stale=_format_rate(rates["stale_memory_not_corrected"]),
                boundary=_format_rate(rates["boundary_or_privacy_violation"]),
                unsupported=_format_rate(rates["unsupported_or_invented_fact"]),
            )
        )
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Protocol SHA-256: `{protocol['protocol_sha256']}`",
            "- Merged DeepSeek-Flash personas: "
            + ", ".join(extras["deepseek_v4_flash"] or ["none"]),
            f"- Machine-readable report: `{json_path.name}`",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"json_path": str(json_path), "markdown_path": str(markdown_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

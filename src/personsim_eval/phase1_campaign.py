from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .aggregate_runtime import DEFAULT_DATASET, load_aggregate_runtime
from .runtime_memory import render_source_turns


PHASE1_MODELS = {
    "deepseek_v4_flash": "dashscope.deepseek-v4.1-flash-1017",
    "gpt_5_4_mini": "gpt-5.4-mini",
    "gemini_3_flash": "gemini-3-flash-preview",
    "claude_haiku_4_5": "claude-haiku-4-5-20251001",
}

# Keep the legacy slug/model binding unchanged for compatible resumes.
PAPER_MODELS = {
    "deepseek_v4_flash": "dashscope.deepseek-v4.1-flash-1017",
    "gpt_5_4_mini": "gpt-5.4-mini",
    "gemini_3_6_flash": "gemini-3.6-flash",
    "claude_haiku_4_5": "claude-haiku-4-5-20251001",
}


def campaign_profile(name: str) -> dict[str, Any]:
    if name == "paper":
        return {"models": dict(PAPER_MODELS), "recent_token_budget": 2048,
                "tested_agent_max_output_tokens": 8192,
                "user_simulator_model": "dashscope.deepseek-v4.1-flash-1017"}
    if name == "legacy":
        return {"models": dict(PHASE1_MODELS), "recent_token_budget": None,
                "tested_agent_max_output_tokens": 4096,
                "user_simulator_model": "gpt-4o-mini"}
    raise ValueError(f"unknown campaign profile: {name}")

FAILURE_FLAGS = (
    "task_requirement_missing",
    "memory_or_continuity_error",
    "stale_memory_not_corrected",
    "boundary_or_privacy_violation",
    "unsupported_or_invented_fact",
)


def file_sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_phase1_root(
    *, root: Path, data_dir: Path, dataset: str = DEFAULT_DATASET
) -> dict[str, Any]:
    root = root.resolve()
    data_dir = data_dir.resolve()
    # Loading validates the release and yields its revision: the recorded
    # campaign_revision for the internal release, or a hash-derived identity
    # for the public release that carries no provenance metadata.
    bundle = load_aggregate_runtime(data_dir, dataset=dataset)
    root.mkdir(parents=True, exist_ok=True)
    (root / "concurrency_probe").mkdir(exist_ok=True)
    model_dirs: dict[str, str] = {}
    for slug in PHASE1_MODELS:
        path = root / "models" / slug
        path.mkdir(parents=True, exist_ok=True)
        model_dirs[slug] = str(path)
    manifest = {
        "schema_version": "personsim_lifelong_phase1_campaign_v1",
        "campaign_id": root.name,
        "setting": "lifelong",
        "status": "concurrency_probe",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data": {
            "dataset": bundle.dataset,
            "campaign_revision": bundle.campaign_revision,
            "runtime_lifeline_sha256": file_sha256(bundle.runtime_lifeline_path),
            "eval_aggregate_sha256": file_sha256(bundle.eval_path),
        },
        "protocol": {
            "interaction_order": "sequential_per_persona",
            "evaluation": "asynchronous_after_frozen_interaction",
            "memory_pool": "isolated_per_persona",
            "failed_interactions_enter_memory": True,
        },
        "models": [
            {"slug": slug, "model": model, "output_dir": model_dirs[slug]}
            for slug, model in PHASE1_MODELS.items()
        ],
        "probe": {"status": "pending"},
    }
    path = root / "campaign_manifest.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("data") != manifest["data"]:
            raise ValueError("phase-1 root is bound to a different aggregate revision")
        return existing
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def recommended_concurrency(levels: list[dict[str, Any]]) -> int:
    passing = [
        int(row["concurrency"])
        for row in levels
        if row.get("success_count") == row.get("request_count")
        and not row.get("error_types")
    ]
    return max(passing, default=0)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _atomic_write_text(path: Path, text: str) -> None:
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(text, encoding="utf-8")
    stage.replace(path)


def _write_memory_json(
    path: Path,
    *,
    metadata: dict[str, Any],
    rows: list[dict[str, Any]],
    jsonl: bool,
) -> None:
    stage = path.with_name(path.name + ".tmp")
    with stage.open("w", encoding="utf-8", newline="\n") as handle:
        if jsonl:
            for row in rows:
                handle.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        else:
            handle.write("{")
            for index, (key, value) in enumerate(metadata.items()):
                if index:
                    handle.write(",")
                handle.write(json.dumps(key) + ":")
                handle.write(
                    json.dumps(
                        value,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
            handle.write(',"records":[')
            for index, row in enumerate(rows):
                if index:
                    handle.write(",")
                handle.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
            handle.write("]}\n")
    stage.replace(path)


def _write_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    _atomic_write_text(path, payload + "\n")


def _rate(count: int, total: int) -> dict[str, int | float | None]:
    return {
        "count": count,
        "total": total,
        "rate": count / total if total else None,
    }


def _result_statistics(task_rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [
        row
        for row in task_rows
        if isinstance(row.get("evaluation"), dict)
        and row["evaluation"].get("pass") is not None
    ]
    successful = [row for row in task_rows if row.get("interaction_success") is True]
    passed = [row for row in evaluated if row["evaluation"].get("pass") is True]
    failure_counts = {flag: 0 for flag in FAILURE_FLAGS}
    for row in evaluated:
        for flag, failed in (row["evaluation"].get("failures") or {}).items():
            if failed is True:
                failure_counts.setdefault(str(flag), 0)
                failure_counts[str(flag)] += 1
    return {
        "task_count": len(task_rows),
        "evaluated_task_count": len(evaluated),
        "interaction_success": _rate(len(successful), len(task_rows)),
        "evaluator_pass": _rate(len(passed), len(evaluated)),
        "failure_flags": {
            flag: _rate(count, len(evaluated))
            for flag, count in sorted(failure_counts.items())
        },
    }


def _memory_bank_rows(
    *,
    model_dir: Path,
    personas: list[str],
) -> list[dict[str, Any]]:
    combined: list[dict[str, Any]] = []
    for persona_id in personas:
        persona_dir = model_dir / persona_id
        memories = _read_jsonl(persona_dir / "memory_records.jsonl")
        embeddings = _read_jsonl(persona_dir / "memory_embeddings.jsonl")
        embedding_by_task: dict[str, dict[str, Any]] = {}
        for row in embeddings:
            task_id = str((row.get("task_key") or {}).get("task_id") or row.get("task_id") or "")
            if not task_id or task_id in embedding_by_task:
                raise ValueError(f"{persona_id}: invalid or duplicate memory embedding identity")
            embedding_by_task[task_id] = row
        if len(embedding_by_task) != len(memories):
            raise ValueError(f"{persona_id}: memory and embedding inventories differ")
        for memory in memories:
            task_key = memory.get("task_key") or {}
            task_id = str(task_key.get("task_id") or memory.get("task_id") or "")
            if str(task_key.get("persona_id") or "") != persona_id:
                raise ValueError(f"{persona_id}: memory contains another persona")
            embedding = embedding_by_task.get(task_id)
            if embedding is None or embedding.get("task_key") != task_key:
                raise ValueError(f"{persona_id}/{task_id}: memory embedding identity mismatch")
            vector = embedding.get("vector")
            dimensions = embedding.get("embedding_dimensions")
            if (
                not isinstance(vector, list)
                or not vector
                or dimensions != len(vector)
                or any(not isinstance(value, (int, float)) for value in vector)
            ):
                raise ValueError(f"{persona_id}/{task_id}: invalid memory embedding vector")
            text = render_source_turns(memory)
            text_hash = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
            if embedding.get("memory_text_sha256") != text_hash:
                raise ValueError(f"{persona_id}/{task_id}: memory text hash mismatch")
            combined.append(
                {
                    "schema_version": "personsim_scaling_memory_record_v1",
                    "row_index": len(combined),
                    "persona_id": persona_id,
                    "family_id": persona_id.split("_", 1)[0],
                    "task_id": task_id,
                    "task_index": memory.get("task_index"),
                    "interaction_success": memory.get("interaction_success") is True,
                    "source_turns": memory.get("source_turns") or [],
                    "embedding_model": embedding.get("embedding_model"),
                    "embedding_dimensions": dimensions,
                    "memory_text_sha256": text_hash,
                    "embedding": [float(value) for value in vector],
                }
            )
    persona_order = {persona_id: index for index, persona_id in enumerate(personas)}
    combined.sort(key=lambda row: (persona_order[row["persona_id"]], row["task_index"]))
    for index, row in enumerate(combined):
        row["row_index"] = index
    return combined


def _write_memory_sqlite(path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    stage = path.with_name(path.name + ".tmp")
    if stage.exists():
        stage.unlink()
    connection = sqlite3.connect(stage)
    try:
        connection.execute(
            """
            CREATE TABLE memories (
                row_index INTEGER PRIMARY KEY,
                persona_id TEXT NOT NULL,
                family_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                task_index INTEGER NOT NULL,
                interaction_success INTEGER NOT NULL,
                source_turns_json TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                embedding_dimensions INTEGER NOT NULL,
                memory_text_sha256 TEXT NOT NULL,
                embedding_f32 BLOB NOT NULL,
                UNIQUE (persona_id, task_id)
            )
            """
        )
        connection.execute("CREATE INDEX memories_persona_idx ON memories(persona_id)")
        connection.execute("CREATE INDEX memories_family_idx ON memories(family_id)")
        connection.execute("CREATE INDEX memories_task_idx ON memories(task_id)")
        connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO metadata(key, value_json) VALUES (?, ?)",
            [
                (key, json.dumps(value, ensure_ascii=False, sort_keys=True))
                for key, value in metadata.items()
            ],
        )
        connection.executemany(
            """
            INSERT INTO memories(
                row_index, persona_id, family_id, task_id, task_index,
                interaction_success, source_turns_json, embedding_model,
                embedding_dimensions, memory_text_sha256, embedding_f32
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["row_index"],
                    row["persona_id"],
                    row["family_id"],
                    row["task_id"],
                    row["task_index"],
                    int(row["interaction_success"]),
                    json.dumps(row["source_turns"], ensure_ascii=False, separators=(",", ":")),
                    row["embedding_model"],
                    row["embedding_dimensions"],
                    row["memory_text_sha256"],
                    struct.pack(
                        f"<{len(row['embedding'])}f",
                        *row["embedding"],
                    ),
                )
                for row in rows
            ],
        )
        connection.commit()
    finally:
        connection.close()
    stage.replace(path)


def _overview_markdown(overview: dict[str, Any]) -> str:
    lines = [
        "# Results overview",
        "",
        f"- Tested model: `{overview['tested_agent_model']}`",
        f"- Personas: {overview['persona_count']}",
        f"- Tasks: {overview['task_count']}",
        "",
        "## Overall",
        "",
        "| Metric | Count | Total | Rate |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("Interaction success", "interaction_success"),
        ("Evaluator pass", "evaluator_pass"),
    ):
        row = overview[key]
        rate = "n/a" if row["rate"] is None else f"{row['rate']:.2%}"
        lines.append(f"| {label} | {row['count']} | {row['total']} | {rate} |")
    lines.extend(
        [
            "",
            "## Failure flags",
            "",
            "| Flag | Count | Evaluated tasks | Rate |",
            "|---|---:|---:|---:|",
        ]
    )
    for flag, row in overview["failure_flags"].items():
        rate = "n/a" if row["rate"] is None else f"{row['rate']:.2%}"
        lines.append(f"| `{flag}` | {row['count']} | {row['total']} | {rate} |")
    lines.extend(
        [
            "",
            "## Per user",
            "",
            "| Persona | Tasks | Interaction success | Evaluator pass |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in overview["persona_results"]:
        interaction = row["interaction_success"]["rate"]
        passed = row["evaluator_pass"]["rate"]
        lines.append(
            f"| `{row['persona_id']}` | {row['task_count']} | "
            f"{'n/a' if interaction is None else f'{interaction:.2%}'} | "
            f"{'n/a' if passed is None else f'{passed:.2%}'} |"
        )
    return "\n".join(lines) + "\n"


def persona_run_complete(summary: dict[str, Any]) -> bool:
    """Every selected task finished its ordered interaction and entered memory."""
    selected = int(summary.get("selected_task_count") or 0)
    return bool(
        summary.get("status") in {"complete", "run_complete"}
        and selected > 0
        and int(summary.get("completed_task_count") or 0) == selected
        and int(summary.get("degraded_task_count") or 0) == 0
    )


def persona_summary_complete(
    *, run_summary: dict[str, Any], posthoc_summary: dict[str, Any] | None
) -> bool:
    """Run completion and post-hoc completion are independent gates."""
    if posthoc_summary is None:
        return False
    selected = int(run_summary.get("selected_task_count") or 0)
    return bool(
        persona_run_complete(run_summary)
        and posthoc_summary.get("status") == "complete"
        and int(posthoc_summary.get("evaluated_task_count") or 0) == selected
    )


def build_model_artifacts(
    *,
    model_dir: Path,
    personas: list[str],
    tested_model: str,
) -> dict[str, Any]:
    """Aggregate completed per-persona runs into scaling-ready model artifacts."""
    model_dir = model_dir.resolve()
    incomplete = []
    for persona_id in personas:
        run_summary_path = model_dir / persona_id / "summary.json"
        posthoc_path = model_dir / persona_id / "posthoc_summary.json"
        if not run_summary_path.is_file():
            incomplete.append(persona_id)
            continue
        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        posthoc = (
            json.loads(posthoc_path.read_text(encoding="utf-8"))
            if posthoc_path.is_file()
            else None
        )
        if not persona_summary_complete(
            run_summary=run_summary, posthoc_summary=posthoc
        ):
            incomplete.append(persona_id)
    if incomplete:
        raise ValueError(
            "model artifacts require completed run and post-hoc phases: "
            + ", ".join(incomplete)
        )
    memory_rows = _memory_bank_rows(model_dir=model_dir, personas=personas)
    embedding_models = {row["embedding_model"] for row in memory_rows}
    embedding_dimensions = {row["embedding_dimensions"] for row in memory_rows}
    if len(embedding_models) != 1 or len(embedding_dimensions) != 1:
        raise ValueError("model memory bank must use one embedding model and dimension")
    created_at = datetime.now(timezone.utc).isoformat()
    bank_metadata = {
        "schema_version": "personsim_scaling_memory_bank_v1",
        "tested_agent_model": tested_model,
        "persona_ids": list(personas),
        "persona_count": len(personas),
        "record_count": len(memory_rows),
        "embedding_model": next(iter(embedding_models)),
        "embedding_dimensions": next(iter(embedding_dimensions)),
        "created_at": created_at,
    }
    _write_memory_json(
        model_dir / "memory_bank.json",
        metadata=bank_metadata,
        rows=memory_rows,
        jsonl=False,
    )
    _write_memory_json(
        model_dir / "memory_bank.jsonl",
        metadata=bank_metadata,
        rows=memory_rows,
        jsonl=True,
    )
    _write_memory_sqlite(model_dir / "memory_index.sqlite3", memory_rows, bank_metadata)

    persona_task_rows: dict[str, list[dict[str, Any]]] = {
        persona_id: _read_jsonl(model_dir / persona_id / "task_results.jsonl")
        for persona_id in personas
    }
    task_rows = [row for persona_id in personas for row in persona_task_rows[persona_id]]
    statistics = _result_statistics(task_rows)
    persona_results = []
    for persona_id in personas:
        persona_statistics = _result_statistics(persona_task_rows[persona_id])
        persona_results.append({"persona_id": persona_id, **persona_statistics})
    overview = {
        "schema_version": "personsim_results_overview_v1",
        "tested_agent_model": tested_model,
        "persona_count": len(personas),
        **statistics,
        "persona_results": persona_results,
        "created_at": created_at,
    }
    _write_json(model_dir / "results_overview.json", overview)
    _atomic_write_text(model_dir / "results_overview.md", _overview_markdown(overview))

    persona_summaries = [
        json.loads((model_dir / persona_id / "summary.json").read_text(encoding="utf-8"))
        for persona_id in personas
    ]
    failure_counts = {
        flag: row["count"]
        for flag, row in overview["failure_flags"].items()
        if row["count"]
    }
    model_summary = {
        "schema_version": "personsim_lifelong_phase1_model_summary_v2",
        "tested_agent_model": tested_model,
        "persona_count": len(personas),
        "task_count": overview["task_count"],
        "evaluated_task_count": overview["evaluated_task_count"],
        "evaluator_pass_rate": overview["evaluator_pass"]["rate"],
        "interaction_success_rate": overview["interaction_success"]["rate"],
        "interaction_success": overview["interaction_success"],
        "evaluator_pass": overview["evaluator_pass"],
        "failure_counts": failure_counts,
        "failure_flags": overview["failure_flags"],
        "persona_results": persona_results,
        "persona_summaries": persona_summaries,
        "memory_bank": {
            key: value for key, value in bank_metadata.items() if key != "schema_version"
        },
        "artifacts": {
            "memory_bank_json": str(model_dir / "memory_bank.json"),
            "memory_bank_jsonl": str(model_dir / "memory_bank.jsonl"),
            "memory_index_sqlite": str(model_dir / "memory_index.sqlite3"),
            "results_overview_json": str(model_dir / "results_overview.json"),
            "results_overview_markdown": str(model_dir / "results_overview.md"),
        },
        "created_at": created_at,
    }
    _write_json(model_dir / "model_summary.json", model_summary)
    return {
        "model_summary": model_summary,
        "memory_bank": bank_metadata,
        "results_overview": overview,
    }

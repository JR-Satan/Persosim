"""Freeze a Lifelong memory bank with an explicit Scaling source policy."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .phase1_campaign import (
    _write_memory_json,
    _write_memory_sqlite,
    persona_run_complete,
)
from .runtime_memory import render_source_turns
from .scaling_campaign import (
    _validate_posthoc_bindings,
    _validated_posthoc_summary,
    _validated_run_config,
    _validated_run_summary,
    _validated_task_rows,
)


ELIGIBILITY_FILTER = "interaction_success_and_evaluator_pass_true_v1"
UNFILTERED_FILTER = "none_all_frozen_records"
FILTER_POLICIES = {
    "evaluator-pass": ELIGIBILITY_FILTER,
    "none": UNFILTERED_FILTER,
    "unfiltered": UNFILTERED_FILTER,
}
FILTER_CHOICES = tuple(FILTER_POLICIES)
BASELINE_FILES = (
    "run_config.json",
    "summary.json",
    "task_results.jsonl",
    "posthoc_summary.json",
    "evaluation_inputs.jsonl",
    "evaluation_results.jsonl",
    "interaction_results.jsonl",
)
STRICT_BASELINE_JUDGMENTS = "strict_current_posthoc_v1"
LEGACY_INLINE_JUDGMENTS = "legacy_inline_unverified"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_personas(values: list[str]) -> list[str]:
    personas: list[str] = []
    for value in values:
        if value not in personas:
            personas.append(value)
    return personas


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _task_inventory(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["task_key"]["task_id"]): row for row in rows}


def validate_current_lifelong_judgments(
    run_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate the latest 50 verdicts against this exact Lifelong run.

    The campaign validators are deliberately reused rather than reimplemented:
    source filtering and final aggregation must have the same run, frozen-input,
    judge, and latest-history definition of a current judgment.
    """
    run_dir = Path(run_dir).resolve()
    config = _validated_run_config(run_dir, setting="lifelong")
    task_rows = _validated_task_rows(run_dir, config=config, setting="lifelong")
    _validated_run_summary(run_dir, config=config, setting="lifelong")
    posthoc = _validated_posthoc_summary(run_dir, config=config, setting="lifelong")
    _validate_posthoc_bindings(
        run_dir,
        config=config,
        setting="lifelong",
        summary=posthoc,
        task_rows=task_rows,
    )
    return config, task_rows


def _validate_interaction_and_memory_bindings(
    *,
    persona_dir: Path,
    config: dict[str, Any],
    task_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Require one current interaction and memory for every judged task."""
    persona_id = persona_dir.name
    interactions = _read_jsonl(persona_dir / "interaction_results.jsonl")
    memories = _read_jsonl(persona_dir / "memory_records.jsonl")
    tasks = _task_inventory(task_rows)
    if len(task_rows) != 50 or len(tasks) != len(task_rows):
        raise ValueError(f"{persona_id}: duplicate or incomplete task inventory")
    if len(interactions) != 50 or len(memories) != 50:
        raise ValueError(f"{persona_id}: interaction and memory inventories are incomplete")
    interactions_by_task = _task_inventory(interactions)
    memories_by_task = _task_inventory(memories)
    if (
        len(interactions_by_task) != len(interactions)
        or len(memories_by_task) != len(memories)
        or set(tasks) != set(interactions_by_task)
        or set(tasks) != set(memories_by_task)
    ):
        raise ValueError(f"{persona_id}: task, interaction, and memory inventories differ")
    run_id = config.get("run_id")
    for task_id, task in tasks.items():
        interaction = interactions_by_task[task_id]
        memory = memories_by_task[task_id]
        for label, row in (("interaction", interaction), ("memory", memory)):
            key = row.get("task_key") or {}
            if (
                key.get("persona_id") != persona_id
                or key.get("task_id") != task_id
                or row.get("task_index") != task.get("task_index")
                or type(row.get("interaction_success")) is not bool
            ):
                raise ValueError(f"{persona_id}/{task_id}: invalid {label} task binding")
        if run_id is not None and interaction.get("run_id") != run_id:
            raise ValueError(f"{persona_id}/{task_id}: interaction run binding is stale")
        success = task.get("interaction_success")
        if (
            type(success) is not bool
            or interaction.get("interaction_success") != success
            or memory.get("interaction_success") != success
        ):
            raise ValueError(
                f"{persona_id}/{task_id}: interaction-success flags disagree across artifacts"
            )
    return memories_by_task


def _validate_unfiltered_run(
    *,
    persona_dir: Path,
    config: dict[str, Any],
    run_summary: dict[str, Any],
) -> dict[str, Any]:
    """Validate run identity when available, without requiring post-hoc rows."""
    if config.get("schema_version") == "personsim_run_config_v2":
        config = _validated_run_config(persona_dir, setting="lifelong")
        _validated_run_summary(persona_dir, config=config, setting="lifelong")
    elif not persona_run_complete(run_summary):
        # Only the explicitly labelled legacy source-freezing path may use the
        # older summary-only run check. It never satisfies Scaling preflight.
        raise ValueError(f"{persona_dir.name}: incomplete Lifelong interactions")
    return config


def _resume_finalized_source(
    *,
    source: Path,
    output: Path,
    policy: str,
) -> dict[str, Any] | None:
    bank_path = output / "memory_bank.json"
    if not output.is_dir() or not bank_path.is_file():
        return None
    bank = _read_json(bank_path)
    actual = bank.get("peer_memory_eligibility_filter")
    if actual != policy:
        raise ValueError(
            "existing Scaling source has a different filter: "
            f"expected {policy}, found {actual}; use a new output root"
        )
    provenance = bank.get("source_provenance") or {}
    previous_source = provenance.get("source_model_dir")
    if previous_source and Path(str(previous_source)).resolve() != source:
        raise ValueError("existing Scaling source belongs to a different source model directory")
    summary = _read_json(output / "model_summary.json")
    if summary.get("peer_memory_eligibility_filter") != policy:
        raise ValueError("existing Scaling source summary has inconsistent filter metadata")
    # Finalized sources are immutable; an identical request is safe to resume.
    return summary


def build_scaling_source(
    *,
    source_model_dir: Path,
    output_root: Path,
    filter_choice: str = "evaluator-pass",
    include_personas: list[str] | None = None,
    expected_persona_count: int = 20,
) -> dict[str, Any]:
    """Freeze a read-only Scaling bank under the selected source policy.

    ``evaluator-pass`` retains successful interactions with a current passing
    judgment. ``none``/``unfiltered`` retains every complete frozen interaction,
    including failed interactions and records without an evaluator-pass verdict.
    """
    if filter_choice not in FILTER_POLICIES:
        raise ValueError(
            "unknown Scaling source filter: " + str(filter_choice)
        )
    canonical_choice = "none" if filter_choice == "unfiltered" else filter_choice
    policy = FILTER_POLICIES[filter_choice]
    evaluator_pass_only = canonical_choice == "evaluator-pass"
    source = Path(source_model_dir).resolve()
    output = Path(output_root).resolve()
    resumed = _resume_finalized_source(source=source, output=output, policy=policy)
    if resumed is not None:
        return resumed
    if output.exists():
        raise FileExistsError(f"filtered Scaling source already exists: {output}")

    manifest_path = source / "model_manifest.json"
    manifest = _read_json(manifest_path)
    tested_model = str(manifest.get("tested_agent_model") or "")
    if not tested_model:
        raise ValueError("source model manifest is missing tested_agent_model")
    personas = _parse_personas(list(manifest["personas"]) + list(include_personas or []))
    if len(personas) != expected_persona_count:
        raise ValueError(
            f"filtered Scaling source requires exactly {expected_persona_count} personas"
        )
    protocol_path = source.parents[1] / "formal_protocol.json"
    if not protocol_path.is_file():
        # The joint campaign writes one shared protocol at the phase root;
        # per-model copies are optional.
        protocol_path = source.parents[2] / "lifelong-joint" / "formal_protocol.json"
    source_manifest = _read_json(protocol_path)
    if source_manifest.get("recent_memory_token_budget") is not None:
        # New NaiveRAG campaigns explicitly pin source-user order; JSON object
        # key sorting in model_manifest must not silently change peer tie breaks.
        source_order = source_manifest.get("persona_order") or []
        if set(source_order) != set(personas) or len(source_order) != len(personas):
            raise ValueError("source protocol persona inventory differs from the model manifest")
        personas = list(source_order)
    expected_models = {
        "user_simulator": source_manifest["user_simulator_model"],
        "tested_agent": tested_model,
        "evaluator": source_manifest["evaluator_model"],
    }
    rows: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    counts = Counter()
    source_artifacts: dict[str, dict[str, Any]] = {}
    baseline_artifacts: dict[str, list[dict[str, Any]]] = {}
    judgment_provenances = {STRICT_BASELINE_JUDGMENTS} if evaluator_pass_only else set()

    def record_source_artifact(path: Path) -> None:
        key = str(path.resolve())
        if key not in source_artifacts:
            source_artifacts[key] = {
                "path": key,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }

    record_source_artifact(manifest_path)
    record_source_artifact(protocol_path)
    stage = output.with_name(output.name + ".preparing")
    if stage.exists():
        raise FileExistsError(f"staging path already exists: {stage}")
    stage.mkdir(parents=True)
    try:
        for persona_id in personas:
            persona_dir = source / persona_id
            config_path = persona_dir / "run_config.json"
            run_summary_path = persona_dir / "summary.json"
            task_results_path = persona_dir / "task_results.jsonl"
            posthoc_path = persona_dir / "posthoc_summary.json"
            memory_path = persona_dir / "memory_records.jsonl"
            embedding_path = persona_dir / "memory_embeddings.jsonl"
            config = _read_json(config_path)
            run_summary = _read_json(run_summary_path)
            if config.get("models") != expected_models:
                raise ValueError(f"{persona_id}: incompatible Lifelong run")
            interaction_path = persona_dir / "interaction_results.jsonl"
            interaction_rows = _read_jsonl(interaction_path)
            judged_rows = _read_jsonl(task_results_path)
            strict_current = False
            if evaluator_pass_only:
                try:
                    config, task_rows = validate_current_lifelong_judgments(persona_dir)
                except (OSError, ValueError) as exc:
                    raise ValueError(
                        f"{persona_id}: incomplete Lifelong run or current judgments: {exc}"
                    ) from exc
                strict_current = True
            else:
                # An unfiltered peer bank is allowed before judging. If a
                # complete current post-hoc phase already exists, use its bound
                # rows; otherwise failed modern validation is never hidden by
                # stale inline verdicts.
                if (
                    posthoc_path.is_file()
                    and config.get("schema_version") == "personsim_run_config_v2"
                ):
                    try:
                        config, task_rows = validate_current_lifelong_judgments(
                            persona_dir
                        )
                        strict_current = True
                    except (OSError, ValueError):
                        task_rows = interaction_rows
                        judged_rows = []
                if not strict_current:
                    config = _validate_unfiltered_run(
                        persona_dir=persona_dir,
                        config=config,
                        run_summary=run_summary,
                    )
                    if judged_rows:
                        interactions_by_task = _task_inventory(interaction_rows)
                        judgments_by_task = _task_inventory(judged_rows)
                        if (
                            len(judgments_by_task) != len(judged_rows)
                            or set(interactions_by_task) != set(judgments_by_task)
                        ):
                            raise ValueError(
                                f"{persona_id}: interaction and judgment inventories differ"
                            )
                        task_rows = [
                            {
                                **interactions_by_task[task_id],
                                "evaluation": (
                                    judgments_by_task[task_id].get("evaluation") or {}
                                ),
                            }
                            for task_id in interactions_by_task
                        ]
                    else:
                        task_rows = interaction_rows
                if strict_current:
                    judgment_provenances.add(STRICT_BASELINE_JUDGMENTS)
                elif posthoc_path.is_file() and config.get("schema_version") == "personsim_run_config_v2":
                    judgment_provenances.add("current_posthoc_validation_failed")
                elif any(
                    isinstance(row.get("evaluation"), dict)
                    and type(row["evaluation"].get("pass")) is bool
                    for row in judged_rows
                ):
                    judgment_provenances.add(LEGACY_INLINE_JUDGMENTS)
                else:
                    judgment_provenances.add("posthoc_pending")

            for path in {
                config_path,
                run_summary_path,
                task_results_path,
                memory_path,
                embedding_path,
                interaction_path,
                *(persona_dir / name for name in BASELINE_FILES),
            }:
                if path.is_file():
                    record_source_artifact(path)
                elif path in {config_path, run_summary_path, task_results_path, memory_path, embedding_path, interaction_path}:
                    raise ValueError(f"{persona_id}: required source artifact is missing: {path.name}")

            tasks = _task_inventory(task_rows)
            memories = _validate_interaction_and_memory_bindings(
                persona_dir=persona_dir,
                config=config,
                task_rows=task_rows,
            )
            embeddings = _task_inventory(_read_jsonl(embedding_path))
            if set(tasks) != set(embeddings) or len(embeddings) != 50:
                raise ValueError(f"{persona_id}: task, memory, and embedding inventories differ")
            for task_id in sorted(tasks):
                task = tasks[task_id]
                memory = memories[task_id]
                raw_evaluator_pass = (task.get("evaluation") or {}).get("pass")
                if evaluator_pass_only and type(raw_evaluator_pass) is not bool:
                    raise ValueError(f"{persona_id}/{task_id}: missing current evaluator judgment")
                if (
                    type(task.get("interaction_success")) is not bool
                    or type(memory.get("interaction_success")) is not bool
                ):
                    raise ValueError(f"{persona_id}/{task_id}: incomplete interaction status")
                evaluator_pass = raw_evaluator_pass is True
                interaction_success = task["interaction_success"]
                # Evaluator-pass matches native population qualification. The
                # explicit unfiltered experiment retains every frozen record.
                eligible = not evaluator_pass_only or (evaluator_pass and interaction_success)
                counts["source_task_count"] += 1
                counts["interaction_success_count"] += int(interaction_success)
                counts["evaluator_pass_count"] += int(evaluator_pass)
                ledger.append({
                    "persona_id": persona_id,
                    "task_id": task_id,
                    "evaluator_pass": raw_evaluator_pass if type(raw_evaluator_pass) is bool else None,
                    "interaction_success": interaction_success,
                    "eligible": eligible,
                })
                if not eligible:
                    continue
                embedding = embeddings[task_id]
                text = render_source_turns(memory)
                text_hash = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
                vector = embedding.get("vector") or []
                if embedding.get("memory_text_sha256") != text_hash or not vector:
                    raise ValueError(f"{persona_id}/{task_id}: invalid frozen memory embedding")
                rows.append({
                    "schema_version": "personsim_scaling_memory_record_v2",
                    "row_index": len(rows), "persona_id": persona_id,
                    "family_id": persona_id.split("_", 1)[0], "task_id": task_id,
                    "task_index": memory["task_index"],
                    "interaction_success": memory.get("interaction_success") is True,
                    "source_turns": memory.get("source_turns") or [],
                    "embedding_model": embedding["embedding_model"],
                    "embedding_dimensions": embedding["embedding_dimensions"],
                    "memory_text_sha256": text_hash,
                    "embedding": [float(value) for value in vector],
                    "evaluator_pass": raw_evaluator_pass if type(raw_evaluator_pass) is bool else None,
                })
                counts["eligible_record_count"] += 1
            target = stage / persona_id
            target.mkdir()
            baseline_artifacts[persona_id] = []
            for name in BASELINE_FILES:
                baseline_path = persona_dir / name
                if not baseline_path.is_file():
                    if evaluator_pass_only:
                        raise ValueError(
                            f"{persona_id}: current judgment artifact is missing: {name}"
                        )
                    continue
                shutil.copy2(baseline_path, target / name)
                baseline_artifacts[persona_id].append({
                    "name": name,
                    "bytes": (target / name).stat().st_size,
                    "sha256": _sha256(target / name),
                })
        rows.sort(key=lambda row: (personas.index(row["persona_id"]), int(row["task_index"])))
        for index, row in enumerate(rows):
            row["row_index"] = index
        models = {row["embedding_model"] for row in rows}
        dimensions = {row["embedding_dimensions"] for row in rows}
        if len(models) != 1 or len(dimensions) != 1:
            raise ValueError("frozen peer memories must have one embedding schema")
        created_at = datetime.now(timezone.utc).isoformat()
        metadata = {
            "schema_version": (
                "personsim_scaling_evaluator_pass_memory_bank_v1"
                if evaluator_pass_only
                else "personsim_scaling_unfiltered_memory_bank_v1"
            ),
            "tested_agent_model": tested_model,
            "persona_ids": personas, "persona_count": len(personas),
            "source_task_count": counts["source_task_count"],
            "record_count": len(rows),
            "eligible_record_count": len(rows),
            "filter_choice": canonical_choice,
            "peer_memory_eligibility_filter": policy,
            "baseline_judgment_provenance": (
                STRICT_BASELINE_JUDGMENTS
                if len(judgment_provenances) == 1
                else sorted(judgment_provenances)
            ),
            "baseline_judgments_validated_for_scaling": (
                judgment_provenances == {STRICT_BASELINE_JUDGMENTS}
            ),
            "baseline_artifacts": baseline_artifacts,
            **({
                "legacy_inline_judgments": {
                    "status": "unverified_not_valid_for_scaling_preflight",
                    "source": "task_results.jsonl inline evaluations",
                    "current_posthoc_bindings_validated": False,
                },
            } if LEGACY_INLINE_JUDGMENTS in judgment_provenances else {}),
            "source_interaction_success_count": counts["interaction_success_count"],
            "source_evaluator_pass_count": counts["evaluator_pass_count"],
            "ineligible_record_count": counts["source_task_count"] - len(rows),
            "embedding_model": next(iter(models)),
            "embedding_dimensions": next(iter(dimensions)),
            "source_provenance": {
                "source_model_dir": str(source),
                "model_manifest_path": str(manifest_path.resolve()),
                "model_manifest_sha256": _sha256(manifest_path),
                "protocol_path": str(protocol_path.resolve()),
                "protocol_file_sha256": _sha256(protocol_path),
                "protocol_sha256": source_manifest.get("protocol_sha256"),
                "artifacts": [source_artifacts[key] for key in sorted(source_artifacts)],
            },
            "created_at": created_at,
        }
        _write_memory_json(stage / "memory_bank.json", metadata=metadata, rows=rows, jsonl=False)
        _write_memory_json(stage / "memory_bank.jsonl", metadata=metadata, rows=rows, jsonl=True)
        _write_memory_sqlite(stage / "memory_index.sqlite3", rows, metadata)
        with (stage / "peer_memory_eligibility.jsonl").open("w", encoding="utf-8") as handle:
            for row in ledger:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        overview = {**metadata, "eligibility_ledger_sha256": _sha256(stage / "peer_memory_eligibility.jsonl")}
        (stage / "results_overview.json").write_text(json.dumps(overview, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (stage / "model_summary.json").write_text(json.dumps(overview, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if evaluator_pass_only:
            title = "# Evaluator-pass Scaling peer source"
            description = "- Only successful interactions with a passing current judgment are included.\n"
        else:
            title = "# Unfiltered Scaling peer source"
            description = (
                "- All complete frozen interactions are included, without evaluator-pass qualification.\n"
                "- This is a deliberately different experiment, not the evaluator-pass formal source.\n"
            )
        (stage / "results_overview.md").write_text(
            f"{title}\n\n"
            f"- Source tasks: {counts['source_task_count']}\n"
            f"- Included peer memories: {len(rows)}\n"
            f"- Filter: `{policy}`\n"
            f"{description}"
            "- Peer examples remain non-authoritative hints only.\n",
            encoding="utf-8",
        )
        stage.replace(output)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {"output_root": str(output), **metadata}


def build_evaluator_pass_source(
    *,
    source_model_dir: Path,
    output_root: Path,
    include_personas: list[str] | None = None,
    expected_persona_count: int = 20,
) -> dict[str, Any]:
    """Compatibility entry point for the formal evaluator-pass source bank."""
    return build_scaling_source(
        source_model_dir=source_model_dir,
        output_root=output_root,
        filter_choice="evaluator-pass",
        include_personas=include_personas,
        expected_persona_count=expected_persona_count,
    )

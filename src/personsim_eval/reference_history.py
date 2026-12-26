"""Frozen reference histories for the RQ1 Tasks 26--50 continuation.

Reference answers are source transcripts, never target answers.  The target
runner stores only its own continuation artifacts; the sealed prefix is loaded
into the memory store before those artifacts when restoring the ordered stream.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from .aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from .aggregate_runtime import dataset_paths
from .runtime_memory import render_source_turns


PREFIX_TASK_IDS = tuple(f"task_{index:03d}" for index in range(1, 26))
TARGET_TASK_IDS = tuple(f"task_{index:03d}" for index in range(26, 51))
REFERENCE_FILES = (
    "run_config.json", "history_protocol.json", "interaction_results.jsonl",
    "evaluation_inputs.jsonl", "memory_records.jsonl", "memory_embeddings.jsonl",
)
SEAL_NAME = "reference_seal.json"
PROTOCOL_ID = "personsim_reference_history_v1"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required regular artifact is missing: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"artifact must contain an object: {path.name}")
    return value


def _rows(path: Path, *, required: bool = True) -> list[dict[str, Any]]:
    if not path.exists() and not required:
        return []
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required regular artifact is missing: {path.name}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"artifact rows must be objects: {path.name}")
    return rows


def data_binding(data_dir: Path, dataset: str) -> dict[str, str]:
    paths = (*dataset_paths(data_dir, dataset), data_dir / "persona_instances_5x20.jsonl")
    manifest = data_dir / "input-manifest.json"
    if manifest.exists():
        paths += (manifest,)
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"required regular data file is missing: {path.name}")
    binding = {path.name: file_sha256(path) for path in paths}
    if manifest.exists():
        declared = (_json(manifest).get("files") or {})
        if any(not isinstance(declared.get(path.name), dict)
               or declared[path.name].get("sha256") != binding[path.name]
               for path in paths if path != manifest):
            raise ValueError("input manifest and actual data-file hashes differ")
    return binding


def _keys(rows: list[dict[str, Any]], persona_id: str, tasks: tuple[str, ...], name: str) -> None:
    expected = [{"persona_id": persona_id, "task_id": task} for task in tasks[:len(rows)]]
    if len(rows) > len(tasks) or [row.get("task_key") for row in rows] != expected:
        raise ValueError(f"duplicate, foreign, missing, or reordered tasks in {name}")


def _validate_completed_records(
    directory: Path, persona_id: str, tasks: tuple[str, ...], config: dict[str, Any],
    *, complete: bool,
) -> dict[str, list[dict[str, Any]]]:
    names = REFERENCE_FILES[2:]
    records = {name: _rows(directory / name, required=complete) for name in names}
    for name, rows in records.items():
        _keys(rows, persona_id, tasks, name)
    counts = {len(rows) for rows in records.values()}
    if len(counts) != 1 or (complete and counts != {len(tasks)}):
        raise ValueError("completed interaction, memory, embedding, and evaluator-input inventories differ")
    for result, frozen, memory, embedded in zip(*(records[name] for name in names)):
        task_id = result["task_key"]["task_id"]
        index = int(task_id.rsplit("_", 1)[1])
        turns = result.get("transcript")
        if (result.get("degraded") is True or result.get("task_index") != index
                or result.get("run_id") != config.get("run_id")
                or type(result.get("interaction_success")) is not bool
                or result.get("terminal_signal") not in {"Accept", "Reject"}
                or result.get("interaction_success") != (result.get("terminal_signal") == "Accept")
                or not isinstance(turns, list) or len(turns) not in {5, 7}
                or any(not isinstance(turn, dict) or set(turn) != {"role", "content"}
                       or turn["role"] not in {"user", "assistant"}
                       or not isinstance(turn["content"], str) or not turn["content"].strip()
                       for turn in turns)
                or [turn["role"] for turn in turns] != ["user" if n % 2 == 0 else "assistant"
                                                       for n in range(len(turns))]):
            raise ValueError(f"{task_id}: reference requires a complete natural interaction")
        expected_memory = {
            "task_key": result["task_key"], "task_id": task_id, "task_index": index,
            "source_turns": turns, "interaction_success": result["interaction_success"],
        }
        if memory != expected_memory:
            raise ValueError(f"{task_id}: memory contains hidden fields or differs from its transcript")
        vector = embedded.get("vector")
        if (embedded.get("schema_version") != "personsim_memory_embedding_v1"
                or embedded.get("task_id") != task_id or embedded.get("task_index") != index
                or embedded.get("embedding_model") != config.get("embedding_model")
                or not isinstance(vector, list) or not vector
                or any(type(value) not in {int, float} or not math.isfinite(value) for value in vector)
                or embedded.get("embedding_dimensions") != len(vector)
                or config.get("embedding_dimensions") not in {None, len(vector)}
                or embedded.get("memory_text_sha256") != "sha256:" + hashlib.sha256(
                    render_source_turns(memory).encode("utf-8")).hexdigest()):
            raise ValueError(f"{task_id}: persisted embedding identity, vector, or transcript hash differs")
        payload = frozen.get("evaluator_input")
        if (frozen.get("schema_version") != "personsim_frozen_evaluator_input_v1"
                or frozen.get("run_id") != config.get("run_id")
                or frozen.get("task_index") != index or not isinstance(payload, dict)
                or frozen.get("evaluator_input_sha256") != json_sha256(payload)
                or payload.get("persona_id") != result["task_key"]["persona_id"]
                or payload.get("task_id") != task_id
                or payload.get("task_index") != index
                or not isinstance(payload.get("checks"), list)
                or not isinstance(payload.get("retrieval_diagnostics"), dict)
                or not isinstance(payload["retrieval_diagnostics"].get("memory_checks"), dict)
                or [{"role": turn.get("role"), "content": turn.get("content")}
                    for turn in payload.get("current_transcript", [])] != turns):
            raise ValueError(f"{task_id}: frozen evaluator input does not bind the completed transcript")
    dimensions = {row["embedding_dimensions"] for row in records["memory_embeddings.jsonl"]}
    if len(dimensions) > 1:
        raise ValueError("embedding dimensions changed within the history")
    return records


def _validate_protocol_config(config: dict[str, Any], *, tasks: tuple[str, ...]) -> None:
    expected = {
        "task_ids": list(tasks), "max_turns": 7, "memory_count_limit": 2,
        "recent_memory_token_budget": 2048, "older_memory_token_budget": 2048,
        "memory_token_budget": 4096, "memory_token_budget_enforced": True,
        "memory_protocol_id": "naiverag_independent_recent_older_v4",
        "evaluation_deferred": True, "evaluation_strategy": "2plus1",
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("reference configuration differs from the frozen RQ1 protocol")
    tested = (config.get("completion_settings") or {}).get("tested_agent") or {}
    if tested.get("max_output_tokens") != 8192 or tested.get("model") != (config.get("models") or {}).get("tested_agent"):
        raise ValueError("reference tested-agent configuration requires the frozen 8192-token output cap")
    if not config.get("evaluator_secondary_model"):
        raise ValueError("reference configuration requires the second judge identity")


def seal_reference(directory: Path, *, reference_id: str) -> dict[str, Any]:
    """Seal an existing, complete prefix without running or judging any task."""
    directory = directory.absolute()
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("reference directory must be a regular directory")
    config = _json(directory / "run_config.json")
    protocol = _json(directory / "history_protocol.json")
    _validate_protocol_config(config, tasks=PREFIX_TASK_IDS)
    if (protocol.get("schema_version") != PROTOCOL_ID or protocol.get("phase") != "prefix"
            or protocol.get("reference_id") != reference_id
            or protocol.get("persona_id") != config.get("persona_id")
            or protocol.get("reference_model") != (config.get("models") or {}).get("tested_agent")
            or protocol.get("runtime_lifeline_sha256") != config.get("runtime_lifeline_sha256")
            or protocol.get("eval_aggregate_sha256") != config.get("eval_aggregate_sha256")):
        raise ValueError("reference protocol and run configuration identities differ")
    records = _validate_completed_records(directory, config["persona_id"], PREFIX_TASK_IDS, config, complete=True)
    seal = {
        "schema_version": PROTOCOL_ID, "reference_id": reference_id,
        "reference_model": protocol["reference_model"], "persona_id": config["persona_id"],
        "dataset": config["dataset"], "task_ids": list(PREFIX_TASK_IDS),
        "data_sha256": protocol["data_sha256"],
        "file_sha256": {name: file_sha256(directory / name) for name in REFERENCE_FILES},
        "memory_embedding_bindings": [{
            "task_id": row["task_id"], "memory_text_sha256": row["memory_text_sha256"],
            "embedding_record_sha256": json_sha256(row), "vector_sha256": json_sha256(row["vector"]),
        } for row in records["memory_embeddings.jsonl"]],
    }
    path = directory / SEAL_NAME
    if path.exists():
        if _json(path) != seal:
            raise ValueError("sealed reference identity or actual reference-file hashes changed")
    else:
        AggregateLifelineRunner._write_json(path, seal)
    return seal


def load_reference(directory: Path, *, data_dir: Path, dataset: str, persona_id: str,
                   reference_id: str) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Verify the immutable source before a target can consume it."""
    seal = _json(directory / SEAL_NAME)
    if (seal.get("schema_version") != PROTOCOL_ID or seal.get("reference_id") != reference_id
            or seal.get("persona_id") != persona_id or seal.get("dataset") != dataset
            or seal.get("task_ids") != list(PREFIX_TASK_IDS)
            or seal.get("data_sha256") != data_binding(data_dir, dataset)
            or set(seal.get("file_sha256") or {}) != set(REFERENCE_FILES)):
        raise ValueError("sealed reference identity, data binding, or inventory differs")
    for name, wanted in seal["file_sha256"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or file_sha256(path) != wanted:
            raise ValueError(f"sealed reference file hash changed: {name}")
    config = _json(directory / "run_config.json")
    _validate_protocol_config(config, tasks=PREFIX_TASK_IDS)
    protocol = _json(directory / "history_protocol.json")
    if (protocol.get("data_sha256") != seal["data_sha256"]
            or protocol.get("reference_id") != reference_id
            or protocol.get("reference_model") != seal.get("reference_model")
            or config.get("persona_id") != persona_id
            or config.get("dataset") != dataset
            or (config.get("models") or {}).get("tested_agent") != seal.get("reference_model")):
        raise ValueError("sealed reference protocol and run identity differ")
    runtime_path, eval_path = dataset_paths(data_dir, dataset)
    if (config.get("runtime_lifeline_sha256") != seal["data_sha256"][runtime_path.name]
            or config.get("eval_aggregate_sha256") != seal["data_sha256"][eval_path.name]):
        raise ValueError("reference run configuration and frozen data hashes differ")
    records = _validate_completed_records(directory, persona_id, PREFIX_TASK_IDS, config, complete=True)
    bindings = [{"task_id": row["task_id"], "memory_text_sha256": row["memory_text_sha256"],
                 "embedding_record_sha256": json_sha256(row), "vector_sha256": json_sha256(row["vector"])}
                for row in records["memory_embeddings.jsonl"]]
    if seal.get("memory_embedding_bindings") != bindings:
        raise ValueError("reference seal embedding bindings differ")
    return seal, records


def _safe_output(config: AggregateRunConfig) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", config.run_id) or config.run_id in {".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    directory = config.output_root / config.run_id
    if directory.is_symlink():
        raise ValueError("output directory cannot be a symlink")
    if directory.exists() and (not directory.is_dir() or (not config.resume and any(directory.iterdir()))):
        raise FileExistsError("fresh history run requires a missing or empty destination")
    if config.resume and (not directory.is_dir() or not (directory / "history_protocol.json").is_file()):
        raise ValueError("resume requires an existing frozen history protocol")
    return directory


def history_protocol(runner: AggregateLifelineRunner, *, phase: str, reference_id: str,
                     reference: dict[str, Any] | None = None, reference_dir: Path | None = None) -> dict[str, Any]:
    config = runner._run_config_record(runner._selected_tasks())
    root = Path(__file__).resolve().parents[2]
    code_files = ("scripts/run_reference_history.py", "src/personsim_eval/reference_history.py",
                  "src/personsim_eval/aggregate_runner.py", "src/personsim_eval/runtime_memory.py",
                  "src/personsim_eval/runtime_prompts.py", "src/personsim_eval/aggregate_runtime.py")
    value = {
        "schema_version": PROTOCOL_ID, "phase": phase, "reference_id": reference_id,
        "persona_id": config["persona_id"], "dataset": config["dataset"],
        "reference_model": reference["reference_model"] if reference else config["models"]["tested_agent"],
        "target_model": config["models"]["tested_agent"] if reference else None,
        "source_task_ids": list(PREFIX_TASK_IDS),
        "scored_task_ids": list(TARGET_TASK_IDS) if reference else [],
        "runtime_lifeline_sha256": config["runtime_lifeline_sha256"],
        "eval_aggregate_sha256": config["eval_aggregate_sha256"],
        "data_sha256": data_binding(runner.config.data_dir, runner.config.dataset),
        "code_sha256": {name: file_sha256(root / name) for name in code_files},
        "completion_settings": config["completion_settings"],
        "embedding_model": config["embedding_model"], "embedding_dimensions": config["embedding_dimensions"],
        "common_prompt_sha256": config["common_prompt_sha256"],
        "recent_memory_token_budget": 2048, "older_memory_token_budget": 2048,
        "evaluation_strategy": config["evaluation_strategy"],
        "evaluator_secondary_model": config["evaluator_secondary_model"],
        "evaluation_deferred": True,
    }
    if reference:
        value["reference_seal_sha256"] = file_sha256(reference_dir / SEAL_NAME)
        value["reference_file_sha256"] = copy.deepcopy(reference["file_sha256"])
    secondary = runner.secondary_evaluator_settings
    if secondary is not None:
        value["secondary_completion_settings"] = {
            "model": secondary.model, "temperature": secondary.temperature,
            "max_output_tokens": secondary.max_output_tokens,
            "timeout_seconds": secondary.timeout_seconds, "max_retries": secondary.max_retries,
            "response_format_json": secondary.response_format_json,
        }
    return value


def prepare_history(runner: AggregateLifelineRunner, protocol: dict[str, Any], *, write: bool) -> None:
    directory = _safe_output(runner.config)
    path = directory / "history_protocol.json"
    if path.exists() and _json(path) != protocol:
        raise ValueError("resume history provenance, source files, data, models, or execution code changed")
    if write:
        directory.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            runner._write_json(path, protocol)
        # The wrapper created the otherwise empty output.  The base runner's
        # frozen-config checks remain active while it writes into that output.
        runner.config = replace(runner.config, resume=True)


class ReferencePrefixRunner(AggregateLifelineRunner):
    """Bounded reference generation with strict ordered resume validation."""

    def __init__(self, config: AggregateRunConfig, *, reference_id: str, **kwargs: Any) -> None:
        if (not config.task_ids or config.task_ids != PREFIX_TASK_IDS[:len(config.task_ids)]
                or config.recent_token_budget != 2048 or not config.defer_evaluation
                or config.evaluation_strategy != "2plus1" or not config.evaluator_secondary_model):
            raise ValueError("reference must be an ordered Tasks 1--25 prefix with the frozen RQ1 protocol")
        super().__init__(config, **kwargs)
        self.reference_id = reference_id
        if self.role_settings["tested_agent"].max_output_tokens != 8192:
            raise ValueError("RQ1 tested-agent output cap must be 8192 tokens")

    def preflight(self) -> dict[str, Any]:
        report = super().preflight()
        if self.config.resume and (self.output_dir / "run_config.json").exists():
            frozen = _json(self.output_dir / "run_config.json")
            self._validate_resume_config(existing=frozen, current=self._run_config_record(self._selected_tasks()))
            _validate_completed_records(self.output_dir, self.config.persona_id, self.config.task_ids,
                                        frozen, complete=False)
        return report

    def run(self) -> dict[str, Any]:
        self.preflight()
        protocol = history_protocol(self, phase="prefix", reference_id=self.reference_id)
        prepare_history(self, protocol, write=False)
        if (self.output_dir / SEAL_NAME).exists():
            load_reference(self.output_dir, data_dir=self.config.data_dir, dataset=self.config.dataset,
                           persona_id=self.config.persona_id, reference_id=self.reference_id)
            return {"status": "reference_complete", "reference_task_count": 25, "model_call_count": 0}
        prepare_history(self, protocol, write=True)
        summary = super().run()
        if self.config.task_ids == PREFIX_TASK_IDS and summary.get("status") == "run_complete":
            seal_reference(self.output_dir, reference_id=self.reference_id)
            summary["reference_sealed"] = True
        return summary


class ReferenceHistoryRunner(AggregateLifelineRunner):
    """Run only target tasks; restore prefix memory without copying old scores."""

    def __init__(self, config: AggregateRunConfig, *, reference_dir: Path, reference_id: str, **kwargs: Any) -> None:
        if (not config.task_ids or config.task_ids != TARGET_TASK_IDS[:len(config.task_ids)]
                or config.recent_token_budget != 2048 or not config.defer_evaluation
                or config.evaluation_strategy != "2plus1" or not config.evaluator_secondary_model):
            raise ValueError("continuation must be an ordered Tasks 26--50 prefix with 2048+2048 memory and deferred judging")
        self.reference_dir = reference_dir
        self.reference_id = reference_id
        self.reference, self.reference_records = load_reference(
            reference_dir, data_dir=config.data_dir, dataset=config.dataset,
            persona_id=config.persona_id, reference_id=reference_id,
        )
        super().__init__(config, **kwargs)
        if self.role_settings["tested_agent"].max_output_tokens != 8192:
            raise ValueError("RQ1 tested-agent output cap must be 8192 tokens")
        source_config = _json(reference_dir / "run_config.json")
        if (source_config.get("embedding_model") != self.embedding_settings.model
                or source_config.get("embedding_dimensions") != self.embedding_settings.dimensions):
            raise ValueError("continuation embedding settings differ from the sealed reference")
        current = self._run_config_record(self._selected_tasks())
        if (source_config.get("common_prompt_sha256") != current.get("common_prompt_sha256")
                or source_config.get("evaluator_secondary_model") != config.evaluator_secondary_model
                or any((source_config.get("completion_settings") or {}).get(role)
                       != current["completion_settings"].get(role)
                       for role in ("user_simulator", "evaluator"))):
            raise ValueError("continuation simulator, judge, or prompt settings differ from the sealed reference")

    def _validate_dependency_closure(self, selected: list[tuple[str, str]]) -> None:
        super()._validate_dependency_closure(
            [(self.config.persona_id, task) for task in PREFIX_TASK_IDS] + selected)

    def _reconcile_memory_records(self, *, task_results: list[dict[str, Any]],
                                  memory_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        own, _ = super()._reconcile_memory_records(task_results=task_results, memory_records=memory_records)
        seeded = copy.deepcopy(self.reference_records["memory_records.jsonl"]) + own
        return seeded, seeded != memory_records

    def _reconcile_memory_embeddings(self, *, memory_records: list[dict[str, Any]],
                                     embedding_records: list[dict[str, Any]]) -> list[list[float] | None]:
        return super()._reconcile_memory_embeddings(
            memory_records=memory_records,
            embedding_records=copy.deepcopy(self.reference_records["memory_embeddings.jsonl"]) + embedding_records)

    def _write_jsonl(self, path: Path, values: list[dict[str, Any]]) -> None:
        if path.name in {"memory_records.jsonl", "memory_embeddings.jsonl"}:
            values = [row for row in values if self._memory_task_id(row) not in PREFIX_TASK_IDS]
        super()._write_jsonl(path, values)

    def preflight(self) -> dict[str, Any]:
        current_reference, _ = load_reference(
            self.reference_dir, data_dir=self.config.data_dir, dataset=self.config.dataset,
            persona_id=self.config.persona_id, reference_id=self.reference_id)
        if current_reference != self.reference:
            raise ValueError("sealed reference changed after runner initialization")
        report = super().preflight()
        report.update({"runner": "ReferenceHistoryRunner", "reference_id": self.reference_id,
                       "reference_model": self.reference["reference_model"],
                       "reference_task_count": 25, "scored_task_ids": list(self.config.task_ids)})
        if self.config.resume and (self.output_dir / "run_config.json").exists():
            frozen = _json(self.output_dir / "run_config.json")
            self._validate_resume_config(existing=frozen, current=self._run_config_record(self._selected_tasks()))
            _validate_completed_records(self.output_dir, self.config.persona_id, self.config.task_ids,
                                        frozen, complete=False)
        return report

    def run(self) -> dict[str, Any]:
        # Validate before the base runner can normalize or repair any artifact.
        self.preflight()
        protocol = history_protocol(self, phase="continue", reference_id=self.reference_id,
                                    reference=self.reference, reference_dir=self.reference_dir)
        prepare_history(self, protocol, write=False)
        prepare_history(self, protocol, write=True)
        summary = super().run()
        load_reference(self.reference_dir, data_dir=self.config.data_dir, dataset=self.config.dataset,
                       persona_id=self.config.persona_id, reference_id=self.reference_id)
        return summary

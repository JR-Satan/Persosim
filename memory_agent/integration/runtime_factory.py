from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from personsim_eval import paths as repo_paths
from personsim_eval.aggregate_runner import AggregateRunConfig
from personsim_eval.aggregate_runtime import load_aggregate_runtime
from personsim_eval.config import load_embedding_settings, load_role_settings
from personsim_eval.runtime_client import OpenAICompatibleClient
from personsim_eval.runtime_embedding import OpenAICompatibleEmbeddingClient
from personsim_eval.runtime_memory import EmbeddingTranscriptMemoryStore
from personsim_eval.safe_diagnostics import safe_error_message

logger = logging.getLogger(__name__)

from .bridge import DualWriteStore
from .qualification import (
    QUALIFICATION_FILTER_ID,
    qualified_task_ids_by_user,
    verify_qualified_population_manifest,
)
from .ledger import TaskLedger
from .native_runner import (
    NATIVE_OLDER_MEMORY_TOKEN_BUDGET,
    NATIVE_RECENT_MEMORY_TOKEN_BUDGET,
    NativeLifelineRunner,
    NativeScalingRunConfig,
    NativeScalingRunner,
)
from .pool_manager import PopulationPoolManager
from .registry import ADAPTER_VERSION, SYSTEM_RELEASES, create_adapter
from .scaling_preflight import validate_scaling_preflight


def build_task_metadata(data_dir: Path, persona_id: str) -> dict[str, dict[str, Any]]:
    bundle = load_aggregate_runtime(data_dir.resolve())
    tasks = sorted(
        (
            task
            for (user_id, _), task in bundle._runtime_tasks.items()
            if user_id == persona_id
        ),
        key=lambda task: int(task["task_index"]),
    )
    if not tasks:
        raise ValueError(f"runtime contains no tasks for {persona_id}")
    metadata: dict[str, dict[str, Any]] = {}
    for index, task in enumerate(tasks):
        task_id = str(task["task_key"]["task_id"])
        period_id = str(task["period_id"])
        next_period = (
            str(tasks[index + 1]["period_id"])
            if index + 1 < len(tasks)
            else None
        )
        metadata[task_id] = {
            "task_index": int(task["task_index"]),
            "period_id": period_id,
            "period_end": next_period != period_id,
        }
    return metadata


def _close_after_construction_failure(*resources: Any) -> None:
    """Attempt each owned close once without replacing the construction error."""
    for resource in resources:
        if resource is None:
            continue
        try:
            resource.close()
        except BaseException:
            # There is already an exception in flight. Cleanup must also
            # continue to the other resources if one close fails.
            pass


def open_population_pool(
    *,
    pool_manifest_path: Path,
    memory_system: str,
    target_user_id: str,
    api_key: str,
    base_url: str | None = None,
    require_user_count: int | None = 20,
    require_task_count: int | None = 50,
) -> tuple[PopulationPoolManager, tuple[str, ...], str]:
    qualified_manifest = verify_qualified_population_manifest(pool_manifest_path)
    manifest_path = Path(qualified_manifest["frozen_population_manifest"]["path"])
    from .freeze import verify_population_manifest

    manifest = verify_population_manifest(manifest_path)
    if manifest.get("memory_system") != memory_system:
        raise ValueError("Scaling pool belongs to another memory system")
    release = SYSTEM_RELEASES[memory_system]
    if manifest.get("adapter_version") != ADAPTER_VERSION:
        raise ValueError("Scaling pool was built by another adapter version")
    for field, expected in release.items():
        if manifest.get(field) != expected:
            raise ValueError(f"Scaling pool {field} differs from the active adapter")
    rows = manifest["users"]
    if require_user_count is not None and len(rows) != require_user_count:
        raise ValueError("Scaling pool does not contain the required user count")
    if require_task_count is not None and any(
        int(row["completed_task_count"]) != require_task_count for row in rows
    ):
        raise ValueError("Scaling pool contains an incomplete Lifelong shard")
    persona_ids = tuple(str(row["persona_id"]) for row in rows)
    if target_user_id not in persona_ids:
        raise ValueError("Scaling target is absent from the source Lifelong population")
    source_run_id = str(manifest["source_run_id"])
    # The caller supplies a qualified manifest; its native shards remain in
    # the separately frozen population pool referenced by that manifest.
    pool_root = manifest_path.resolve().parent
    eligible_task_ids = qualified_task_ids_by_user(qualified_manifest)
    candidate_user_ids = tuple(
        persona_id for persona_id in persona_ids if persona_id != target_user_id
    )
    shards = {}
    try:
        for persona_id in candidate_user_ids:
            shards[persona_id] = create_adapter(
                memory_system,
                store_dir=pool_root / "users" / persona_id / "native_store",
                persona_id=persona_id,
                run_id=source_run_id,
                setting="lifelong",
                api_key=api_key,
                read_only=True,
                **({"base_url": base_url} if base_url else {}),
            )
        return (
            PopulationPoolManager(
                memory_system=memory_system,
                shards=shards,
                eligible_task_ids_by_user=eligible_task_ids,
                eligibility_filter_id=QUALIFICATION_FILTER_ID,
            ),
            candidate_user_ids,
            source_run_id,
        )
    except BaseException:
        _close_after_construction_failure(*shards.values())
        raise


@dataclass
class ConditionResources:
    runner: NativeLifelineRunner
    native_adapter: Any
    peer_pool: PopulationPoolManager | None
    audit_dir: Path

    def _persist_native_audit(self, statistics: dict[str, Any]) -> None:
        interaction_path = self.runner.output_dir / "interaction_results.jsonl"
        retrieval_rows = []
        if interaction_path.is_file():
            for line in interaction_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                interaction = json.loads(line)
                for retrieval in interaction.get("native_retrievals_by_turn") or []:
                    retrieval_rows.append(
                        {
                            "schema_version": "personsim_native_retrieval_v1",
                            "run_id": self.runner.config.run_id,
                            "setting": getattr(self.runner.config, "setting", "lifelong"),
                            "memory_system": self.native_adapter.memory_system,
                            "task_key": interaction["task_key"],
                            **retrieval,
                        }
                    )
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        retrieval_path = self.audit_dir / "native_retrievals.jsonl"
        retrieval_path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n"
                for row in retrieval_rows
            ),
            encoding="utf-8",
        )
        (self.audit_dir / "memory_statistics.json").write_text(
            json.dumps(statistics, ensure_ascii=False, indent=2, sort_keys=True, default=str)
            + "\n",
            encoding="utf-8",
        )

    def _finish(self) -> list[BaseException]:
        errors: list[BaseException] = []
        try:
            statistics = self.native_adapter.checkpoint()
            self._persist_native_audit(statistics)
        except BaseException as error:
            errors.append(error)
        for resource in (self.native_adapter, self.peer_pool):
            if resource is None:
                continue
            try:
                resource.close()
            except BaseException as error:
                errors.append(error)
        return errors

    def run(self) -> dict[str, Any]:
        try:
            result = self.runner.run()
        except BaseException:
            # The run error is the primary failure. Checkpoint and every close
            # still get an attempt; their diagnostics must not expose bodies.
            for error in self._finish():
                logger.warning("Native finalization failed: %s", safe_error_message(error))
            raise
        errors = self._finish()
        if errors:
            for error in errors[1:]:
                logger.warning("Native finalization failed: %s", safe_error_message(error))
            raise errors[0]
        return result


def build_condition_resources(
    *,
    memory_system: str,
    setting: str,
    data_dir: Path,
    runtime_output_root: Path,
    native_store_dir: Path,
    audit_dir: Path,
    run_id: str,
    persona_id: str,
    task_ids: Sequence[str],
    api_key: str,
    pool_manifest_path: Path | None = None,
    scaling_preflight_path: Path | None = None,
    peer_k: int = 1,
    require_complete_pool: bool = True,
    live: bool = True,
    resume: bool = False,
    client: Any | None = None,
    embedding_client: Any | None = None,
    role_settings: dict[str, Any] | None = None,
    embedding_settings: Any | None = None,
    memory_base_url: str | None = None,
    evaluation_strategy: str = "single",
    secondary_evaluator_model: str | None = None,
    defer_evaluation: bool = False,
) -> ConditionResources:
    if setting not in {"lifelong", "scaling"}:
        raise ValueError("setting must be lifelong or scaling")
    if evaluation_strategy not in {"single", "2plus1"}:
        raise ValueError("evaluation_strategy must be single or 2plus1")
    if evaluation_strategy == "2plus1" and not secondary_evaluator_model:
        raise ValueError("2plus1 requires secondary_evaluator_model")
    if setting == "lifelong" and pool_manifest_path is not None:
        raise ValueError("Lifelong must not receive a Population Experience pool")
    if setting == "lifelong" and scaling_preflight_path is not None:
        raise ValueError("Lifelong must not receive a Scaling preflight")
    if setting == "scaling" and pool_manifest_path is None:
        raise ValueError("Scaling requires its same-system Lifelong pool manifest")
    if setting == "scaling" and peer_k == 2 and scaling_preflight_path is None:
        raise ValueError("native Scaling K=2 requires scaling_preflight_path")
    if scaling_preflight_path is not None and peer_k != 2:
        raise ValueError("a supplied native Scaling preflight requires peer_k=2")
    native_store_dir = native_store_dir.resolve()
    audit_dir = audit_dir.resolve()
    if not resume and (native_store_dir.exists() or audit_dir.exists()):
        raise FileExistsError(
            "a fresh condition requires absent native-store and audit directories"
        )
    if resume and (not native_store_dir.is_dir() or not audit_dir.is_dir()):
        raise FileNotFoundError(
            "resume requires existing native-store and audit directories"
        )

    # One private API configuration serves both the core runner and the native
    # memory systems: ``configs/llm/api.local.md`` (see personsim_eval.paths).
    config_dir = repo_paths.LLM_CONFIG_DIR
    # The caller (run_condition.py / api_routing) already resolved the routes,
    # including a simulator-specific relay.  Do not reload the config and lose
    # that override.
    # The caller already resolved routes and models; never reload and lose them.
    resolved_roles = role_settings if role_settings is not None else load_role_settings(config_dir)
    resolved_embedding = embedding_settings or load_embedding_settings(config_dir)
    # Native memory-update LLM calls use the same OpenAI-compatible gateway as
    # the relay key they are given (the tested-agent route); never a hardcoded
    # provider URL.
    memory_base_url = memory_base_url or getattr(
        resolved_roles.get("tested_agent"), "base_url", None
    )
    preflight_binding = None
    if scaling_preflight_path is not None:
        preflight_binding = validate_scaling_preflight(
            scaling_preflight_path=scaling_preflight_path,
            pool_manifest_path=pool_manifest_path,
            memory_system=memory_system,
            target_user_id=persona_id,
            peer_k=peer_k,
            role_settings=resolved_roles,
            embedding_settings=resolved_embedding,
            memory_base_url=memory_base_url,
            evaluation_strategy=evaluation_strategy,
            secondary_evaluator_model=secondary_evaluator_model,
        )
    # Metadata can fail before any native backend has been opened.
    task_metadata = build_task_metadata(data_dir, persona_id)
    transcript = EmbeddingTranscriptMemoryStore(
        client=embedding_client or OpenAICompatibleEmbeddingClient(),
        settings=resolved_embedding,
        token_budget=NATIVE_OLDER_MEMORY_TOKEN_BUDGET,
        recent_token_budget=NATIVE_RECENT_MEMORY_TOKEN_BUDGET,
    )
    pool: PopulationPoolManager | None = None
    adapter = create_adapter(
        memory_system,
        store_dir=native_store_dir,
        persona_id=persona_id,
        run_id=run_id,
        setting=setting,
        api_key=api_key,
        **({"base_url": memory_base_url} if memory_base_url else {}),
    )
    try:
        bridge = DualWriteStore(
            transcript_store=transcript,
            native_adapter=adapter,
            ledger=TaskLedger(audit_dir / "task_ledger.jsonl"),
            run_id=run_id,
            setting=setting,
            memory_system=memory_system,
            persona_id=persona_id,
            task_metadata=task_metadata,
            receipt_path=audit_dir / "native_write_receipts.jsonl",
            maintenance_path=audit_dir / "native_update_events.jsonl",
        )
        shared = {
            "data_dir": data_dir,
            "output_root": runtime_output_root,
            "run_id": run_id,
            "persona_id": persona_id,
            "task_ids": tuple(task_ids),
            "live": live,
            "resume": resume,
            "recent_token_budget": NATIVE_RECENT_MEMORY_TOKEN_BUDGET,
            "evaluation_strategy": evaluation_strategy,
            "defer_evaluation": defer_evaluation,
            "evaluator_secondary_model": (
                secondary_evaluator_model if evaluation_strategy == "2plus1" else None
            ),
        }
        runner_kwargs = {
            "client": client or OpenAICompatibleClient(seed=0),
            "role_settings": resolved_roles,
            "secondary_evaluator_settings": (
                replace(
                    resolved_roles["evaluator"],
                    model=str(secondary_evaluator_model),
                )
                if evaluation_strategy == "2plus1"
                else None
            ),
            "embedding_settings": resolved_embedding,
            "memory_store": bridge,
        }
        if setting == "lifelong":
            runner = NativeLifelineRunner(AggregateRunConfig(**shared), **runner_kwargs)
        else:
            pool, candidate_user_ids, source_run_id = open_population_pool(
                pool_manifest_path=pool_manifest_path,
                memory_system=memory_system,
                target_user_id=persona_id,
                api_key=api_key,
                base_url=memory_base_url,
                require_user_count=20 if require_complete_pool else None,
                require_task_count=50 if require_complete_pool else None,
            )
            if preflight_binding is not None and (
                candidate_user_ids != preflight_binding.candidate_user_ids
                or source_run_id != preflight_binding.source_run_id
            ):
                raise ValueError("opened Scaling pool differs from the validated K=2 preflight")
            config = NativeScalingRunConfig(
                **shared,
                condition_id=f"{memory_system}_scaling_{source_run_id}",
                candidate_user_ids=candidate_user_ids,
                peer_k=peer_k,
                scaling_preflight_schema_version=(
                    preflight_binding.schema_version if preflight_binding else None
                ),
                scaling_preflight_sha256=(
                    preflight_binding.sha256 if preflight_binding else None
                ),
            )
            runner = NativeScalingRunner(
                config,
                peer_pool=pool,
                validated_scaling_preflight=preflight_binding,
                **runner_kwargs,
            )
        return ConditionResources(
            runner=runner,
            native_adapter=adapter,
            peer_pool=pool,
            audit_dir=audit_dir,
        )
    except BaseException:
        _close_after_construction_failure(adapter, pool)
        raise

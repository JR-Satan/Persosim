from __future__ import annotations

import argparse
import hashlib
import json
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


try:  # run as `python scripts/<name>.py` or imported as `scripts.<name>`
    import _bootstrap  # noqa: F401  (adds src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401
from personsim_eval.paths import (  # noqa: E402
    API_CONFIG_PATH,
    DATA_DIR,
    OUTPUT_ROOT,
    configure_tokenizer_cache,
)

configure_tokenizer_cache()

from personsim_eval.config import parse_markdown_api_config, resolve_api_credentials  # noqa: E402
from personsim_eval.offline import (  # noqa: E402
    OfflineChatClient,
    OfflineEmbeddingClient,
    offline_embedding_settings,
)
from personsim_eval.models import EmbeddingSettings, RoleSettings  # noqa: E402
from personsim_eval.runtime_client import OpenAICompatibleClient  # noqa: E402
from personsim_eval.runtime_embedding import OpenAICompatibleEmbeddingClient  # noqa: E402
from personsim_eval.shared_slots import SharedSlotPool  # noqa: E402
from personsim_eval.runtime_prompts import scaling_peer_policy_for_filter  # noqa: E402
from personsim_eval.scaling_campaign import (  # noqa: E402
    SCALING_RUN_CONTRACT_FIELDS,
    write_scaling_checkpoint,
    write_scaling_results,
)
from personsim_eval.scaling_runtime import (  # noqa: E402
    SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    SCALING_PEER_RETRIEVAL_SCOPE,
    ScalingLifelineRunner,
    ScalingPeerMemoryIndex,
    ScalingRunConfig,
)
from personsim_eval.scaling_workspace import audit_scaling_workspace  # noqa: E402


DEFAULT_ROOT = OUTPUT_ROOT / "scaling"
TASK_IDS = tuple(f"task_{index:03d}" for index in range(1, 51))


def _resolve_formal_routes(config: dict[str, dict[str, str]]) -> tuple[dict, dict, list[str], str, str]:
    """Resolve the same explicit-file environment bindings as Lifelong."""
    def route(values):
        return resolve_api_credentials(values, api_key_envs=(), base_url_envs=())
    key, url = route(config.get("evaluator" if "evaluator" in config else "deepseek") or {})
    if not key or not url:
        raise RuntimeError("[evaluator] configuration is incomplete")
    pool = dict(config.get("chatanywhere_pool") or {})
    if "tested_agent" in config:
        tested_key, pool_url = route(config["tested_agent"])
        keys = [tested_key]
    else:
        _, pool_url = route(pool)
        keys = [route({
            "api_key": pool.get(f"key_{index:02d}"),
            "api_key_env": pool.get(f"key_{index:02d}_env"),
        })[0] for index in range(1, 6)]
    if not pool_url or any(not item for item in keys):
        raise RuntimeError("[tested_agent] configuration is incomplete")
    simulator_key, simulator_url = route(config.get("user_simulator") or {})
    if "user_simulator" in config and (not simulator_key or not simulator_url):
        raise RuntimeError("[user_simulator] configuration is incomplete")
    embedding_key, embedding_url = route(config.get("embedding") or {})
    if "embedding" in config and (not embedding_key or not embedding_url):
        raise RuntimeError("[embedding] configuration is incomplete")
    return ({"api_key": key, "base_url": url}, {"base_url": pool_url,
            "simulator_api_key": simulator_key, "simulator_base_url": simulator_url},
            keys, embedding_key or keys[0], embedding_url or pool_url)


class RoleSemaphoreClient:
    def __init__(
        self,
        *,
        seed: int,
        pro_semaphore: threading.BoundedSemaphore,
        evaluator_model: str = "deepseek-v4-pro",
        simulator_semaphore: threading.BoundedSemaphore | None = None,
    ) -> None:
        self.client = OpenAICompatibleClient(seed=seed)
        self.pro_semaphore = pro_semaphore
        self.evaluator_model = evaluator_model
        self.simulator_semaphore = simulator_semaphore

    @property
    def calls(self) -> int:
        return self.client.calls

    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        # Judge and simulator traffic have independent concurrency limits.
        if role == "evaluator":
            with self.pro_semaphore:
                return self.client.complete(role, messages, settings, metadata)
        if role == "user_simulator" and self.simulator_semaphore is not None:
            with self.simulator_semaphore:
                return self.client.complete(role, messages, settings, metadata)
        return self.client.complete(role, messages, settings, metadata)


def _user_simulator_role_settings(
    *,
    model: str,
    relay_api_key: str,
    relay_base_url: str,
    deepseek_api_key: str,
    deepseek_base_url: str,
    simulator_api_key: str | None = None,
    simulator_base_url: str | None = None,
) -> RoleSettings:
    routes = {
        "gpt-4o-mini": (relay_api_key, relay_base_url),
        "deepseek-v4-pro": (deepseek_api_key, deepseek_base_url),
        "dashscope.deepseek-v4.1-flash-1017": (
            deepseek_api_key,
            deepseek_base_url,
        ),
    }
    if model not in routes:
        raise ValueError(f"unsupported user simulator model: {model}")
    api_key, base_url = routes[model]
    return RoleSettings(
        role="user_simulator",
        model=model,
        temperature=0.0,
        max_output_tokens=2048,
        timeout_seconds=90,
        max_retries=1,
        api_key=simulator_api_key or api_key,
        base_url=simulator_base_url or base_url,
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stage.replace(path)


def _append_jsonl(path: Path, value: dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def _file_sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _select_checkpoint_work_items(
    *,
    work_items: list[tuple[dict[str, Any], str]],
    checkpoint_policy: dict[str, Any],
    completed_task_count: int,
    continue_after_checkpoint: bool,
) -> tuple[list[tuple[dict[str, Any], str]], bool]:
    target = int(checkpoint_policy.get("first_pause_after_task_runs") or 0)
    if continue_after_checkpoint or target <= 0:
        return work_items, False
    if completed_task_count >= target:
        return [], True
    pilot_keys = {
        (str(row["condition_id"]), str(row["persona_id"]))
        for row in checkpoint_policy.get("pilot_lifelines") or []
    }
    selected = [
        item
        for item in work_items
        if (str(item[0]["condition_id"]), item[1]) in pilot_keys
    ]
    if not selected:
        raise ValueError("checkpoint pilot has no pending lifelines before its target")
    return selected, True


def _workspace_completed_task_count(root: Path, preflight: dict[str, Any]) -> int:
    # Count interactions, not judgments: run and post-hoc are independent.
    return sum(
        _line_count(
            root
            / "conditions"
            / str(condition["condition_id"])
            / str(persona_id)
            / "interaction_results.jsonl"
        )
        for condition in preflight["conditions"]
        for persona_id in preflight["selected_target_persona_ids"]
    )


def _validate_guarded_workspace(
    *,
    root: Path,
    manifest: dict[str, Any],
    preflight: dict[str, Any],
    peer_index: Any,
) -> None:
    if manifest.get("schema_version") != "personsim_scaling_workspace_manifest_v3":
        raise ValueError("guarded Scaling requires workspace manifest v3")
    if preflight.get("schema_version") != "personsim_scaling_k_preflight_v3":
        raise ValueError("guarded Scaling requires preflight v3")
    policy = preflight.get("peer_memory_authority") or {}
    source_policy = dict(preflight.get("source_memory_bank") or {})
    source_policy.setdefault(
        "peer_memory_eligibility_filter",
        str(peer_index.metadata.get("peer_memory_eligibility_filter") or "interaction_success_and_evaluator_pass_true_v1"),
    )
    expected_peer_policy = scaling_peer_policy_for_filter(
        str(source_policy.get("peer_memory_eligibility_filter") or "")
    )
    if {
        manifest.get("peer_memory_policy_id"),
        policy.get("policy_id"),
    } != {expected_peer_policy["policy_id"]}:
        raise ValueError("guarded Scaling peer-memory policy mismatch")
    if {
        manifest.get("peer_memory_prompt_sha256"),
        policy.get("tested_agent_prompt_sha256"),
    } != {expected_peer_policy["prompt_sha256"]}:
        raise ValueError("guarded Scaling tested-agent prompt hash mismatch")
    retrieval_policy = preflight.get("peer_retrieval_policy") or {}
    manifest_retrieval_policy = manifest.get("peer_retrieval_policy") or {}
    if {
        retrieval_policy.get("scope"),
        manifest_retrieval_policy.get("scope"),
    } != {SCALING_PEER_RETRIEVAL_SCOPE}:
        raise ValueError("guarded Scaling peer retrieval scope mismatch")
    if {
        retrieval_policy.get("schedule_id"),
        manifest_retrieval_policy.get("schedule_id"),
    } != {SCALING_PEER_RETRIEVAL_SCHEDULE_ID}:
        raise ValueError("guarded Scaling peer retrieval schedule mismatch")
    if manifest.get("target_persona_ids") != preflight.get(
        "selected_target_persona_ids"
    ):
        raise ValueError("workspace and preflight target inventories differ")
    if manifest.get("execution_models") != preflight.get("execution_models"):
        raise ValueError("workspace and preflight execution models differ")
    manifest_conditions = [
        (
            row.get("condition_id"),
            row.get("candidate_mode"),
            row.get("peer_k"),
        )
        for row in manifest.get("conditions") or []
    ]
    preflight_conditions = [
        (
            row.get("condition_id"),
            row.get("candidate_mode"),
            row.get("peer_k"),
        )
        for row in preflight.get("conditions") or []
    ]
    if manifest_conditions != preflight_conditions:
        raise ValueError("workspace and preflight condition inventories differ")
    source_path = root / "source_memory" / "memory_index.sqlite3"
    expected_source_hash = next(
        (
            row.get("sha256")
            for row in (manifest.get("source_memory") or {}).get("inventory") or []
            if row.get("name") == "memory_index.sqlite3"
        ),
        None,
    )
    if not source_path.is_file() or _file_sha256(source_path) != expected_source_hash:
        raise ValueError("guarded Scaling source memory hash mismatch")
    actual_filter = str(peer_index.metadata.get("peer_memory_eligibility_filter") or "")
    if (
        actual_filter != source_policy.get("peer_memory_eligibility_filter")
        or actual_filter not in {
            "evaluator_pass_true_only_v1",
            "interaction_success_and_evaluator_pass_true_v1",
            "none_all_frozen_records",
        }
        or peer_index.metadata.get("record_count") != len(peer_index.records)
        or len(peer_index.records) != source_policy.get("record_count")
        or peer_index.embedding_dimensions
        # Older preflights predate this field; they were all formal 1,536-dim banks.
        != source_policy.get("embedding_dimensions", 1536)
    ):
        raise ValueError("guarded Scaling peer index differs from the declared source filter or inventory")


def _expected_run_contract(
    preflight: dict[str, Any], condition: dict[str, Any], persona_id: str,
) -> dict[str, Any]:
    source_policy = preflight.get("source_memory_bank") or {}
    filter_id = str(
        source_policy.get("peer_memory_eligibility_filter")
        or source_policy.get("peer_source_record_filter")
        or "interaction_success_and_evaluator_pass_true_v1"
    )
    peer_policy = scaling_peer_policy_for_filter(filter_id)
    target = next(
        row for row in preflight.get("targets") or []
        if str(row.get("persona_id") or "") == persona_id
    )
    candidates = target["candidate_persona_ids"][condition["candidate_mode"]]
    return {
        **condition,
        "candidate_persona_ids": list(candidates),
        "source_memory_sha256": source_policy.get("sqlite_sha256"),
        "peer_source_record_filter": filter_id,
        "peer_memory_policy_id": peer_policy["policy_id"],
        "peer_memory_prompt_sha256": peer_policy["prompt_sha256"],
        "peer_retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
        "peer_retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    }


def _complete(
    persona_dir: Path,
    task_limit: int = 50,
    expected: dict[str, Any] | None = None,
) -> bool:
    summary_path = persona_dir / "summary.json"
    run_config_path = persona_dir / "run_config.json"
    if not summary_path.is_file() or not run_config_path.is_file():
        return False
    summary = _read_json(summary_path)
    run_config = _read_json(run_config_path)
    # Scaling runs with deferred evaluation: the run phase is complete without
    # evaluation_results/task_results.  Post-hoc is a separate command.
    peer_policy = scaling_peer_policy_for_filter(
        str(run_config.get("peer_source_record_filter") or "interaction_success_and_evaluator_pass_true_v1")
    )
    expected_matches = expected is None or (
        all(run_config.get(field) == expected.get(field) for field in SCALING_RUN_CONTRACT_FIELDS)
        and all(summary.get(field) == expected.get(field) for field in (
            "condition_id", "candidate_mode", "peer_k", "peer_memory_policy_id",
            "peer_retrieval_scope", "peer_retrieval_schedule_id",
        ))
    )
    return (
        expected_matches
        and summary.get("status") in {"complete", "run_complete"}
        and summary.get("completed_task_count") == task_limit
        and _line_count(persona_dir / "interaction_results.jsonl") == task_limit
        and _line_count(persona_dir / "evaluation_inputs.jsonl") == task_limit
        and _line_count(persona_dir / "memory_records.jsonl") == task_limit
        and _line_count(persona_dir / "memory_embeddings.jsonl") == task_limit
        and _line_count(persona_dir / "peer_retrievals.jsonl") == task_limit
        and run_config.get("peer_memory_policy_id")
        == peer_policy["policy_id"]
        and run_config.get("peer_memory_prompt_sha256")
        == peer_policy["prompt_sha256"]
        and run_config.get("peer_retrieval_scope") == SCALING_PEER_RETRIEVAL_SCOPE
        and run_config.get("peer_retrieval_schedule_id")
        == SCALING_PEER_RETRIEVAL_SCHEDULE_ID
    )


def _run_with_retries(
    run_attempt: Callable[[int], dict[str, Any]],
    *,
    max_attempts: int,
    retry_cooldown_seconds: float,
    on_retry: Callable[[dict[str, Any]], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if retry_cooldown_seconds < 0:
        raise ValueError("retry_cooldown_seconds cannot be negative")
    total_chat_calls = 0
    total_embedding_calls = 0
    attempt_errors: list[dict[str, Any]] = []
    last_row: dict[str, Any] = {"success": False}
    for attempt in range(1, max_attempts + 1):
        last_row = run_attempt(attempt)
        total_chat_calls += int(last_row.get("chat_calls") or 0)
        total_embedding_calls += int(last_row.get("embedding_calls") or 0)
        if last_row.get("success") is True:
            break
        error = {
            "attempt": attempt,
            "error_type": last_row.get("error_type"),
            "error_message": last_row.get("error_message"),
        }
        attempt_errors.append(error)
        if attempt == max_attempts or last_row.get("retryable") is False:
            break
        if on_retry is not None:
            on_retry(error)
        sleep(retry_cooldown_seconds)
    return {
        **last_row,
        "attempt_count": attempt,
        "attempt_errors": attempt_errors,
        "chat_calls": total_chat_calls,
        "embedding_calls": total_embedding_calls,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen DeepSeek Scaling K campaign")
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--concurrency", type=int, default=5, choices=tuple(range(1, 21)))
    parser.add_argument(
        "--task-limit",
        type=int,
        default=50,
        help="Canary-only task horizon; formal runs must use 50.",
    )
    parser.add_argument(
        "--shared-slot-dir",
        type=Path,
        default=None,
        help="Cross-process slot directory shared with the native scheduler",
    )
    parser.add_argument("--shared-slots", type=int, default=5)
    parser.add_argument("--pro-concurrency", type=int, default=20)
    parser.add_argument(
        "--simulator-concurrency",
        type=int,
        default=5,
        help="Maximum concurrent user-simulator requests.",
    )
    parser.add_argument("--max-attempts", type=int, default=8)
    parser.add_argument("--retry-cooldown", type=float, default=20.0)
    parser.add_argument(
        "--user-simulator-model",
        default="gpt-4o-mini",
        choices=(
            "gpt-4o-mini",
            "deepseek-v4-pro",
            "dashscope.deepseek-v4.1-flash-1017",
        ),
    )
    parser.add_argument(
        "--api-config",
        type=Path,
        default=None,
        help="Private API configuration; must match the Lifelong model's gateway.",
    )
    parser.add_argument("--recent-token-budget", type=int, default=None,
                        help="Independent recent allowance; older keeps 2048 tokens; new workspaces only.")
    parser.add_argument("--tested-agent-max-output-tokens", type=int, default=4096)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--run-only",
        action="store_true",
        help="Stop after interactions; post-hoc is a separate command.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Run with deterministic offline backends (no provider calls). Only a "
            "workspace whose preflight was frozen with --offline is accepted."
        ),
    )
    parser.add_argument(
        "--continue-after-checkpoint",
        action="store_true",
        help="continue the remaining campaign after the frozen 200-task review",
    )
    args = parser.parse_args(argv)
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")
    if args.retry_cooldown < 0:
        parser.error("--retry-cooldown cannot be negative")
    if args.pro_concurrency < 1:
        parser.error("--pro-concurrency must be at least 1")
    if args.recent_token_budget is not None and args.recent_token_budget < 1:
        parser.error("--recent-token-budget must be positive")
    if args.tested_agent_max_output_tokens < 1:
        parser.error("--tested-agent-max-output-tokens must be positive")
    root = args.experiment_root.resolve()
    manifest_path = root / "workspace_manifest.json"
    manifest = _read_json(manifest_path)
    preflight = _read_json(root / "config" / "scaling_preflight.json")
    execution = preflight.get("naiverag_execution") or {}
    if execution or args.recent_token_budget is not None:
        from personsim_eval.fair_memory_protocol import COMMON_TESTED_AGENT_PROMPT_SHA256
        if execution != {
            "recent_memory_token_budget": args.recent_token_budget,
            "older_memory_token_budget": 2048,
            "tested_agent_max_output_tokens": args.tested_agent_max_output_tokens,
            "common_prompt_sha256": COMMON_TESTED_AGENT_PROMPT_SHA256,
        }:
            raise ValueError("NaiveRAG execution differs from frozen source protocol; use a new workspace")
    frozen_execution = manifest.get("naiverag_execution")
    if frozen_execution is not None and frozen_execution != execution:
        raise ValueError("NaiveRAG workspace execution drift")
    peer_index = ScalingPeerMemoryIndex.from_sqlite(
        root / "source_memory" / "memory_index.sqlite3"
    )
    _validate_guarded_workspace(
        root=root,
        manifest=manifest,
        preflight=preflight,
        peer_index=peer_index,
    )
    expected_user_simulator = str(
        (manifest.get("execution_models") or {}).get("user_simulator") or ""
    )
    if args.user_simulator_model != expected_user_simulator:
        raise ValueError(
            "guarded Scaling User Simulator differs from the frozen workspace model"
        )
    if args.preflight_only:
        audit = audit_scaling_workspace(experiment_root=root)
        result = {
            **audit,
            "peer_memory_record_count": len(peer_index.records),
            "peer_embedding_dimensions": peer_index.embedding_dimensions,
            "planned_user_lifeline_runs": manifest["planned_user_lifeline_runs"],
            "planned_task_runs": manifest["planned_task_runs"],
        }
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if audit["status"] == "ready_for_user_review" else 1
    if bool(preflight.get("offline")) != args.offline:
        raise ValueError(
            "--offline must match the workspace: offline workspaces run only offline, "
            "formal workspaces run only with provider credentials"
        )
    if args.offline:
        deepseek = {"api_key": "offline", "base_url": "offline://evaluator"}
        pool = {"base_url": "offline://relay"}
        pool_keys = ["offline"] * 5
    else:
        config = parse_markdown_api_config(
            (args.api_config or API_CONFIG_PATH).resolve()
        )
        deepseek, pool, pool_keys, embedding_key, embedding_url = _resolve_formal_routes(config)

    task_ids = tuple(
        f"task_{index:03d}" for index in range(1, args.task_limit + 1)
    )
    if args.task_limit != 50:
        # The canary creates a separate workspace; a reduced horizon must not
        # leak into a formal 50-task workspace.
        print(
            json.dumps(
                {"canary_task_limit": args.task_limit, "expected_tasks": 50},
                sort_keys=True,
            )
        )
    target_config = {
        str(row["persona_id"]): row for row in preflight["targets"]
    }
    work_items = []
    for condition in preflight["conditions"]:
        for persona_id in preflight["selected_target_persona_ids"]:
            persona_dir = root / "conditions" / condition["condition_id"] / persona_id
            frozen = persona_dir / "run_config.json"
            if frozen.is_file():
                old_config = _read_json(frozen)
                if old_config.get("recent_memory_token_budget") != args.recent_token_budget:
                    raise ValueError("recent-token-budget differs from frozen run; use a new workspace")
                if execution or args.tested_agent_max_output_tokens != 4096:
                    cap = ((old_config.get("completion_settings") or {}).get("tested_agent") or {}).get("max_output_tokens")
                    if cap != args.tested_agent_max_output_tokens:
                        raise ValueError("tested-agent completion cap differs from frozen run")
            expected_contract = _expected_run_contract(preflight, condition, str(persona_id))
            if not _complete(persona_dir, args.task_limit, expected=expected_contract):
                work_items.append((condition, str(persona_id)))
    if not work_items:
        if args.run_only:
            manifest["status"] = "run_complete"
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            _write_json(manifest_path, manifest)
            print(json.dumps({"status": "run_complete"}, indent=2, sort_keys=True))
            return 0
        overview = write_scaling_results(experiment_root=root)
        manifest["status"] = "complete"
        manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(manifest_path, manifest)
        print(json.dumps(overview, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    completed_before = _workspace_completed_task_count(root, preflight)
    work_items, pause_after_batch = _select_checkpoint_work_items(
        work_items=work_items,
        checkpoint_policy=preflight.get("checkpoint_policy") or {},
        completed_task_count=completed_before,
        continue_after_checkpoint=args.continue_after_checkpoint,
    )
    if not work_items and pause_after_batch:
        report = write_scaling_checkpoint(
            experiment_root=root,
            expected_task_count=int(
                preflight["checkpoint_policy"]["first_pause_after_task_runs"]
            ),
        )
        manifest["status"] = "checkpoint_review_required"
        manifest["checkpoint"] = {
            "completed_task_count": report["completed_task_count"],
            "report": "aggregate/scaling_checkpoint_0200.json",
            "integrity_status": report["status"],
            "explicit_continue_required": True,
        }
        _write_json(manifest_path, manifest)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    prior_chat_calls = int(manifest.get("model_calls_made") or 0)
    prior_embedding_calls = int(manifest.get("embedding_calls_made") or 0)
    manifest["status"] = "running"
    if execution:
        manifest["naiverag_execution"] = execution
    manifest["active_user_simulator_model"] = args.user_simulator_model
    manifest["started_at"] = manifest.get("started_at") or datetime.now(timezone.utc).isoformat()
    _write_json(manifest_path, manifest)

    work: queue.Queue[tuple[dict[str, Any], str]] = queue.Queue()
    for item in work_items:
        work.put(item)
    results: queue.Queue[dict[str, Any]] = queue.Queue()
    event_path = root / "logs" / "campaign_events.jsonl"
    event_path.parent.mkdir(parents=True, exist_ok=True)
    event_lock = threading.Lock()
    pro_semaphore = threading.BoundedSemaphore(args.pro_concurrency)
    simulator_semaphore = threading.BoundedSemaphore(args.simulator_concurrency)
    source_hash = next(
        row["sha256"]
        for row in manifest["source_memory"]["inventory"]
        if row["name"] == "memory_index.sqlite3"
    )

    shared_slot_pool = (
        SharedSlotPool(args.shared_slot_dir, args.shared_slots)
        if args.shared_slot_dir is not None
        else None
    )

    def worker(slot: int) -> None:
        while True:
            try:
                condition, persona_id = work.get_nowait()
            except queue.Empty:
                return
            condition_id = str(condition["condition_id"])
            persona_dir = root / "conditions" / condition_id / persona_id
            lifeline_user_simulator_model = args.user_simulator_model
            started = time.perf_counter()
            _append_jsonl(
                event_path,
                {
                    "event": "lifeline_started",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "condition_id": condition_id,
                    "persona_id": persona_id,
                    "worker_slot": slot,
                    "user_simulator_model": lifeline_user_simulator_model,
                },
                event_lock,
            )
            candidate_ids = tuple(
                target_config[persona_id]["candidate_persona_ids"][
                    condition["candidate_mode"]
                ]
            )
            evaluation_strategy = str(
                preflight["execution_models"].get("evaluation_strategy", "single")
            )
            secondary_evaluator_model = str(
                preflight["execution_models"].get("secondary_evaluator")
                or "dashscope.kimi-k3.1-pro"
            )
            roles = {
                "user_simulator": _user_simulator_role_settings(
                    model=lifeline_user_simulator_model,
                    relay_api_key=pool_keys[slot % len(pool_keys)],
                    relay_base_url=str(pool["base_url"]),
                    deepseek_api_key=str(deepseek["api_key"]),
                    deepseek_base_url=str(deepseek["base_url"]),
                    simulator_api_key=pool.get("simulator_api_key"),
                    simulator_base_url=pool.get("simulator_base_url"),
                ),
                "tested_agent": RoleSettings(
                    role="tested_agent",
                    model=str(preflight["execution_models"]["tested_agent"]),
                    temperature=0.0,
                    max_output_tokens=args.tested_agent_max_output_tokens,
                    timeout_seconds=240,
                    max_retries=1,
                    api_key=pool_keys[slot % len(pool_keys)],
                    base_url=str(pool["base_url"]),
                ),
                "evaluator": RoleSettings(
                    role="evaluator",
                    model=str(
                        preflight["execution_models"]["evaluator"]
                    ),
                    temperature=0.0,
                    max_output_tokens=32768,
                    timeout_seconds=180,
                    max_retries=2,
                    response_format_json=True,
                    api_key=str(deepseek["api_key"]),
                    base_url=str(deepseek["base_url"]),
                ),
            }

            def run_attempt(attempt: int) -> dict[str, Any]:
                _append_jsonl(
                    event_path,
                    {
                        "event": "lifeline_attempt_started",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "condition_id": condition_id,
                        "persona_id": persona_id,
                        "worker_slot": slot,
                        "attempt": attempt,
                        "user_simulator_model": lifeline_user_simulator_model,
                    },
                    event_lock,
                )
                seed = 20260721 + preflight["selected_target_persona_ids"].index(persona_id)
                if args.offline:
                    llm_client = OfflineChatClient(seed=seed)
                    embedding_client = OfflineEmbeddingClient(
                        dimensions=peer_index.embedding_dimensions
                    )
                else:
                    llm_client = RoleSemaphoreClient(
                        seed=seed,
                        pro_semaphore=pro_semaphore,
                        evaluator_model=str(preflight["execution_models"]["evaluator"]),
                        simulator_semaphore=simulator_semaphore,
                    )
                    embedding_client = OpenAICompatibleEmbeddingClient()
                try:
                    summary = ScalingLifelineRunner(
                        ScalingRunConfig(
                            data_dir=DATA_DIR,
                            output_root=persona_dir.parent,
                            run_id=persona_id,
                            persona_id=persona_id,
                            task_ids=task_ids,
                            live=not args.offline,
                            resume=True,
                            evaluation_workers=1,
                            evaluation_strategy=evaluation_strategy,
                            evaluator_secondary_model=(
                                secondary_evaluator_model
                                if evaluation_strategy == "2plus1"
                                else None
                            ),
                            defer_evaluation=True,
                            recent_token_budget=args.recent_token_budget,
                            condition_id=condition_id,
                            candidate_mode=str(condition["candidate_mode"]),
                            peer_k=int(condition["peer_k"]),
                            candidate_persona_ids=candidate_ids,
                            source_memory_sha256=source_hash,
                        ),
                        peer_index=peer_index,
                        client=llm_client,
                        role_settings=roles,
                        secondary_evaluator_settings=(
                            replace(
                                roles["evaluator"],
                                model=secondary_evaluator_model,
                            )
                            if evaluation_strategy == "2plus1"
                            else None
                        ),
                        embedding_client=embedding_client,
                        embedding_settings=(
                            offline_embedding_settings(
                                dimensions=peer_index.embedding_dimensions
                            )
                            if args.offline
                            else EmbeddingSettings(
                                model="text-embedding-3-small",
                                timeout_seconds=90,
                                max_retries=1,
                                api_key=embedding_key,
                                base_url=embedding_url,
                            )
                        ),
                    ).run()
                    success = (
                        summary.get("status") in {"complete", "run_complete"}
                        and summary.get("completed_task_count") == args.task_limit
                        and summary.get("degraded_task_count") == 0
                    )
                    attempt_row = {
                        "success": success,
                        "summary": summary,
                    }
                    if not success:
                        attempt_row.update(
                            {
                                "retryable": True,
                                "error_type": "IncompleteLifelineError",
                                "error_message": (
                                    "runner returned without 50 complete interactions"
                                ),
                            }
                        )
                except Exception as error:
                    error_type = type(error).__name__
                    message = str(error)
                    retryable = (
                        error_type
                        in {
                            "APIConnectionError",
                            "APITimeoutError",
                            "RateLimitError",
                            "InternalServerError",
                        }
                        or "retry pending" in message.casefold()
                        # Relay providers can occasionally return an empty completion.
                        # It is a transport-quality failure, not a deterministic
                        # protocol violation; resume safely from persisted task state.
                        or (
                            error_type == "ValueError"
                            and "tested agent returned an empty answer"
                            in message.casefold()
                        )
                    )
                    attempt_row = {
                        "success": False,
                        "retryable": retryable,
                        "error_type": error_type,
                        "error_message": message[:500],
                    }
                return {
                    **attempt_row,
                    "chat_calls": llm_client.calls,
                    "embedding_calls": embedding_client.calls,
                }

            def record_retry(error: dict[str, Any]) -> None:
                _append_jsonl(
                    event_path,
                    {
                        "event": "lifeline_retry_pending",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "condition_id": condition_id,
                        "persona_id": persona_id,
                        "worker_slot": slot,
                        "user_simulator_model": lifeline_user_simulator_model,
                        **error,
                    },
                    event_lock,
                )

            row = _run_with_retries(
                run_attempt,
                max_attempts=args.max_attempts,
                retry_cooldown_seconds=args.retry_cooldown,
                on_retry=record_retry,
            )
            row.update(
                {
                    "condition_id": condition_id,
                    "persona_id": persona_id,
                    "elapsed_seconds": round(time.perf_counter() - started, 4),
                    "worker_slot": slot,
                    "user_simulator_model": lifeline_user_simulator_model,
                }
            )
            results.put(row)
            work.task_done()

    def worker_with_shared_slot(slot: int) -> None:
        # Hold one shared permit per worker.  A worker that cannot acquire
        # immediately waits; exiting here would make scaling look started but
        # silently skip its queued lifelines.
        handle = None
        if shared_slot_pool is not None:
            handle = shared_slot_pool.acquire(wait_seconds=float("inf"))
        try:
            worker(slot)
        finally:
            if shared_slot_pool is not None:
                shared_slot_pool.release(handle)

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(worker_with_shared_slot, slot)
            for slot in range(args.concurrency)
        ]
        completed_rows = []
        while len(completed_rows) < len(work_items):
            row = results.get()
            completed_rows.append(row)
            _append_jsonl(
                event_path,
                {
                    "event": "lifeline_finished",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    **{key: value for key, value in row.items() if key != "summary"},
                },
                event_lock,
            )
            print(
                json.dumps(
                    {
                        "condition_id": row["condition_id"],
                        "persona_id": row["persona_id"],
                        "success": row["success"],
                        "elapsed_seconds": row["elapsed_seconds"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        for future in futures:
            future.result()

    failures = [row for row in completed_rows if row["success"] is not True]
    if failures:
        manifest["status"] = "recovery_required"
        manifest["blocking_runs"] = [
            {
                "condition_id": row["condition_id"],
                "persona_id": row["persona_id"],
                "error_type": row.get("error_type"),
                "error_message": row.get("error_message"),
            }
            for row in failures
        ]
        _write_json(manifest_path, manifest)
        raise RuntimeError(f"{len(failures)} Scaling lifelines require recovery")

    if pause_after_batch:
        checkpoint_target = int(
            preflight["checkpoint_policy"]["first_pause_after_task_runs"]
        )
        report = write_scaling_checkpoint(
            experiment_root=root,
            expected_task_count=checkpoint_target,
        )
        manifest["status"] = "checkpoint_review_required"
        manifest["checkpoint"] = {
            "completed_task_count": report["completed_task_count"],
            "completed_lifeline_count": report["completed_lifeline_count"],
            "report": "aggregate/scaling_checkpoint_0200.json",
            "integrity_status": report["status"],
            "explicit_continue_required": True,
        }
        manifest["model_calls_made"] = prior_chat_calls + sum(
            row["chat_calls"] for row in completed_rows
        )
        manifest["embedding_calls_made"] = prior_embedding_calls + sum(
            row["embedding_calls"] for row in completed_rows
        )
        _write_json(manifest_path, manifest)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    for condition in preflight["conditions"]:
        condition_manifest_path = (
            root / "conditions" / condition["condition_id"] / "condition_manifest.json"
        )
        condition_manifest = _read_json(condition_manifest_path)
        condition_manifest["status"] = "complete"
        condition_manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(condition_manifest_path, condition_manifest)
    if args.run_only:
        manifest["status"] = "run_complete"
        manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        manifest["model_calls_made"] = prior_chat_calls + sum(
            row["chat_calls"] for row in completed_rows
        )
        manifest["embedding_calls_made"] = prior_embedding_calls + sum(
            row["embedding_calls"] for row in completed_rows
        )
        _write_json(manifest_path, manifest)
        print(json.dumps({"status": "run_complete"}, indent=2, sort_keys=True))
        return 0
    overview = write_scaling_results(experiment_root=root)
    manifest["status"] = "complete"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest["model_calls_made"] = prior_chat_calls + sum(
        row["chat_calls"] for row in completed_rows
    )
    manifest["embedding_calls_made"] = prior_embedding_calls + sum(
        row["embedding_calls"] for row in completed_rows
    )
    manifest["call_accounting_scope"] = (
        "successful final campaign invocation only; interrupted attempts are preserved in logs "
        "but cannot be counted exactly"
    )
    manifest.pop("blocking_runs", None)
    manifest.pop("checkpoint", None)
    _write_json(manifest_path, manifest)
    print(json.dumps(overview, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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

from personsim_eval.aggregate_runner import (  # noqa: E402
    AggregateLifelineRunner,
    AggregateRunConfig,
)
from personsim_eval.fair_memory_protocol import (  # noqa: E402
    LONG_TERM_MEMORY_TOKEN_BUDGET,
    MEMORY_PROTOCOL_ID,
)
from personsim_eval.aggregate_runtime import (  # noqa: E402
    DATASET_SIZES,
    DEFAULT_DATASET,
    load_aggregate_runtime,
)
from personsim_eval.config import (  # noqa: E402
    parse_markdown_api_config,
    resolve_api_credentials,
)
from personsim_eval.models import EmbeddingSettings, RoleSettings  # noqa: E402
from personsim_eval.shared_slots import SharedSlotPool  # noqa: E402
from personsim_eval.phase1_campaign import (  # noqa: E402
    PHASE1_MODELS,
    PAPER_MODELS,
    campaign_profile,
    build_model_artifacts,
    file_sha256,
    persona_run_complete,
)
from personsim_eval.runtime_client import OpenAICompatibleClient  # noqa: E402
from personsim_eval.safe_diagnostics import safe_error_message  # noqa: E402
from personsim_eval.runtime_embedding import (  # noqa: E402
    OpenAICompatibleEmbeddingClient,
)
from personsim_eval.offline import (  # noqa: E402
    OfflineChatClient,
    OfflineEmbeddingClient,
    offline_embedding_settings,
)


TASK_IDS = tuple(f"task_{index:03d}" for index in range(1, 51))
PERSONA_CONCURRENCY = 5
PERSONA_MAX_ATTEMPTS_DEFAULT = 3


def _resolve_campaign_routes(config: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Read role credentials, retaining compatibility with older private files."""
    def route(section: str) -> tuple[str | None, str | None]:
        return resolve_api_credentials(
            config.get(section) or {}, api_key_envs=(), base_url_envs=()
        )

    evaluator_key, evaluator_url = route("evaluator" if "evaluator" in config else "deepseek")
    if not evaluator_key or not evaluator_url:
        raise RuntimeError("[evaluator] configuration is incomplete")
    if "tested_agent" in config:
        tested_key, tested_url = route("tested_agent")
        tested_keys = [tested_key]
    else:
        pool = config.get("chatanywhere_pool") or {}
        _, tested_url = route("chatanywhere_pool")
        tested_keys = [resolve_api_credentials({
            "api_key": pool.get(f"key_{index:02d}"),
            "api_key_env": pool.get(f"key_{index:02d}_env"),
        }, api_key_envs=(), base_url_envs=())[0] for index in range(1, 6)]
    if not tested_url or any(not key for key in tested_keys):
        raise RuntimeError("[tested_agent] configuration is incomplete")
    simulator_key, simulator_url = route("user_simulator")
    if "user_simulator" in config and (not simulator_key or not simulator_url):
        raise RuntimeError("[user_simulator] configuration is incomplete")
    embedding_key, embedding_url = route("embedding")
    if "embedding" in config and (not embedding_key or not embedding_url):
        raise RuntimeError("[embedding] configuration is incomplete")
    embedding = config.get("embedding") or {}
    return {
        "pool_keys": tested_keys,
        "pool_url": tested_url,
        "deepseek_key": evaluator_key,
        "deepseek_url": evaluator_url,
        "simulator_api_key": simulator_key,
        "simulator_base_url": simulator_url,
        "embedding_settings": EmbeddingSettings(
            model=str(embedding.get("model") or "text-embedding-3-small"),
            timeout_seconds=int(embedding.get("timeout_seconds") or 90),
            max_retries=int(embedding.get("max_retries") or 4),
            api_key=embedding_key or tested_keys[0],
            base_url=embedding_url or tested_url,
        ),
    }


class RoleSemaphoreClient:
    """Bound per-role concurrency across all model conditions.

    Separate semaphores keep judge and simulator traffic within their
    configured concurrency limits.
    """

    def __init__(
        self,
        *,
        seed: int,
        pro_semaphore: threading.BoundedSemaphore,
        evaluator_model: str = "dashscope.deepseek-v4.1-flash-1017",
        simulator_semaphore: threading.BoundedSemaphore | None = None,
    ) -> None:
        self._client = OpenAICompatibleClient(seed=seed)
        self._pro_semaphore = pro_semaphore
        self._evaluator_model = evaluator_model
        self._simulator_semaphore = simulator_semaphore

    @property
    def calls(self) -> int:
        return self._client.calls

    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        if role == "evaluator":
            with self._pro_semaphore:
                return self._client.complete(role, messages, settings, metadata)
        if role == "user_simulator" and self._simulator_semaphore is not None:
            with self._simulator_semaphore:
                return self._client.complete(role, messages, settings, metadata)
        return self._client.complete(role, messages, settings, metadata)


# Bound once in main() from --dataset; every persona worker reads the same pair.
ACTIVE_DATASET = DEFAULT_DATASET
# Bound once in main() from --offline.  Offline runs use the deterministic
# backends in personsim_eval.offline and never contact a provider.
OFFLINE = False
OFFLINE_CREDENTIAL = "offline-no-credential"
ACTIVE_EMBEDDING_SETTINGS: EmbeddingSettings | None = None


def _chat_client(
    *,
    seed: int,
    pro_semaphore: threading.BoundedSemaphore,
    evaluator_model: str = "dashscope.deepseek-v4.1-flash-1017",
    simulator_semaphore: threading.BoundedSemaphore | None = None,
) -> Any:
    if OFFLINE:
        return OfflineChatClient(seed=seed)
    return RoleSemaphoreClient(
        seed=seed,
        pro_semaphore=pro_semaphore,
        evaluator_model=evaluator_model,
        simulator_semaphore=simulator_semaphore,
    )


def _embedding_client() -> Any:
    return OfflineEmbeddingClient() if OFFLINE else OpenAICompatibleEmbeddingClient()


def _embedding_settings(*, api_key: str, base_url: str) -> EmbeddingSettings:
    if OFFLINE:
        return offline_embedding_settings()
    if ACTIVE_EMBEDDING_SETTINGS is not None:
        return ACTIVE_EMBEDDING_SETTINGS
    return EmbeddingSettings(
        model="text-embedding-3-small",
        timeout_seconds=90,
        max_retries=1,
        api_key=api_key,
        base_url=base_url,
    )



def _jsonl_count(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def _json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stage.replace(path)


def _append_event(path: Path, value: dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _excluded_personas_by_model(
    *, values: list[str], personas: list[str]
) -> dict[str, list[str]]:
    """Parse and validate repeatable ``MODEL_SLUG:PERSONA_ID`` exclusions."""
    excluded = {slug: set() for slug in PHASE1_MODELS}
    valid_personas = set(personas)
    for value in values:
        slug, separator, persona_id = value.partition(":")
        if not separator or not slug or not persona_id:
            raise ValueError(
                "exclude-persona entries must use MODEL_SLUG:PERSONA_ID"
            )
        if slug not in PHASE1_MODELS:
            raise ValueError(f"unknown excluded model slug: {slug}")
        if persona_id not in valid_personas:
            raise ValueError(f"unknown excluded persona: {persona_id}")
        excluded[slug].add(persona_id)
    return {slug: sorted(persona_ids) for slug, persona_ids in excluded.items()}


def _validate_execution_config(persona_dir: Path, recent_budget: int | None, agent_cap: int) -> None:
    """Check before *any* completion shortcut; never adopt an old budget run."""
    path = persona_dir / "run_config.json"
    if not path.is_file():
        return
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen.get("recent_memory_token_budget") != recent_budget:
        raise ValueError("recent-token-budget differs from frozen run; use a new phase root")
    if recent_budget is not None or agent_cap != 4096:
        actual = (frozen.get("completion_settings") or {}).get("tested_agent") or {}
        if actual.get("max_output_tokens") != agent_cap:
            raise ValueError("tested-agent completion cap differs from frozen run")


def _completed_result(
    *,
    persona_dir: Path,
    persona_id: str,
    tested_model: str,
    user_simulator_model: str,
    evaluator_model: str,
    evaluation_strategy: str,
    secondary_evaluator_model: str,
    runtime_hash: str,
    eval_hash: str,
) -> dict[str, Any] | None:
    required = (
        "run_config.json",
        "summary.json",
        "interaction_results.jsonl",
        "evaluation_inputs.jsonl",
        "memory_records.jsonl",
        "memory_embeddings.jsonl",
    )
    if any(not (persona_dir / name).is_file() for name in required):
        return None
    config = json.loads((persona_dir / "run_config.json").read_text(encoding="utf-8"))
    summary = json.loads((persona_dir / "summary.json").read_text(encoding="utf-8"))
    expected_models = {
        "user_simulator": user_simulator_model,
        "tested_agent": tested_model,
        "evaluator": evaluator_model,
    }
    expected_voting = {
        "evaluation_strategy": evaluation_strategy,
        "evaluator_secondary_model": (
            secondary_evaluator_model if evaluation_strategy == "2plus1" else None
        ),
    }
    if (
        config.get("persona_id") != persona_id
        or config.get("task_ids") != list(TASK_IDS)
        or config.get("runtime_lifeline_sha256") != runtime_hash.removeprefix("sha256:")
        or config.get("eval_aggregate_sha256") != eval_hash.removeprefix("sha256:")
        or config.get("models") != expected_models
        or any(config.get(key) != value for key, value in expected_voting.items())
        or summary.get("status") not in {"complete", "run_complete"}
        or summary.get("completed_task_count") != 50
        or _jsonl_count(persona_dir / "interaction_results.jsonl") != 50
        or _jsonl_count(persona_dir / "evaluation_inputs.jsonl") != 50
        or _jsonl_count(persona_dir / "memory_records.jsonl") != 50
        or _jsonl_count(persona_dir / "memory_embeddings.jsonl") != 50
        or (
            summary.get("status") == "complete"
            and (
                summary.get("evaluated_task_count") != 50
                or _jsonl_count(persona_dir / "evaluation_results.jsonl") != 50
                or _jsonl_count(persona_dir / "task_results.jsonl") != 50
            )
        )
    ):
        return None
    return {
        "persona_id": persona_id,
        "success": True,
        "resumed": True,
        "already_complete": True,
        "elapsed_seconds": 0.0,
        "chat_calls_this_attempt": 0,
        "embedding_calls_this_attempt": 0,
        "summary": summary,
    }


def _run_persona(
    *,
    model_dir: Path,
    persona_id: str,
    persona_index: int,
    tested_model: str,
    user_simulator_model: str,
    pool_key: str,
    pool_url: str,
    deepseek_key: str,
    deepseek_url: str,
    runtime_hash: str,
    eval_hash: str,
    pro_semaphore: threading.BoundedSemaphore,
    evaluator_model: str = "dashscope.deepseek-v4.1-flash-1017",
    evaluation_strategy: str = "2plus1",
    secondary_evaluator_model: str = "dashscope.kimi-k3.1-pro",
    simulator_semaphore: threading.BoundedSemaphore | None = None,
    run_only: bool = False,
    embedding_settings_override: EmbeddingSettings | None = None,
    embedding_client_override: Any | None = None,
    recent_token_budget: int | None = None,
    tested_agent_max_output_tokens: int = 4096,
    simulator_api_key: str | None = None,
    simulator_base_url: str | None = None,
) -> dict[str, Any]:
    persona_dir = model_dir / persona_id
    completed = _completed_result(
        persona_dir=persona_dir,
        persona_id=persona_id,
        tested_model=tested_model,
        user_simulator_model=user_simulator_model,
        evaluator_model=evaluator_model,
        evaluation_strategy=evaluation_strategy,
        secondary_evaluator_model=secondary_evaluator_model,
        runtime_hash=runtime_hash,
        eval_hash=eval_hash,
    )
    _validate_execution_config(persona_dir, recent_token_budget, tested_agent_max_output_tokens)
    if completed is not None:
        return completed
    resume = persona_dir.exists()
    client = _chat_client(
        seed=20260721 + persona_index,
        pro_semaphore=pro_semaphore,
        evaluator_model=evaluator_model,
        simulator_semaphore=simulator_semaphore,
    )
    embedding_client = embedding_client_override or _embedding_client()
    simulator_uses_official_deepseek = user_simulator_model in {
        "deepseek-v4-pro",
        "dashscope.deepseek-v4.1-flash-1017",
    }
    roles = {
        "user_simulator": RoleSettings(
            role="user_simulator",
            model=user_simulator_model,
            temperature=0.0,
            max_output_tokens=2048,
            timeout_seconds=90,
            # The simulator is the tightest rate limit, so allow transport retries.
            max_retries=3,
            api_key=simulator_api_key or (deepseek_key if simulator_uses_official_deepseek else pool_key),
            base_url=simulator_base_url or (deepseek_url if simulator_uses_official_deepseek else pool_url),
        ),
        "tested_agent": RoleSettings(
            role="tested_agent",
            model=tested_model,
            temperature=0.0,
            max_output_tokens=tested_agent_max_output_tokens,
            timeout_seconds=240,
            max_retries=1,
            api_key=pool_key,
            base_url=pool_url,
        ),
        "evaluator": RoleSettings(
            role="evaluator",
            model=evaluator_model,
            temperature=0.0,
            # Reasoning models emit long hidden traces before the verdict; a
            # small cap turns "long trace" into "truncated, no JSON".
            max_output_tokens=32768,
            timeout_seconds=180,
            max_retries=2,
            response_format_json=True,
            api_key=deepseek_key,
            base_url=deepseek_url,
        ),
    }
    started = time.perf_counter()
    try:
        summary = AggregateLifelineRunner(
            AggregateRunConfig(
                data_dir=DATA_DIR,
                dataset=ACTIVE_DATASET,
                output_root=model_dir,
                run_id=persona_id,
                persona_id=persona_id,
                task_ids=TASK_IDS,
                live=not OFFLINE,
                resume=resume,
                evaluation_workers=1,
                evaluation_strategy=evaluation_strategy,
                evaluator_secondary_model=(
                    secondary_evaluator_model if evaluation_strategy == "2plus1" else None
                ),
                defer_evaluation=True,
                recent_token_budget=recent_token_budget,
            ),
            client=client,
            role_settings=roles,
            secondary_evaluator_settings=(
                replace(roles["evaluator"], model=secondary_evaluator_model)
                if evaluation_strategy == "2plus1"
                else None
            ),
            embedding_client=embedding_client,
            embedding_settings=(
                embedding_settings_override
                or _embedding_settings(api_key=pool_key, base_url=pool_url)
            ),
        ).run()
        success = persona_run_complete(summary)
        return {
            "persona_id": persona_id,
            "success": success,
            "resumed": resume,
            "already_complete": False,
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "chat_calls_this_attempt": client.calls,
            "embedding_calls_this_attempt": embedding_client.calls,
            "summary": summary,
        }
    except Exception as exc:
        return {
            "persona_id": persona_id,
            "success": False,
            "resumed": resume,
            "already_complete": False,
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "chat_calls_this_attempt": client.calls,
            "embedding_calls_this_attempt": embedding_client.calls,
            "error_type": type(exc).__name__,
            "error_message": safe_error_message(exc),
        }


def _run_fair_level(
    *,
    concurrency: int,
    pending: list[str],
    personas: list[str],
    model_dir: Path,
    tested_model: str,
    user_simulator_model: str,
    pool_keys: list[str],
    pool_url: str,
    deepseek_key: str,
    deepseek_url: str,
    runtime_hash: str,
    eval_hash: str,
    model_manifest: dict[str, Any],
    event_path: Path,
    event_lock: threading.Lock,
    pro_semaphore: threading.BoundedSemaphore,
    evaluator_model: str,
    evaluation_strategy: str,
    secondary_evaluator_model: str,
    simulator_semaphore: threading.BoundedSemaphore | None,
    max_attempts: int,
) -> list[dict[str, Any]]:
    """Keep a fixed worker pool; failed personas requeue until their own cap.

    There is no global 5->3->1 degradation.  A persona that reaches its attempt
    cap is marked blocked and frees its slot for the next queued persona.
    """
    work: queue.Queue[str] = queue.Queue()
    attempts = {
        persona_id: int(
            (model_manifest.get("personas", {}).get(persona_id) or {}).get(
                "attempt_count", 0
            )
        )
        for persona_id in pending
    }
    eligible = []
    for persona_id in pending:
        if attempts[persona_id] >= max_attempts:
            model_manifest["personas"][persona_id]["status"] = "blocked"
        else:
            eligible.append(persona_id)
    for persona_id in eligible:
        work.put(persona_id)
    rows: list[dict[str, Any]] = []
    active: dict[Any, str] = {}
    key_cursor = 0
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        while not work.empty() or active:
            while len(active) < concurrency and not work.empty():
                persona_id = work.get_nowait()
                if attempts[persona_id] >= max_attempts:
                    model_manifest["personas"][persona_id]["status"] = "blocked"
                    continue
                key = pool_keys[key_cursor % len(pool_keys)]
                key_cursor += 1
                attempt = attempts[persona_id] + 1
                _append_event(
                    event_path,
                    {
                        "event": "persona_attempt_started",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "persona_id": persona_id,
                        "attempt": attempt,
                        "concurrency": concurrency,
                    },
                    event_lock,
                )
                future = executor.submit(
                    _run_persona,
                    model_dir=model_dir,
                    persona_id=persona_id,
                    persona_index=personas.index(persona_id),
                    tested_model=tested_model,
                    user_simulator_model=user_simulator_model,
                    pool_key=key,
                    pool_url=pool_url,
                    deepseek_key=deepseek_key,
                    deepseek_url=deepseek_url,
                    runtime_hash=runtime_hash,
                    eval_hash=eval_hash,
                    pro_semaphore=pro_semaphore,
                    evaluator_model=evaluator_model,
                    evaluation_strategy=evaluation_strategy,
                    secondary_evaluator_model=secondary_evaluator_model,
                    simulator_semaphore=simulator_semaphore,
                )
                active[future] = persona_id
            if not active:
                if any(pending_by_model.values()):
                    time.sleep(1)
                    continue
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                persona_id = active.pop(future)
                row = future.result()
                attempts[persona_id] += 1
                row["attempt_count"] = attempts[persona_id]
                model_manifest["personas"][persona_id]["attempt_count"] = attempts[
                    persona_id
                ]
                if row["success"]:
                    model_manifest["personas"][persona_id]["status"] = "complete"
                    rows.append(row)
                elif attempts[persona_id] >= max_attempts:
                    model_manifest["personas"][persona_id]["status"] = "blocked"
                    row["blocked_at_attempt"] = attempts[persona_id]
                    rows.append(row)
                else:
                    model_manifest["personas"][persona_id]["status"] = "retry_pending"
                    work.put(persona_id)
                model_manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
                _write_json(model_dir / "model_manifest.json", model_manifest)
                _append_event(
                    event_path,
                    {
                        "event": "persona_attempt_finished",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        **{
                            key: value
                            for key, value in row.items()
                            if key != "summary"
                        },
                    },
                    event_lock,
                )
                print(
                    json.dumps(
                        {
                            "model": tested_model,
                            "persona_id": persona_id,
                            "success": row["success"],
                            "attempt": attempts[persona_id],
                            "concurrency": concurrency,
                            "elapsed_seconds": row["elapsed_seconds"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    return rows


def _run_models_jointly(
    *,
    concurrency: int,
    model_specs: list[dict[str, Any]],
    phase_root: Path,
    user_simulator_model: str,
    protocol_sha256: str,
    pool_keys: list[str],
    pool_urls: dict[str, dict[str, Any]],
    deepseek_key: str,
    deepseek_url: str,
    runtime_hash: str,
    eval_hash: str,
    pro_semaphore: threading.BoundedSemaphore,
    evaluator_model: str,
    evaluation_strategy: str,
    secondary_evaluator_model: str,
    simulator_semaphore: threading.BoundedSemaphore | None,
    run_only: bool,
    max_attempts: int,
    reset_persona_attempts: bool,
    shared_slot_pool: SharedSlotPool | None = None,
    recent_token_budget: int | None = None,
    tested_agent_max_output_tokens: int = 4096,
) -> list[dict[str, Any]]:
    """One shared worker pool across all model conditions.

    A model with fewer than ``concurrency`` unfinished personas cannot leave
    slots idle: the next model's personas enter the same queue immediately.
    Finalization (artifacts/post-hoc) remains gated later by the launcher.
    """
    states: dict[str, dict[str, Any]] = {}
    pending_by_model: dict[str, list[tuple[str, str]]] = {}
    for spec in model_specs:
        slug = spec["slug"]
        model_protocol_sha = spec.get("protocol_sha256") or protocol_sha256
        model_dir = Path(spec["model_dir"])
        for persona_id in spec["personas"]:
            _validate_execution_config(model_dir / persona_id, recent_token_budget, tested_agent_max_output_tokens)
        model_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = model_dir / "model_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {
                "schema_version": "personsim_lifelong_phase1_model_manifest_v1",
                "slug": slug,
                "tested_agent_model": spec["tested_model"],
                "status": "running",
                "protocol_sha256": model_protocol_sha,
                "scheduler_policy": "shared_cross_model_fixed_worker_slots",
                "persona_max_attempts": max_attempts,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "personas": {},
            }
        if manifest.get("protocol_sha256") != model_protocol_sha:
            raise ValueError(f"{slug}: model manifest protocol drift")
        # Switching from a per-model barrier scheduler to the shared queue is a
        # one-time migration.  Legacy attempt counters would immediately mark
        # previously blocked personas as blocked in the new policy.
        if manifest.get("scheduler_policy") != "shared_cross_model_fixed_worker_slots":
            for state in manifest.get("personas", {}).values():
                state["attempt_count"] = 0
                if state.get("status") != "complete":
                    state["status"] = "pending"
            manifest["scheduler_migration"] = "reset_attempts_for_shared_queue"
        if reset_persona_attempts:
            for state in manifest.get("personas", {}).values():
                state["attempt_count"] = 0
                state["status"] = "pending"
        manifest["scheduler_policy"] = "shared_cross_model_fixed_worker_slots"
        manifest["persona_max_attempts"] = max_attempts
        manifest["status"] = "running"
        manifest.pop("blocking_personas", None)
        personas = list(spec["personas"])
        manifest.setdefault("personas", {})
        for persona_id in personas:
            state = manifest["personas"].setdefault(
                persona_id, {"status": "pending", "attempt_count": 0}
            )
            if state.get("status") == "complete":
                continue
            if _completed_result(
                persona_dir=model_dir / persona_id,
                persona_id=persona_id,
                tested_model=spec["tested_model"],
                user_simulator_model=user_simulator_model,
                evaluator_model=evaluator_model,
                evaluation_strategy=evaluation_strategy,
                secondary_evaluator_model=secondary_evaluator_model,
                runtime_hash=runtime_hash,
                eval_hash=eval_hash,
            ) is not None:
                state["status"] = "complete"
                continue
            if int(state.get("attempt_count") or 0) >= max_attempts:
                state["status"] = "blocked"
                continue
            state["status"] = "pending"
            pending_by_model.setdefault(slug, []).append((slug, persona_id))
        pending_by_model.setdefault(slug, [])
        _write_json(manifest_path, manifest)
        states[slug] = {
            "spec": spec,
            "model_dir": model_dir,
            "manifest": manifest,
            "manifest_path": manifest_path,
            "event_path": model_dir / "campaign_events.jsonl",
            "event_lock": threading.Lock(),
        }
    active: dict[Any, tuple[str, str, int, Any]] = {}
    slot_owners: dict[int, tuple[str, str]] = {}
    key_cursor = 0
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        while any(pending_by_model.values()) or active:
            while len(active) < concurrency:
                # Prefer the earliest model in model_specs order.  If that
                # model has fewer pending personas than free slots, take all
                # of them and immediately fill the rest from the next model.
                picked = None
                for spec in model_specs:
                    slug = spec["slug"]
                    if pending_by_model.get(slug):
                        picked = spec
                        break
                if picked is None:
                    break
                slug = picked["slug"]
                persona_id = pending_by_model[slug].pop(0)[1]
                state = states[slug]
                spec = state["spec"]
                persona_state = state["manifest"]["personas"][persona_id]
                if int(persona_state.get("attempt_count") or 0) >= max_attempts:
                    persona_state["status"] = "blocked"
                    continue
                # A worker slot is a real concurrency slot, not just a
                # counter: keeping its owner in the event stream makes the
                # monitor show which model/persona occupies each of the five
                # slots.
                free_slots = [
                    slot for slot in range(concurrency)
                    if slot not in slot_owners
                ]
                if not free_slots:
                    break
                shared_handle = None
                if shared_slot_pool is not None:
                    shared_handle = shared_slot_pool.acquire(wait_seconds=0)
                    if shared_handle is None:
                        # A concurrent native worker holds the shared slot.
                        # Keep this persona pending and poll when a local
                        # future completes.
                        break
                worker_slot = free_slots[0]
                slot_owners[worker_slot] = (slug, persona_id)
                # Preserve each tested model's independently configured route.
                model_keys = spec.get("pool_keys") or pool_keys
                key = model_keys[key_cursor % len(model_keys)]
                key_cursor += 1
                persona_state["status"] = "running"
                persona_state["attempt"] = int(persona_state.get("attempt_count") or 0) + 1
                _append_event(
                    state["event_path"],
                    {
                        "event": "persona_attempt_started",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "model": slug,
                        "persona_id": persona_id,
                        "attempt": persona_state["attempt"],
                        "concurrency": concurrency,
                        "worker_slot": worker_slot,
                    },
                    state["event_lock"],
                )
                embedding = spec.get("embedding_settings")
                future = executor.submit(
                    _run_persona,
                    model_dir=state["model_dir"],
                    persona_id=persona_id,
                    persona_index=spec["persona_index"][persona_id],
                    tested_model=spec["tested_model"],
                    user_simulator_model=user_simulator_model,
                    pool_key=key,
                    pool_url=spec["pool_url"],
                    deepseek_key=spec.get("deepseek_key") or deepseek_key,
                    deepseek_url=spec.get("deepseek_url") or deepseek_url,
                    simulator_api_key=spec.get("simulator_api_key"),
                    simulator_base_url=spec.get("simulator_base_url"),
                    runtime_hash=runtime_hash,
                    eval_hash=eval_hash,
                    pro_semaphore=pro_semaphore,
                    evaluator_model=evaluator_model,
                    evaluation_strategy=evaluation_strategy,
                    secondary_evaluator_model=secondary_evaluator_model,
                    simulator_semaphore=simulator_semaphore,
                    run_only=run_only,
                    embedding_settings_override=embedding,
                    recent_token_budget=recent_token_budget,
                    tested_agent_max_output_tokens=tested_agent_max_output_tokens,
                )
                active[future] = (slug, persona_id, worker_slot, shared_handle)
            if not active:
                if any(pending_by_model.values()):
                    # All shared permits are held by the native/scaling side;
                    # keep the queue alive instead of exiting early.
                    time.sleep(1)
                    continue
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                slug, persona_id, worker_slot, shared_handle = active.pop(future)
                slot_owners.pop(worker_slot, None)
                if shared_slot_pool is not None:
                    shared_slot_pool.release(shared_handle)
                state = states[slug]
                row = future.result()
                persona_state = state["manifest"]["personas"][persona_id]
                persona_state["attempt_count"] = int(
                    persona_state.get("attempt_count") or 0
                ) + 1
                row["model"] = slug
                row["attempt_count"] = persona_state["attempt_count"]
                if row["success"]:
                    persona_state["status"] = "complete"
                elif persona_state["attempt_count"] >= max_attempts:
                    persona_state["status"] = "blocked"
                    row["blocked_at_attempt"] = persona_state["attempt_count"]
                else:
                    persona_state["status"] = "retry_pending"
                    pending_by_model[slug].append((slug, persona_id))
                state["manifest"]["updated_at"] = datetime.now(timezone.utc).isoformat()
                _write_json(state["manifest_path"], state["manifest"])
                _append_event(
                    state["event_path"],
                    {
                        "event": "persona_attempt_finished",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        **{key: value for key, value in row.items() if key != "summary"},
                    },
                    state["event_lock"],
                )
                print(
                    json.dumps(
                        {
                            "model": slug,
                            "persona_id": persona_id,
                            "success": row["success"],
                            "attempt": persona_state["attempt_count"],
                            "concurrency": concurrency,
                            "elapsed_seconds": row["elapsed_seconds"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    results = []
    for spec in model_specs:
        slug = spec["slug"]
        state = states[slug]
        manifest = state["manifest"]
        pending = [
            persona_id
            for persona_id, persona_state in manifest["personas"].items()
            if persona_state.get("status") != "complete"
        ]
        if pending:
            manifest["status"] = "blocked"
            manifest["blocking_personas"] = sorted(pending)
        else:
            manifest["status"] = "run_complete"
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(state["manifest_path"], manifest)
        results.append(
            {
                "slug": slug,
                "status": manifest["status"],
                "tested_agent_model": spec["tested_model"],
                "blocking_personas": manifest.get("blocking_personas", []),
            }
        )
    return results


def _run_model_condition(
    *,
    slug: str,
    tested_model: str,
    model_index: int,
    phase_root: Path,
    personas: list[str],
    user_simulator_model: str,
    protocol_sha256: str,
    pool_keys: list[str],
    pool_url: str,
    deepseek_key: str,
    deepseek_url: str,
    runtime_hash: str,
    eval_hash: str,
    pro_semaphore: threading.BoundedSemaphore,
    evaluator_model: str = "dashscope.deepseek-v4.1-flash-1017",
    evaluation_strategy: str = "2plus1",
    secondary_evaluator_model: str = "dashscope.kimi-k3.1-pro",
    simulator_semaphore: threading.BoundedSemaphore | None = None,
    run_only: bool = False,
    max_attempts: int = PERSONA_MAX_ATTEMPTS_DEFAULT,
    reset_persona_attempts: bool = False,
) -> dict[str, Any]:
    model_dir = phase_root / "models" / slug
    model_dir.mkdir(parents=True, exist_ok=True)
    model_manifest_path = model_dir / "model_manifest.json"
    if model_manifest_path.is_file():
        model_manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    else:
        model_manifest = {
            "schema_version": "personsim_lifelong_phase1_model_manifest_v1",
            "slug": slug,
            "tested_agent_model": tested_model,
            "status": "running",
            "protocol_sha256": protocol_sha256,
            "scheduler_policy": "fixed_worker_slots_per_persona_retry",
            "persona_max_attempts": max_attempts,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "personas": {
                persona_id: {"status": "pending", "attempt_count": 0}
                for persona_id in personas
            },
        }
    if model_manifest.get("protocol_sha256") != protocol_sha256:
        raise ValueError(f"{slug}: model manifest protocol drift")
    # One-time migration from the retired 5->3->1 global degradation policy.
    # Old attempt counters are not meaningful under per-persona thresholds and
    # would otherwise mark every previously retried persona blocked instantly.
    if model_manifest.get("scheduler_policy") != "fixed_worker_slots_per_persona_retry":
        for persona_state in model_manifest.get("personas", {}).values():
            persona_state["attempt_count"] = 0
            if persona_state.get("status") != "complete":
                persona_state["status"] = "pending"
        model_manifest["scheduler_policy"] = "fixed_worker_slots_per_persona_retry"
        model_manifest["scheduler_migration"] = "reset_legacy_attempt_counters"
    model_manifest["persona_max_attempts"] = max_attempts
    model_manifest["status"] = "running"
    model_manifest.pop("blocking_personas", None)
    if reset_persona_attempts:
        for persona_state in model_manifest.get("personas", {}).values():
            persona_state["attempt_count"] = 0
            persona_state["status"] = "pending"
    _write_json(model_manifest_path, model_manifest)
    event_path = model_dir / "campaign_events.jsonl"
    event_lock = threading.Lock()
    pending = [
        persona_id
        for persona_id in personas
        if _completed_result(
            persona_dir=model_dir / persona_id,
            persona_id=persona_id,
            tested_model=tested_model,
            user_simulator_model=user_simulator_model,
            evaluator_model=evaluator_model,
            evaluation_strategy=evaluation_strategy,
            secondary_evaluator_model=secondary_evaluator_model,
            runtime_hash=runtime_hash,
            eval_hash=eval_hash,
        )
        is None
    ]
    rows = _run_fair_level(
        concurrency=PERSONA_CONCURRENCY,
        pending=pending,
        personas=personas,
        model_dir=model_dir,
        tested_model=tested_model,
        user_simulator_model=user_simulator_model,
        pool_keys=pool_keys,
        pool_url=pool_url,
        deepseek_key=deepseek_key,
        deepseek_url=deepseek_url,
        runtime_hash=runtime_hash,
        eval_hash=eval_hash,
        model_manifest=model_manifest,
        event_path=event_path,
        event_lock=event_lock,
        pro_semaphore=pro_semaphore,
        evaluator_model=evaluator_model,
        evaluation_strategy=evaluation_strategy,
        secondary_evaluator_model=secondary_evaluator_model,
        simulator_semaphore=simulator_semaphore,
        max_attempts=max_attempts,
    )
    pending = [row["persona_id"] for row in rows if row["success"] is not True]
    incomplete = []
    for persona_id in personas:
        summary_path = model_dir / persona_id / "summary.json"
        if not summary_path.is_file():
            incomplete.append(persona_id)
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not persona_run_complete(summary):
            incomplete.append(persona_id)
    if incomplete:
        pending = sorted(set(pending) | set(incomplete))
    if pending:
        model_manifest["status"] = "blocked"
        model_manifest["blocking_personas"] = pending
        _write_json(model_manifest_path, model_manifest)
        return {
            "slug": slug,
            "status": "blocked",
            "tested_agent_model": tested_model,
            "blocking_personas": pending,
        }
    # The run phase is complete.  Model artifacts require the post-hoc pass,
    # which is a separate command; do not block the run scheduler on it.
    if not run_only:
        artifact_result = build_model_artifacts(
            model_dir=model_dir,
            personas=personas,
            tested_model=tested_model,
        )
        model_summary = artifact_result["model_summary"]
        model_manifest["status"] = "complete"
    else:
        model_manifest["status"] = "run_complete"
        model_manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(model_manifest_path, model_manifest)
        return {
            "slug": slug,
            "status": "run_complete",
            "tested_agent_model": tested_model,
            "run_phase": True,
        }
    model_manifest["status"] = "complete"
    model_manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    model_manifest["model_summary_sha256"] = file_sha256(
        model_dir / "model_summary.json"
    )
    _write_json(model_manifest_path, model_manifest)
    return {
        "slug": slug,
        "status": "complete",
        "tested_agent_model": tested_model,
        "model_summary_path": str(model_dir / "model_summary.json"),
        "model_summary_sha256": model_manifest["model_summary_sha256"],
        "task_count": model_summary["task_count"],
    }


def main(argv: list[str] | None = None) -> int:
    global PHASE1_MODELS
    parser = argparse.ArgumentParser(description="Run the formal four-model Lifelong Phase-1 campaign")
    parser.add_argument("--profile", choices=("legacy", "paper"), default="legacy",
                        help="Paper: current model axis, DS simulator, recent/older 2048+2048, cap 8192; use a fresh root.")
    parser.add_argument(
        "--phase-root",
        type=Path,
        default=OUTPUT_ROOT / "lifelong",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        choices=tuple(dict.fromkeys((*campaign_profile("legacy")["models"], *PAPER_MODELS))),
        help="Repeat to run a subset; default runs all four in frozen order.",
    )
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Use one cross-model worker pool; requires --model-root mappings.",
    )
    parser.add_argument(
        "--model-root",
        action="append",
        default=[],
        metavar="SLUG=PATH",
        help="Joint mode: output model root for one slug (repeat per model).",
    )
    parser.add_argument("--parallel-models", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument(
        "--shared-slot-dir",
        type=Path,
        default=None,
        help="Cross-process slot directory shared with the native scheduler",
    )
    parser.add_argument("--shared-slots", type=int, default=5)
    parser.add_argument(
        "--run-only",
        action="store_true",
        help="Stop after interactions; post-hoc is a separate command.",
    )
    parser.add_argument(
        "--persona-max-attempts",
        type=int,
        default=PERSONA_MAX_ATTEMPTS_DEFAULT,
        help="Per-persona failure threshold before it frees its worker slot.",
    )
    parser.add_argument(
        "--reset-persona-attempts",
        action="store_true",
        help="Reset persisted persona attempt counters before scheduling.",
    )
    parser.add_argument("--persona-concurrency", type=int, default=PERSONA_CONCURRENCY, choices=range(1, 21))
    parser.add_argument("--recent-token-budget", type=int, default=None,
                        help="Opt-in independent recent allowance; older keeps 2048; use a fresh root.")
    parser.add_argument("--tested-agent-max-output-tokens", type=int, default=None,
                        help="Completion cap including provider hidden reasoning; new protocol only.")
    parser.add_argument("--pro-concurrency", type=int, default=20)
    parser.add_argument(
        "--simulator-concurrency",
        type=int,
        default=5,
        help="Maximum concurrent user-simulator requests.",
    )
    parser.add_argument(
        "--evaluator-model",
        default="dashscope.deepseek-v4.1-flash-1017",
        help=(
            "Primary post-hoc judge on the [evaluator] route. Changing it changes "
            "the frozen protocol, so use a fresh --phase-root."
        ),
    )
    parser.add_argument(
        "--secondary-evaluator-model",
        default="dashscope.kimi-k3.1-pro",
        help="Second judge used by the 2plus1 strategy on the [evaluator] route.",
    )
    parser.add_argument(
        "--evaluation-strategy",
        choices=("single", "2plus1"),
        default="2plus1",
        help="Single primary judge or DS+kimi with a primary tie-break vote.",
    )
    parser.add_argument(
        "--user-simulator-model",
        default=None,
        choices=(
            "gpt-4o-mini",
            "deepseek-v4-pro",
            "dashscope.deepseek-v4.1-flash-1017",
        ),
        help="Frozen User Simulator model for this campaign.",
    )
    parser.add_argument(
        "--api-config",
        type=Path,
        default=None,
        help="Path to the private API configuration; defaults to configs/llm/api.local.md.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Run the complete campaign with deterministic offline backends "
            "(no provider calls) to verify the data path end to end."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_SIZES),
        default=DEFAULT_DATASET,
        help="Released lifeline/eval pair; the paper's formal runs use 20user.",
    )
    parser.add_argument(
        "--exclude-persona",
        action="append",
        default=[],
        metavar="MODEL_SLUG:PERSONA_ID",
        help="Repeat to exclude a persona only from one tested-model condition.",
    )
    args = parser.parse_args(argv)
    profile = campaign_profile(args.profile)
    PHASE1_MODELS = profile["models"]
    for name in ("recent_token_budget", "tested_agent_max_output_tokens", "user_simulator_model"):
        supplied = getattr(args, name)
        expected = profile[name]
        if args.profile == "paper" and supplied is not None and supplied != expected:
            parser.error(f"--{name.replace('_', '-')} conflicts with the paper profile")
        if supplied is None:
            setattr(args, name, expected)
    if args.models and any(slug not in PHASE1_MODELS for slug in args.models):
        parser.error("--model does not belong to the selected profile")
    if args.profile == "paper" and (
        args.evaluator_model != "dashscope.deepseek-v4.1-flash-1017"
        or args.secondary_evaluator_model != "dashscope.kimi-k3.1-pro"
        or args.evaluation_strategy != "2plus1"
    ):
        parser.error("paper profile requires the DS/Kimi 2plus1 evaluator protocol")
    if args.recent_token_budget is not None and args.recent_token_budget < 1:
        parser.error("--recent-token-budget must be positive")
    if args.tested_agent_max_output_tokens < 1:
        parser.error("--tested-agent-max-output-tokens must be positive")
    selected_slugs = args.models or list(PHASE1_MODELS)
    global ACTIVE_DATASET, OFFLINE, ACTIVE_EMBEDDING_SETTINGS
    ACTIVE_DATASET = args.dataset
    OFFLINE = args.offline
    phase_root = args.phase_root.resolve()
    root_manifest_path = phase_root / "campaign_manifest.json"
    bundle = load_aggregate_runtime(DATA_DIR, dataset=args.dataset)
    personas = list(bundle.persona_ids)
    if len(personas) != DATASET_SIZES[args.dataset]:
        raise ValueError(
            f"formal campaign requires exactly {DATASET_SIZES[args.dataset]} personas"
        )
    excluded_personas = _excluded_personas_by_model(
        values=args.exclude_persona, personas=personas
    )
    active_personas_by_model = {
        slug: [
            persona_id
            for persona_id in personas
            if persona_id not in excluded_personas[slug]
        ]
        for slug in PHASE1_MODELS
    }
    if any(not active_personas_by_model[slug] for slug in selected_slugs):
        raise ValueError("each selected model condition requires at least one persona")
    runtime_hash = file_sha256(bundle.runtime_lifeline_path)
    eval_hash = file_sha256(bundle.eval_path)
    expected_data_binding = {
        "dataset": bundle.dataset,
        "campaign_revision": bundle.campaign_revision,
        "runtime_lifeline_sha256": runtime_hash,
        "eval_aggregate_sha256": eval_hash,
    }
    if root_manifest_path.is_file():
        root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
    else:
        root_manifest = {
            "schema_version": "personsim_lifelong_phase1_campaign_v2",
            "campaign_id": phase_root.name,
            "setting": "lifelong",
            "offline": OFFLINE,
            "status": "created",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "data": expected_data_binding,
            "models": [
                {"slug": slug, "model": model}
                for slug, model in PHASE1_MODELS.items()
                if (args.recent_token_budget is None and args.tested_agent_max_output_tokens == 4096)
                or slug in (args.models or PHASE1_MODELS)
            ],
        }
    if root_manifest.get("data") != expected_data_binding:
        raise ValueError("phase root data binding drift")

    per_model_routes: dict[str, dict[str, Any]] = {}
    if OFFLINE:
        deepseek = {"api_key": OFFLINE_CREDENTIAL, "base_url": "offline://evaluator"}
        pool = {"base_url": "offline://relay"}
        pool_keys = [OFFLINE_CREDENTIAL] * 5
        for slug in selected_slugs:
            per_model_routes[slug] = {
                "pool_keys": pool_keys,
                "pool_url": str(pool["base_url"]),
                "embedding_settings": offline_embedding_settings(),
            }
    else:
        # Discover only requested conditions. Each selected configuration carries
        # its tested-model and simulator/judge/embedding services;
        # an unselected model must not require another private configuration.
        parsed_configs: dict[Path, dict[str, dict[str, str]]] = {}
        for slug in selected_slugs:
            if args.api_config is not None:
                model_config_path = args.api_config
            else:
                model_config_path = (
                    API_CONFIG_PATH
                    if slug == "deepseek_v4_flash"
                    else API_CONFIG_PATH.with_name("api.external.local.md")
                )
            config_path = Path(model_config_path).resolve()
            if not config_path.is_file():
                raise RuntimeError(f"{slug}: API config is missing: {config_path}")
            if config_path not in parsed_configs:
                parsed_configs[config_path] = parse_markdown_api_config(config_path)
            config = parsed_configs[config_path]
            try:
                per_model_routes[slug] = _resolve_campaign_routes(config)
            except RuntimeError as exc:
                raise RuntimeError(f"{slug}: {exc}") from None
        first = per_model_routes[selected_slugs[0]]
        deepseek = {"api_key": first["deepseek_key"], "base_url": first["deepseek_url"]}
        pool = {"base_url": first["pool_url"]}
        pool_keys = first["pool_keys"]

    protocol = {
        "schema_version": "personsim_lifelong_phase1_protocol_v2",
        "offline": OFFLINE,
        "data_campaign_revision": bundle.campaign_revision,
        "runtime_lifeline_sha256": runtime_hash,
        "eval_aggregate_sha256": eval_hash,
        "persona_order": personas,
        "task_ids": list(TASK_IDS),
        "user_simulator_model": args.user_simulator_model,
        "evaluator_model": args.evaluator_model,
        "evaluation_strategy": args.evaluation_strategy,
        "secondary_evaluator_model": (
            args.secondary_evaluator_model
            if args.evaluation_strategy == "2plus1"
            else None
        ),
        "temperature": 0.0,
        "tested_models": PHASE1_MODELS,
        "excluded_personas_by_model": excluded_personas,
        "active_personas_by_model": active_personas_by_model,
        "initial_parallel_personas": 5,
        "fallback_parallel_personas": [],
        "per_persona_max_attempts": args.persona_max_attempts,
        "scheduler_policy": "fixed_worker_slots_per_persona_retry",
        "evaluation_workers_per_persona": 1,
        "persona_seed_base": 20260721,
        "memory_policy": (
            "shared agent-visible token budget; NaiveRAG packs recent plus "
            "similarity-ranked older transcripts, native systems pack their own representation"
        ),
        "memory_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
        "memory_protocol_id": MEMORY_PROTOCOL_ID,
        "failed_interactions_enter_memory": True,
        "protocol_sha256": None,
    }
    if args.recent_token_budget is not None or args.tested_agent_max_output_tokens != 4096:
        from personsim_eval.fair_memory_protocol import COMMON_TESTED_AGENT_PROMPT_SHA256
        protocol.update({
            "tested_models": {slug: PHASE1_MODELS[slug] for slug in (args.models or PHASE1_MODELS)},
            "memory_protocol_id": "naiverag_independent_recent_older_v4" if args.recent_token_budget is not None else MEMORY_PROTOCOL_ID,
            "recent_memory_token_budget": args.recent_token_budget,
            "older_memory_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
            "memory_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET + (args.recent_token_budget or 0),
            "memory_policy": "independent recent and older pools; no borrowing" if args.recent_token_budget else protocol["memory_policy"],
            "tested_agent_max_output_tokens": args.tested_agent_max_output_tokens,
            "simulator_max_output_tokens": 2048,
            "judge_max_output_tokens": 32768,
            "completion_cap_scope": "max_tokens includes output and provider hidden reasoning",
            "common_prompt_sha256": COMMON_TESTED_AGENT_PROMPT_SHA256,
        })
    protocol["protocol_sha256"] = _json_sha256(
        {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    )
    protocol_path = phase_root / "formal_protocol.json"
    if protocol_path.is_file():
        # Preserve the frozen protocol of an existing run.  Scheduler-only
        # metadata changed between software revisions must not invalidate a
        # resumable output root.
        frozen = json.loads(protocol_path.read_text(encoding="utf-8"))
        strict = (args.recent_token_budget is not None or args.tested_agent_max_output_tokens != 4096
                  or frozen.get("recent_memory_token_budget") is not None
                  or frozen.get("tested_agent_max_output_tokens", 4096) != 4096)
        if strict:
            scheduler_fields = {"protocol_sha256", "per_persona_max_attempts", "initial_parallel_personas",
                                "fallback_parallel_personas", "scheduler_policy"}
            if {k: v for k, v in frozen.items() if k not in scheduler_fields} != {k: v for k, v in protocol.items() if k not in scheduler_fields}:
                raise ValueError("new NaiveRAG protocol drift; use a fresh phase root")
        protocol = frozen
    else:
        _write_json(protocol_path, protocol)

    root_manifest["status"] = "formal_running"
    root_manifest["formal_protocol"] = {
        "path": str(protocol_path),
        "sha256": file_sha256(protocol_path),
    }
    root_manifest.setdefault("formal_models", {})
    schedule = {
        "schema_version": "personsim_lifelong_phase1_execution_schedule_v3",
        "parallel_model_conditions": args.parallel_models,
        "parallel_personas_per_model": args.persona_concurrency,
        "fallback_parallel_personas": [],
        "per_persona_max_attempts": args.persona_max_attempts,
        "scheduler_policy": "shared_cross_model_fixed_worker_slots",
        "global_deepseek_pro_concurrency": args.pro_concurrency,
        "user_simulator_model": args.user_simulator_model,
        "relay_key_assignment": "balanced cyclic rotation across model and worker slot",
        "tested_agent_timeout_seconds": 240,
        "simulator_evaluator_timeout_seconds": 90,
        "semantic_protocol_sha256": protocol["protocol_sha256"],
    }
    schedule_path = phase_root / "execution_schedule_v3.json"
    if schedule_path.is_file():
        # Keep the frozen schedule for an existing root.  The runtime scheduler
        # itself is fixed-slot; this metadata only describes the launch.
        schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    else:
        _write_json(schedule_path, schedule)
    root_manifest["execution_schedule"] = {
        "path": str(schedule_path),
        "sha256": file_sha256(schedule_path),
    }
    _write_json(root_manifest_path, root_manifest)

    if not 1 <= args.pro_concurrency <= 20:
        raise ValueError("pro-concurrency must be between 1 and the tested ceiling 20")
    pro_semaphore = threading.BoundedSemaphore(args.pro_concurrency)
    simulator_semaphore = threading.BoundedSemaphore(args.simulator_concurrency)
    model_root_map: dict[str, Path] = {}
    for value in args.model_root:
        slug, separator, raw_path = value.partition("=")
        if not separator or slug not in PHASE1_MODELS or not raw_path:
            raise ValueError("--model-root must use SLUG=PATH")
        model_root_map[slug] = Path(raw_path).resolve()
    if args.joint:
        missing_roots = [slug for slug in selected_slugs if slug not in model_root_map]
        if missing_roots:
            raise ValueError(
                "joint mode requires --model-root for: " + ", ".join(missing_roots)
            )
    model_specs = []
    for slug in selected_slugs:
        route = per_model_routes[slug]
        persona_order = active_personas_by_model[slug]
        model_root = model_root_map.get(slug) or (phase_root / "models" / slug)
        protocol_candidate = model_root.parents[1] / "formal_protocol.json"
        model_protocol_sha = protocol["protocol_sha256"]
        if protocol_candidate.is_file():
            model_protocol_sha = json.loads(
                protocol_candidate.read_text(encoding="utf-8")
            ).get("protocol_sha256", model_protocol_sha)
        model_specs.append(
            {
                "slug": slug,
                "tested_model": PHASE1_MODELS[slug],
                "model_dir": str(model_root),
                "protocol_sha256": model_protocol_sha,
                "personas": persona_order,
                "persona_index": {
                    persona_id: personas.index(persona_id)
                    for persona_id in persona_order
                },
                "pool_keys": route["pool_keys"],
                "pool_url": route["pool_url"],
                "embedding_settings": route["embedding_settings"],
                "deepseek_key": route.get("deepseek_key", str(deepseek["api_key"])),
                "deepseek_url": route.get("deepseek_url", str(deepseek["base_url"])),
                "simulator_api_key": route.get("simulator_api_key"),
                "simulator_base_url": route.get("simulator_base_url"),
            }
        )
    shared_slot_pool = (
        SharedSlotPool(args.shared_slot_dir, args.shared_slots)
        if args.shared_slot_dir is not None
        else None
    )
    model_results = _run_models_jointly(
        concurrency=args.persona_concurrency,
        model_specs=model_specs,
        phase_root=phase_root,
        user_simulator_model=args.user_simulator_model,
        protocol_sha256=protocol["protocol_sha256"],
        pool_keys=pool_keys,
        pool_urls={},
        deepseek_key=str(deepseek["api_key"]),
        deepseek_url=str(deepseek["base_url"]),
        runtime_hash=runtime_hash,
        eval_hash=eval_hash,
        pro_semaphore=pro_semaphore,
        evaluator_model=args.evaluator_model,
        evaluation_strategy=args.evaluation_strategy,
        secondary_evaluator_model=args.secondary_evaluator_model,
        simulator_semaphore=simulator_semaphore,
        run_only=args.run_only,
        max_attempts=args.persona_max_attempts,
        reset_persona_attempts=args.reset_persona_attempts,
        shared_slot_pool=shared_slot_pool,
        recent_token_budget=args.recent_token_budget,
        tested_agent_max_output_tokens=args.tested_agent_max_output_tokens,
    )
    for result in model_results:
        root_manifest["formal_models"][result["slug"]] = {
            key: value for key, value in result.items() if key != "slug"
        }
        _write_json(root_manifest_path, root_manifest)

    blocked = [
        row for row in model_results
        if row["status"] not in {"complete", "run_complete"}
    ]
    if blocked:
        # A blocked model does not stop the independent model conditions.
        # Keep its state for a later resume and expose it to the monitor.
        root_manifest["status"] = "formal_recovery_required"
        root_manifest["blocked_models"] = [row["slug"] for row in blocked]
        _write_json(root_manifest_path, root_manifest)
    elif all(
        root_manifest["formal_models"].get(slug, {}).get("status") == "complete"
        for slug in PHASE1_MODELS
    ):
        root_manifest["status"] = "formal_complete"
    _write_json(root_manifest_path, root_manifest)
    if not blocked:
        root_manifest["status"] = "formal_run_complete" if args.run_only else "formal_complete"
        _write_json(root_manifest_path, root_manifest)
    print(json.dumps(root_manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 1 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())

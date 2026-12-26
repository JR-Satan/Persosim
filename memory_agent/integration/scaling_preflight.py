from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .api_routing import _public_endpoint
from .native_runner import (
    SCALING_PEER_QUERY_BUILDER_ID,
    SCALING_PEER_QUERY_BUILDER_SHA256,
    SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    SCALING_PEER_RETRIEVAL_SCOPE,
    SCALING_PEER_SAME_TASK_ID_EXCLUDED,
)
from .fair_retrieval import PEER_MEMORY_PACKING_STRATEGY
from personsim_eval.runtime_prompts import (
    SCALING_PEER_MEMORY_POLICY_ID,
    SCALING_PEER_MEMORY_PROMPT_SHA256,
)
from personsim_eval.fair_memory_protocol import (
    LONG_TERM_MEMORY_TOKEN_BUDGET,
    PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
)
from .qualification import (
    PROVENANCE_POLICY_ID,
    QUALIFICATION_FILTER_ID,
    qualified_task_ids_by_user,
    qualified_source_execution_contract,
    verify_qualified_population_manifest,
)


NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION = "personsim_native_scaling_preflight_v3"
NATIVE_SCALING_PREFLIGHT_STATUS = "ready_for_scaling"
NATIVE_SCALING_PREFLIGHT_K = 2
_EXECUTION_ROLES = ("tested_agent", "user_simulator", "evaluator")


@dataclass(frozen=True)
class ValidatedScalingPreflight:
    schema_version: str
    sha256: str
    source_run_id: str
    candidate_user_ids: tuple[str, ...]
    document: dict[str, Any] = field(repr=False)
    qualified_manifest: dict[str, Any] = field(repr=False)
    eligible_task_ids_by_user: dict[str, frozenset[str]] = field(repr=False)

    def __post_init__(self) -> None:
        # A frozen dataclass alone does not protect nested JSON. Keep a private
        # snapshot so later caller mutations cannot alter what was validated.
        object.__setattr__(self, "document", copy.deepcopy(self.document))
        object.__setattr__(
            self, "qualified_manifest", copy.deepcopy(self.qualified_manifest)
        )
        object.__setattr__(
            self,
            "eligible_task_ids_by_user",
            {
                str(persona_id): frozenset(str(task_id) for task_id in task_ids)
                for persona_id, task_ids in self.eligible_task_ids_by_user.items()
            },
        )


def scaling_preflight_sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_route_fingerprint(value: str) -> str:
    """Return the one-way, full-route fingerprint shared by native post-hoc checks."""
    return _public_endpoint(value)


def native_scaling_evaluation_binding(
    document: dict[str, Any],
) -> dict[str, Any]:
    """Project a validated preflight into non-sensitive execution bindings.

    The policy identifier is intentionally the same public string used in the
    core Scaling run configuration.  Keeping the full route-fingerprint map on
    the run record lets downstream post-hoc and summary validation re-check the
    complete execution route set against the frozen preflight instead of
    trusting only an evaluator hash or a metadata string.
    """
    models = document["models"]
    routes = document["route_fingerprints"]
    evaluation_strategy = document["evaluation_strategy"]
    policy = (
        "independent_ds_kimi_votes_ds_tiebreak_v1"
        if evaluation_strategy == "2plus1"
        else "single_call_no_adjudication_v1"
    )
    return {
        "evaluation_policy": policy,
        "evaluator_route_fingerprints": {
            "evaluator": routes["evaluator"],
            "evaluator_secondary": routes["evaluator_secondary"],
        },
        "route_fingerprints": {
            "tested_agent": routes["tested_agent"],
            "user_simulator": routes["user_simulator"],
            "evaluator": routes["evaluator"],
            "evaluator_secondary": routes["evaluator_secondary"],
            "embedding": routes["embedding"],
            "native_memory": routes["native_memory"],
        },
    }


def native_scaling_execution_contract(
    *,
    role_settings: dict[str, Any],
    embedding_settings: Any,
    memory_base_url: str | None,
    evaluation_strategy: str,
    secondary_evaluator_model: str | None,
) -> dict[str, Any]:
    """Return the public execution identity used by generation and validation.

    Routes are one-way fingerprints of the complete URL. Neither credentials nor
    private endpoint components enter the preflight document.
    """
    if evaluation_strategy not in {"single", "2plus1"}:
        raise ValueError("evaluation_strategy must be single or 2plus1")
    missing = [role for role in _EXECUTION_ROLES if role not in role_settings]
    if missing:
        raise ValueError("Scaling preflight is missing role settings: " + ", ".join(missing))
    secondary_settings = None
    if evaluation_strategy == "2plus1":
        if not secondary_evaluator_model:
            raise ValueError("2plus1 requires secondary_evaluator_model")
        secondary_settings = replace(
            role_settings["evaluator"], model=str(secondary_evaluator_model)
        )

    models = {
        role: str(role_settings[role].model) for role in _EXECUTION_ROLES
    }
    routes = {
        role: canonical_route_fingerprint(str(role_settings[role].base_url or ""))
        for role in _EXECUTION_ROLES
    }
    models["evaluator_secondary"] = (
        str(secondary_settings.model) if secondary_settings is not None else None
    )
    routes["evaluator_secondary"] = (
        canonical_route_fingerprint(str(secondary_settings.base_url or ""))
        if secondary_settings is not None
        else None
    )
    models["embedding"] = str(embedding_settings.model)
    routes["embedding"] = canonical_route_fingerprint(str(embedding_settings.base_url or ""))
    routes["native_memory"] = canonical_route_fingerprint(str(memory_base_url or ""))
    return {
        "evaluation_strategy": evaluation_strategy,
        "models": models,
        "route_fingerprints": routes,
        "completion_settings": {
            role: {
                "model": str(role_settings[role].model),
                "temperature": role_settings[role].temperature,
                "max_output_tokens": role_settings[role].max_output_tokens,
                "request_parameter": "max_tokens",
                "timeout_seconds": role_settings[role].timeout_seconds,
                "max_retries": role_settings[role].max_retries,
            }
            for role in _EXECUTION_ROLES
        },
        "embedding_dimensions": embedding_settings.dimensions,
    }


def validate_source_target_execution(
    *, source_execution: dict[str, Any], target_execution: dict[str, Any]
) -> None:
    """Keep a completed Lifelong population bound to the tested protocol roles."""
    for field_name in ("evaluation_strategy", "models", "completion_settings", "embedding_dimensions"):
        if source_execution.get(field_name) != target_execution.get(field_name):
            raise ValueError(f"Scaling source/target execution drift: {field_name}")


def _validate_source_execution(
    document: dict[str, Any], qualified: dict[str, Any], target_execution: dict[str, Any]
) -> None:
    source_execution = qualified_source_execution_contract(qualified)
    if document.get("source_lifelong_execution") != source_execution:
        raise ValueError("Scaling preflight source Lifelong execution binding is missing or drifted")
    validate_source_target_execution(
        source_execution=source_execution, target_execution=target_execution
    )


def load_scaling_preflight(path: Path) -> tuple[dict[str, Any], str]:
    """Load a K=2 preflight and return its document and current file digest."""
    preflight_path = path.resolve()
    raw = preflight_path.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError("Scaling preflight must be a JSON object")
    if document.get("schema_version") != NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION:
        raise ValueError("unsupported native Scaling preflight schema")
    if document.get("status") != NATIVE_SCALING_PREFLIGHT_STATUS:
        raise ValueError("native Scaling preflight is not ready_for_scaling")
    condition = document.get("condition")
    if not isinstance(condition, dict):
        raise ValueError("native Scaling preflight condition must be an object")
    if (
        type(condition.get("peer_k")) is not int
        or condition["peer_k"] != NATIVE_SCALING_PREFLIGHT_K
    ):
        raise ValueError("a supplied native Scaling preflight must constrain exactly K=2")
    if condition.get("candidate_mode") != "all_user":
        raise ValueError("native Scaling K=2 preflight requires all_user candidates")
    return document, "sha256:" + hashlib.sha256(raw).hexdigest()


def validate_scaling_preflight(
    *,
    scaling_preflight_path: Path,
    pool_manifest_path: Path,
    memory_system: str,
    target_user_id: str,
    peer_k: int,
    role_settings: dict[str, Any],
    embedding_settings: Any,
    memory_base_url: str | None,
    evaluation_strategy: str,
    secondary_evaluator_model: str | None,
) -> ValidatedScalingPreflight:
    """Validate the frozen K=2 plan against current source and execution state."""
    document, preflight_sha256 = load_scaling_preflight(scaling_preflight_path)
    if peer_k != NATIVE_SCALING_PREFLIGHT_K:
        raise ValueError("a supplied native Scaling preflight requires --peer-k 2")

    pool_path = pool_manifest_path.resolve()
    pool_binding = document.get("qualified_pool_manifest")
    if not isinstance(pool_binding, dict):
        raise ValueError("Scaling preflight qualified-pool binding must be an object")
    recorded_path = Path(str(pool_binding.get("path") or "")).resolve()
    if recorded_path != pool_path:
        raise ValueError("Scaling preflight source-pool path mismatch")
    actual_pool_sha256 = scaling_preflight_sha256(pool_path)
    if pool_binding.get("sha256") != actual_pool_sha256:
        raise ValueError("Scaling preflight qualified-pool SHA256 mismatch")
    if pool_binding.get("eligibility_filter_id") != QUALIFICATION_FILTER_ID:
        raise ValueError("Scaling preflight eligibility-filter binding mismatch")
    if pool_binding.get("candidate_provenance_policy_id") != PROVENANCE_POLICY_ID:
        raise ValueError("Scaling preflight candidate-provenance binding mismatch")

    qualified = verify_qualified_population_manifest(pool_path)
    if document.get("memory_system") != memory_system:
        raise ValueError("Scaling preflight memory-system mismatch")
    if qualified.get("memory_system") != memory_system:
        raise ValueError("Scaling pool belongs to another memory system")
    source_run_id = str(qualified.get("source_run_id") or "")
    if not source_run_id or document.get("source_run_id") != source_run_id:
        raise ValueError("Scaling preflight source-run binding mismatch")
    if pool_binding.get("eligible_task_count") != qualified.get("eligible_task_count"):
        raise ValueError("Scaling preflight eligible-task binding mismatch")

    users = qualified.get("users")
    if not isinstance(users, list) or not users:
        raise ValueError("Scaling qualified-pool user inventory is empty")
    pool_users = tuple(str(row.get("persona_id") or "") for row in users)
    if any(not persona_id for persona_id in pool_users) or len(set(pool_users)) != len(pool_users):
        raise ValueError("Scaling qualified-pool user inventory is invalid")
    condition = document["condition"]
    targets = condition.get("target_persona_ids")
    if targets != list(pool_users):
        raise ValueError("Scaling preflight target inventory differs from the source pool")
    if target_user_id not in pool_users:
        raise ValueError("Scaling target is absent from the preflight source pool")
    candidates_by_target = condition.get("candidate_user_ids")
    if not isinstance(candidates_by_target, dict) or set(candidates_by_target) != set(pool_users):
        raise ValueError("Scaling preflight candidate inventory differs from its targets")
    eligible = qualified_task_ids_by_user(qualified)
    for target in pool_users:
        expected_candidates = [peer for peer in pool_users if peer != target]
        candidates = candidates_by_target.get(target)
        if candidates != expected_candidates or len(candidates) < NATIVE_SCALING_PREFLIGHT_K:
            raise ValueError(f"Scaling preflight candidates are not distinct non-target users for {target}")
        if len(set(candidates)) != len(candidates) or target in candidates:
            raise ValueError(f"Scaling preflight candidates are not distinct non-target users for {target}")
        if sum(bool(eligible.get(peer, ())) for peer in candidates) < NATIVE_SCALING_PREFLIGHT_K:
            raise ValueError(f"Scaling preflight has fewer than two eligible peers for {target}")

    expected_execution = native_scaling_execution_contract(
        role_settings=role_settings,
        embedding_settings=embedding_settings,
        memory_base_url=memory_base_url,
        evaluation_strategy=evaluation_strategy,
        secondary_evaluator_model=secondary_evaluator_model,
    )
    for field in ("evaluation_strategy", "models", "route_fingerprints", "completion_settings", "embedding_dimensions"):
        if document.get(field) != expected_execution[field]:
            raise ValueError(f"Scaling preflight execution drift: {field}")
    _validate_source_execution(document, qualified, expected_execution)

    self_memory = document.get("self_memory")
    if not isinstance(self_memory, dict):
        raise ValueError("Scaling preflight self-memory binding must be an object")
    expected_self_memory = {
        "initial_state": "empty per target and condition",
        "writes": "new Scaling on-policy dialogue only",
        "recent_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
        "older_native_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
        "token_budget": 2 * LONG_TERM_MEMORY_TOKEN_BUDGET,
        "budget_scope": "recent transcript plus independent native older-memory pool",
        "must_not_copy_lifelong_native_store": True,
    }
    for field, expected in expected_self_memory.items():
        value = self_memory.get(field)
        if value != expected or (type(expected) is int and type(value) is not int):
            raise ValueError(f"Scaling preflight self-memory drift: {field}")
    peer_memory = document.get("peer_memory")
    if not isinstance(peer_memory, dict):
        raise ValueError("Scaling preflight peer-memory binding must be an object")
    for field, expected in {
        "token_budget_per_selected_source_user": PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
        "total_token_budget": NATIVE_SCALING_PREFLIGHT_K * PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
        "packing_strategy": PEER_MEMORY_PACKING_STRATEGY,
        "same_task_id_excluded": SCALING_PEER_SAME_TASK_ID_EXCLUDED,
        "target_task_index_future_filter": False,
        "authority": "non_authoritative_evaluator_qualified_hints_only",
        "policy_id": SCALING_PEER_MEMORY_POLICY_ID,
        "prompt_sha256": SCALING_PEER_MEMORY_PROMPT_SHA256,
        "target_shard_excluded": True,
        "distinct_user_required": True,
        "retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
        "retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
        "query_builder_id": SCALING_PEER_QUERY_BUILDER_ID,
        "query_builder_sha256": SCALING_PEER_QUERY_BUILDER_SHA256,
        "stages": ["opening", "clarification", "frozen_reuse"],
    }.items():
        value = peer_memory.get(field)
        if value != expected or (type(expected) is int and type(value) is not int):
            raise ValueError(f"Scaling preflight peer-memory drift: {field}")

    return ValidatedScalingPreflight(
        schema_version=NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        sha256=preflight_sha256,
        source_run_id=source_run_id,
        candidate_user_ids=tuple(candidates_by_target[target_user_id]),
        document=document,
        qualified_manifest=qualified,
        eligible_task_ids_by_user=eligible,
    )


def _validate_scaling_preflight_self_and_peer_memory(
    document: dict[str, Any], *, peer_k: int
) -> None:
    """Validate the frozen native memory budget and peer-retrieval contract."""
    expected_self_memory = {
        "initial_state": "empty per target and condition",
        "writes": "new Scaling on-policy dialogue only",
        "recent_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
        "older_native_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
        "token_budget": 2 * LONG_TERM_MEMORY_TOKEN_BUDGET,
        "budget_scope": "recent transcript plus independent native older-memory pool",
        "must_not_copy_lifelong_native_store": True,
    }
    self_memory = document.get("self_memory")
    if not isinstance(self_memory, dict) or any(
        self_memory.get(field_name) != expected
        or (type(expected) is int and type(self_memory.get(field_name)) is not int)
        for field_name, expected in expected_self_memory.items()
    ):
        raise ValueError("Scaling preflight self-memory drift")
    expected_peer_memory = {
        "token_budget_per_selected_source_user": PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
        "total_token_budget": peer_k * PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
        "packing_strategy": PEER_MEMORY_PACKING_STRATEGY,
        "same_task_id_excluded": SCALING_PEER_SAME_TASK_ID_EXCLUDED,
        "target_task_index_future_filter": False,
        "authority": "non_authoritative_evaluator_qualified_hints_only",
        "policy_id": SCALING_PEER_MEMORY_POLICY_ID,
        "prompt_sha256": SCALING_PEER_MEMORY_PROMPT_SHA256,
        "target_shard_excluded": True,
        "distinct_user_required": True,
        "retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
        "retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
        "query_builder_id": SCALING_PEER_QUERY_BUILDER_ID,
        "query_builder_sha256": SCALING_PEER_QUERY_BUILDER_SHA256,
        "stages": ["opening", "clarification", "frozen_reuse"],
    }
    peer_memory = document.get("peer_memory")
    if not isinstance(peer_memory, dict) or any(
        peer_memory.get(field_name) != expected
        or (type(expected) is int and type(peer_memory.get(field_name)) is not int)
        for field_name, expected in expected_peer_memory.items()
    ):
        raise ValueError("Scaling preflight peer-memory drift")


def _expected_evaluation_policy(evaluation_strategy: str) -> str:
    if evaluation_strategy == "single":
        return "single_call_no_adjudication_v1"
    if evaluation_strategy == "2plus1":
        return "independent_ds_kimi_votes_ds_tiebreak_v1"
    raise ValueError("native Scaling evaluation strategy is invalid")


def validate_scaling_preflight_artifact(
    *,
    scaling_preflight_path: Path,
    pool_manifest_path: Path,
    memory_system: str,
    target_user_id: str,
    peer_k: int,
    run_config: dict[str, Any],
    evaluation_strategy: str | None = None,
) -> ValidatedScalingPreflight:
    """Revalidate the actual frozen K=2 preflight and qualified pool for a run.

    Post-hoc judging and downstream summaries do not execute the tested agent,
    but they still must not trust a hash string merely copied into
    ``run_config.json``.  This validator reads the preflight file, verifies the
    qualified provenance pool on disk, and requires the run configuration's
    complete model, route, strategy, policy, target and candidate bindings to
    match the validated document.
    """
    if not isinstance(run_config, dict):
        raise ValueError("native Scaling run configuration must be an object")
    if peer_k != NATIVE_SCALING_PREFLIGHT_K:
        raise ValueError("a validated native Scaling preflight requires K=2")
    document, preflight_sha256 = load_scaling_preflight(scaling_preflight_path)
    if run_config.get("schema_version") != "personsim_run_config_v2":
        raise ValueError("native Scaling K=2 requires a native run configuration")
    if run_config.get("setting") != "scaling":
        raise ValueError("native Scaling K=2 run configuration setting mismatch")
    if run_config.get("memory_system") != memory_system:
        raise ValueError("native Scaling K=2 run configuration memory-system mismatch")
    if run_config.get("persona_id") != target_user_id:
        raise ValueError("native Scaling K=2 run configuration persona mismatch")
    if (
        type(run_config.get("peer_k")) is not int
        or run_config.get("peer_k") != NATIVE_SCALING_PREFLIGHT_K
    ):
        raise ValueError("native Scaling K=2 run configuration peer_k mismatch")
    if run_config.get("scaling_preflight_schema_version") != document.get(
        "schema_version"
    ):
        raise ValueError("native Scaling K=2 preflight schema mismatch")
    if run_config.get("scaling_preflight_sha256") != preflight_sha256:
        raise ValueError("native Scaling K=2 preflight SHA256 mismatch")
    if not isinstance(run_config.get("native_protocol"), str) or not run_config[
        "native_protocol"
    ].strip():
        raise ValueError("native Scaling K=2 run configuration has no native protocol")
    configured_strategy = run_config.get("evaluation_strategy") or "single"
    if evaluation_strategy is not None and configured_strategy != evaluation_strategy:
        raise ValueError("native Scaling K=2 evaluation strategy drift")
    if configured_strategy != document.get("evaluation_strategy"):
        raise ValueError("Scaling preflight execution drift: evaluation_strategy")

    pool_path = pool_manifest_path.resolve()
    if not pool_path.is_file():
        raise ValueError("Scaling preflight source pool is missing")
    pool_binding = document.get("qualified_pool_manifest")
    if not isinstance(pool_binding, dict):
        raise ValueError("Scaling preflight qualified-pool binding must be an object")
    recorded_raw = pool_binding.get("path")
    if not isinstance(recorded_raw, str) or not recorded_raw.strip():
        raise ValueError("Scaling preflight qualified-pool path is missing")
    recorded_path = Path(recorded_raw).resolve()
    if recorded_path != pool_path:
        raise ValueError("Scaling preflight source-pool path mismatch")
    if pool_binding.get("sha256") != scaling_preflight_sha256(pool_path):
        raise ValueError("Scaling preflight qualified-pool SHA256 mismatch")
    if pool_binding.get("eligibility_filter_id") != QUALIFICATION_FILTER_ID:
        raise ValueError("Scaling preflight eligibility-filter binding mismatch")
    if pool_binding.get("candidate_provenance_policy_id") != PROVENANCE_POLICY_ID:
        raise ValueError("Scaling preflight candidate-provenance binding mismatch")
    qualified = verify_qualified_population_manifest(pool_path)
    if document.get("memory_system") != memory_system:
        raise ValueError("Scaling preflight memory-system mismatch")
    if qualified.get("memory_system") != memory_system:
        raise ValueError("Scaling pool belongs to another memory system")
    source_run_id = str(qualified.get("source_run_id") or "")
    if not source_run_id or document.get("source_run_id") != source_run_id:
        raise ValueError("Scaling preflight source-run binding mismatch")
    if pool_binding.get("eligible_task_count") != qualified.get("eligible_task_count"):
        raise ValueError("Scaling preflight eligible-task binding mismatch")

    users = qualified.get("users")
    if not isinstance(users, list) or not users:
        raise ValueError("Scaling qualified-pool user inventory is empty")
    pool_users = tuple(str(row.get("persona_id") or "") for row in users)
    if any(not persona_id for persona_id in pool_users) or len(set(pool_users)) != len(pool_users):
        raise ValueError("Scaling qualified-pool user inventory is invalid")
    condition = document.get("condition")
    if not isinstance(condition, dict):
        raise ValueError("native Scaling preflight condition must be an object")
    if (
        condition.get("target_persona_ids") != list(pool_users)
        or target_user_id not in pool_users
    ):
        raise ValueError("Scaling preflight target inventory differs from the source pool")
    candidates_by_target = condition.get("candidate_user_ids")
    if not isinstance(candidates_by_target, dict) or set(candidates_by_target) != set(pool_users):
        raise ValueError("Scaling preflight candidate inventory differs from its targets")
    eligible = qualified_task_ids_by_user(qualified)
    for target in pool_users:
        expected_candidates = [peer for peer in pool_users if peer != target]
        candidates = candidates_by_target.get(target)
        if candidates != expected_candidates or len(candidates) < NATIVE_SCALING_PREFLIGHT_K:
            raise ValueError(f"Scaling preflight candidates are not distinct non-target users for {target}")
        if len(set(candidates)) != len(candidates) or target in candidates:
            raise ValueError(f"Scaling preflight candidates are not distinct non-target users for {target}")
        if sum(bool(eligible.get(peer, ())) for peer in candidates) < NATIVE_SCALING_PREFLIGHT_K:
            raise ValueError(f"Scaling preflight has fewer than two eligible peers for {target}")
    expected_candidates = list(candidates_by_target[target_user_id])
    if run_config.get("candidate_user_ids") != expected_candidates:
        raise ValueError("native Scaling K=2 candidate inventory differs from the preflight")

    config_models = run_config.get("models")
    if not isinstance(config_models, dict):
        raise ValueError("native Scaling K=2 run configuration model inventory is missing")
    config_routes = run_config.get("route_fingerprints")
    if not isinstance(config_routes, dict):
        raise ValueError("native Scaling K=2 requires complete route fingerprints")
    route_roles = (
        "tested_agent",
        "user_simulator",
        "evaluator",
        "evaluator_secondary",
        "embedding",
        "native_memory",
    )
    if set(config_routes) != set(route_roles):
        raise ValueError("native Scaling K=2 route-fingerprint inventory mismatch")
    expected_execution = {
        "evaluation_strategy": configured_strategy,
        "models": {
            "tested_agent": config_models.get("tested_agent"),
            "user_simulator": config_models.get("user_simulator"),
            "evaluator": config_models.get("evaluator"),
            "evaluator_secondary": run_config.get("evaluator_secondary_model"),
            "embedding": run_config.get("embedding_model"),
        },
        "route_fingerprints": {role: config_routes.get(role) for role in route_roles},
        "completion_settings": {
            role: (run_config.get("completion_settings") or {}).get(role)
            for role in _EXECUTION_ROLES
        },
        "embedding_dimensions": run_config.get("embedding_dimensions"),
    }
    for field_name in ("evaluation_strategy", "models", "route_fingerprints", "completion_settings", "embedding_dimensions"):
        if document.get(field_name) != expected_execution[field_name]:
            raise ValueError(f"Scaling preflight execution drift: {field_name}")
    _validate_source_execution(document, qualified, expected_execution)
    source_profile = document["source_lifelong_execution"]["memory_profile"]
    for field_name, expected in source_profile.items():
        value = run_config.get(field_name)
        if value != expected or (type(expected) is int and type(value) is not int):
            raise ValueError(f"native Scaling K=2 run protocol/budget drift: {field_name}")
    policy = _expected_evaluation_policy(configured_strategy)
    if run_config.get("evaluation_policy") != policy:
        raise ValueError("native Scaling K=2 evaluation policy is missing or drifted")
    expected_evaluator_routes = {
        "evaluator": document["route_fingerprints"]["evaluator"],
        "evaluator_secondary": document["route_fingerprints"]["evaluator_secondary"],
    }
    if run_config.get("evaluator_route_fingerprints") != expected_evaluator_routes:
        raise ValueError("native Scaling K=2 evaluator route binding mismatch")
    if configured_strategy == "single" and document["models"]["evaluator_secondary"] is not None:
        raise ValueError("Scaling preflight execution drift: secondary evaluator")
    if configured_strategy == "2plus1" and document["models"]["evaluator_secondary"] is None:
        raise ValueError("Scaling preflight execution drift: secondary evaluator")
    _validate_scaling_preflight_self_and_peer_memory(document, peer_k=peer_k)
    return ValidatedScalingPreflight(
        schema_version=NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        sha256=preflight_sha256,
        source_run_id=source_run_id,
        candidate_user_ids=tuple(expected_candidates),
        document=document,
        qualified_manifest=qualified,
        eligible_task_ids_by_user=eligible,
    )


def revalidate_scaling_preflight(
    *,
    validated_preflight: ValidatedScalingPreflight | None,
    memory_system: str,
    target_user_id: str,
    peer_k: int,
    candidate_user_ids: tuple[str, ...],
    peer_pool: Any,
    role_settings: dict[str, Any],
    embedding_settings: Any,
    secondary_evaluator_settings: Any | None,
    memory_base_url: str | None,
    evaluation_strategy: str,
    secondary_evaluator_model: str | None,
    schema_version: str | None,
    sha256: str | None,
) -> ValidatedScalingPreflight:
    """Rebind a validated document to the runner and pool actually constructed.

    The file-backed validator authenticates the frozen plan and its qualified
    source manifest. This second pass deliberately uses the structured result,
    not just its schema/digest strings, so direct runner construction cannot
    manufacture a formal K=2 identity or substitute an unqualified pool.
    """
    if not isinstance(validated_preflight, ValidatedScalingPreflight):
        raise ValueError(
            "native Scaling K=2 requires a ValidatedScalingPreflight object"
        )
    if peer_k != NATIVE_SCALING_PREFLIGHT_K:
        raise ValueError("a validated native Scaling preflight requires K=2")
    document = validated_preflight.document
    qualified = validated_preflight.qualified_manifest
    if not isinstance(document, dict) or not isinstance(qualified, dict):
        raise ValueError("validated Scaling preflight structured state is invalid")
    if (
        validated_preflight.schema_version != schema_version
        or document.get("schema_version") != schema_version
        or schema_version != NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION
        or validated_preflight.sha256 != sha256
        or not sha256
    ):
        raise ValueError("native Scaling K=2 preflight identity does not match its validator")
    source_run_id = str(qualified.get("source_run_id") or "")
    if (
        not source_run_id
        or validated_preflight.source_run_id != source_run_id
        or document.get("source_run_id") != source_run_id
    ):
        raise ValueError("native Scaling K=2 source-run binding differs from its validator")

    expected_execution = native_scaling_execution_contract(
        role_settings=role_settings,
        embedding_settings=embedding_settings,
        memory_base_url=memory_base_url,
        evaluation_strategy=evaluation_strategy,
        secondary_evaluator_model=secondary_evaluator_model,
    )
    for field_name in ("evaluation_strategy", "models", "route_fingerprints", "completion_settings", "embedding_dimensions"):
        if document.get(field_name) != expected_execution[field_name]:
            raise ValueError(f"Scaling preflight execution drift: {field_name}")
    _validate_source_execution(document, qualified, expected_execution)
    if evaluation_strategy == "2plus1":
        if secondary_evaluator_settings is None:
            raise ValueError("Scaling K=2 requires the approved secondary evaluator settings")
        if (
            document["models"]["evaluator_secondary"]
            != str(secondary_evaluator_settings.model)
            or document["route_fingerprints"]["evaluator_secondary"]
            != canonical_route_fingerprint(
                str(secondary_evaluator_settings.base_url or "")
            )
        ):
            raise ValueError("Scaling preflight execution drift: secondary evaluator")

    # Re-run the document's source, target, candidate, eligibility and memory
    # checks against the qualified snapshot retained by the validator.
    if document.get("memory_system") != memory_system:
        raise ValueError("Scaling preflight memory-system mismatch")
    if qualified.get("memory_system") != memory_system:
        raise ValueError("Scaling pool belongs to another memory system")
    users = qualified.get("users")
    if not isinstance(users, list) or not users:
        raise ValueError("Scaling qualified-pool user inventory is empty")
    pool_users = tuple(str(row.get("persona_id") or "") for row in users)
    condition = document.get("condition")
    if not isinstance(condition, dict):
        raise ValueError("native Scaling preflight condition must be an object")
    if (
        type(condition.get("peer_k")) is not int
        or condition["peer_k"] != peer_k
        or condition.get("candidate_mode") != "all_user"
        or condition.get("target_persona_ids") != list(pool_users)
    ):
        raise ValueError("Scaling preflight condition differs from the validated K=2 plan")
    candidates_by_target = condition.get("candidate_user_ids")
    if not isinstance(candidates_by_target, dict):
        raise ValueError("Scaling preflight candidate inventory is invalid")
    expected_candidates = tuple(candidates_by_target.get(target_user_id) or ())
    if (
        not expected_candidates
        or tuple(candidate_user_ids) != expected_candidates
        or tuple(validated_preflight.candidate_user_ids) != expected_candidates
        or target_user_id in expected_candidates
        or len(set(expected_candidates)) != len(expected_candidates)
        or expected_candidates != tuple(peer for peer in pool_users if peer != target_user_id)
    ):
        raise ValueError("Scaling runner candidates differ from the validated K=2 preflight")

    if peer_pool.memory_system != memory_system:
        raise ValueError("Scaling peer pool belongs to another memory system")
    if peer_pool.eligibility_filter_id != QUALIFICATION_FILTER_ID:
        raise ValueError("Scaling peer pool eligibility filter differs from the preflight")
    if set(peer_pool.shards) != set(expected_candidates):
        raise ValueError("Scaling peer pool shards differ from the validated candidates")
    actual_eligibility = peer_pool.eligible_task_ids_by_user
    for persona_id in expected_candidates:
        expected_eligibility = validated_preflight.eligible_task_ids_by_user.get(
            persona_id, frozenset()
        )
        if persona_id not in actual_eligibility or set(
            actual_eligibility[persona_id]
        ) != set(expected_eligibility):
            raise ValueError("Scaling peer pool eligibility differs from the validated source")
    if sum(bool(actual_eligibility.get(peer, ())) for peer in expected_candidates) < peer_k:
        raise ValueError("Scaling peer pool has fewer than two eligible peers")

    expected_self_memory = {
        "initial_state": "empty per target and condition",
        "writes": "new Scaling on-policy dialogue only",
        "recent_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
        "older_native_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
        "token_budget": 2 * LONG_TERM_MEMORY_TOKEN_BUDGET,
        "budget_scope": "recent transcript plus independent native older-memory pool",
        "must_not_copy_lifelong_native_store": True,
    }
    self_memory = document.get("self_memory")
    if not isinstance(self_memory, dict) or any(
        self_memory.get(field_name) != expected
        or (type(expected) is int and type(self_memory.get(field_name)) is not int)
        for field_name, expected in expected_self_memory.items()
    ):
        raise ValueError("Scaling preflight self-memory drift")
    peer_memory = document.get("peer_memory")
    expected_peer_memory = {
        "token_budget_per_selected_source_user": PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
        "total_token_budget": peer_k * PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
        "packing_strategy": PEER_MEMORY_PACKING_STRATEGY,
        "same_task_id_excluded": SCALING_PEER_SAME_TASK_ID_EXCLUDED,
        "target_task_index_future_filter": False,
        "authority": "non_authoritative_evaluator_qualified_hints_only",
        "policy_id": SCALING_PEER_MEMORY_POLICY_ID,
        "prompt_sha256": SCALING_PEER_MEMORY_PROMPT_SHA256,
        "target_shard_excluded": True,
        "distinct_user_required": True,
        "retrieval_scope": SCALING_PEER_RETRIEVAL_SCOPE,
        "retrieval_schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
        "query_builder_id": SCALING_PEER_QUERY_BUILDER_ID,
        "query_builder_sha256": SCALING_PEER_QUERY_BUILDER_SHA256,
        "stages": ["opening", "clarification", "frozen_reuse"],
    }
    if not isinstance(peer_memory, dict) or any(
        peer_memory.get(field_name) != expected
        or (type(expected) is int and type(peer_memory.get(field_name)) is not int)
        for field_name, expected in expected_peer_memory.items()
    ):
        raise ValueError("Scaling preflight peer-memory drift")
    return validated_preflight

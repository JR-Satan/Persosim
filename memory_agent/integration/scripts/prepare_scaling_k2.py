from __future__ import annotations

import argparse
import json
from pathlib import Path


try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401  (adds memory_agent/ and src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401
from personsim_eval import paths as repo_paths  # noqa: E402
MEMORY_AGENT_ROOT = repo_paths.MEMORY_AGENT_ROOT

from integration.api_routing import (  # noqa: E402
    DEFAULT_AGENT_MODEL,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_SECONDARY_EVALUATOR_MODEL,
    DEFAULT_USER_SIMULATOR_MODEL,
    load_api_routing,
)
from integration.native_runner import (  # noqa: E402
    SCALING_PEER_QUERY_BUILDER_ID,
    SCALING_PEER_QUERY_BUILDER_SHA256,
    SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
    SCALING_PEER_RETRIEVAL_SCOPE,
    SCALING_PEER_SAME_TASK_ID_EXCLUDED,
)
from integration.fair_retrieval import (  # noqa: E402
    PEER_MEMORY_PACKING_STRATEGY,
    PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
)
from integration.qualification import (  # noqa: E402
    PROVENANCE_POLICY_ID,
    QUALIFICATION_FILTER_ID,
    qualified_task_ids_by_user,
    qualified_source_execution_contract,
    verify_qualified_population_manifest,
)
from integration.scaling_preflight import (  # noqa: E402
    NATIVE_SCALING_PREFLIGHT_K,
    NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
    NATIVE_SCALING_PREFLIGHT_STATUS,
    native_scaling_execution_contract,
    scaling_preflight_sha256,
    validate_source_target_execution,
)
from personsim_eval.fair_memory_protocol import LONG_TERM_MEMORY_TOKEN_BUDGET  # noqa: E402
from personsim_eval.runtime_prompts import (  # noqa: E402
    SCALING_PEER_MEMORY_POLICY_ID,
    SCALING_PEER_MEMORY_PROMPT_SHA256,
)


DEFAULT_API_CONFIG = repo_paths.API_CONFIG_PATH


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze a no-call all-user K=2 Scaling preflight from a qualified native pool"
    )
    parser.add_argument("--qualified-pool-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-config", type=Path, default=DEFAULT_API_CONFIG)
    parser.add_argument("--relay-slot", type=int, default=1)
    parser.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL)
    parser.add_argument("--user-simulator-model", default=DEFAULT_USER_SIMULATOR_MODEL)
    parser.add_argument("--evaluator-model", default=DEFAULT_EVALUATOR_MODEL)
    parser.add_argument(
        "--secondary-evaluator-model", default=DEFAULT_SECONDARY_EVALUATOR_MODEL
    )
    parser.add_argument(
        "--evaluation-strategy", choices=("single", "2plus1"), default="2plus1"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Scaling preflight already exists: {output}")
    qualified_path = args.qualified_pool_manifest.resolve()
    qualified = verify_qualified_population_manifest(qualified_path)
    eligible = qualified_task_ids_by_user(qualified)
    personas = tuple(eligible)
    if len(personas) != 20:
        raise ValueError("formal Scaling requires exactly 20 qualified Lifelong users")
    shortages = {
        target: [peer for peer in personas if peer != target and not eligible[peer]]
        for target in personas
    }
    if any(len(personas) - 1 - len(values) < NATIVE_SCALING_PREFLIGHT_K for values in shortages.values()):
        raise ValueError("qualified pool cannot supply two non-empty peer users for every target")
    routing = load_api_routing(
        args.api_config,
        relay_slot=args.relay_slot,
        agent_model=args.agent_model,
        user_simulator_model=args.user_simulator_model,
        evaluator_model=args.evaluator_model,
    )
    execution = native_scaling_execution_contract(
        role_settings=routing.role_settings,
        embedding_settings=routing.embedding_settings,
        memory_base_url=routing.memory_base_url,
        evaluation_strategy=args.evaluation_strategy,
        secondary_evaluator_model=args.secondary_evaluator_model,
    )
    source_execution = qualified_source_execution_contract(qualified)
    validate_source_target_execution(
        source_execution=source_execution, target_execution=execution
    )
    preflight = {
        "schema_version": NATIVE_SCALING_PREFLIGHT_SCHEMA_VERSION,
        "status": NATIVE_SCALING_PREFLIGHT_STATUS,
        "memory_system": qualified["memory_system"],
        "source_run_id": qualified["source_run_id"],
        "qualified_pool_manifest": {
            "path": str(qualified_path),
            "sha256": scaling_preflight_sha256(qualified_path),
            "eligibility_filter_id": QUALIFICATION_FILTER_ID,
            "candidate_provenance_policy_id": PROVENANCE_POLICY_ID,
            "eligible_task_count": qualified["eligible_task_count"],
        },
        **execution,
        "source_lifelong_execution": source_execution,
        "condition": {
            "condition_id": "all_user_k_2",
            "candidate_mode": "all_user",
            "peer_k": NATIVE_SCALING_PREFLIGHT_K,
            "target_persona_ids": list(personas),
            "candidate_user_ids": {
                target: [peer for peer in personas if peer != target]
                for target in personas
            },
        },
        "self_memory": {
            "initial_state": "empty per target and condition",
            "writes": "new Scaling on-policy dialogue only",
            "recent_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
            "older_native_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
            "token_budget": 2 * LONG_TERM_MEMORY_TOKEN_BUDGET,
            "budget_scope": "recent transcript plus independent native older-memory pool",
            "must_not_copy_lifelong_native_store": True,
        },
        "peer_memory": {
            "token_budget_per_selected_source_user": PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
            "total_token_budget": PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER * NATIVE_SCALING_PREFLIGHT_K,
            "packing_strategy": PEER_MEMORY_PACKING_STRATEGY,
            "selected_unit": "one native MemoryCandidate per distinct peer user",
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
        },
        "planned_user_lifeline_runs": len(personas),
        "planned_task_runs": sum(int(row["source_task_count"]) for row in qualified["users"]),
        "peer_inventory_shortages": shortages,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": preflight["status"],
        "memory_system": preflight["memory_system"],
        "planned_task_runs": preflight["planned_task_runs"],
        "output": str(output),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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

from personsim_eval.scaling_preflight import build_scaling_preflight  # noqa: E402
from personsim_eval.population_experience import UNFILTERED_FILTER  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze full-population all-user K=2 Scaling")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--source-protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Accept a bank built by an --offline Lifelong campaign.",
    )
    args = parser.parse_args(argv)
    preflight = build_scaling_preflight(model_dir=args.model_dir, offline=args.offline)
    bank_path = Path(preflight["source_memory_bank"]["json_path"])
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    source_filter = str(bank.get("peer_memory_eligibility_filter") or "")
    if not source_filter:
        raise ValueError("source bank is missing its frozen peer record filter")
    filter_choice = bank.get("filter_choice") or (
        "none" if source_filter == UNFILTERED_FILTER else "evaluator-pass"
    )
    # The dedicated post-Lifelong filter stage is authoritative. Propagate its
    # choice instead of silently rebuilding or replacing the selected bank.
    preflight["peer_source_record_filter"] = source_filter
    preflight["source_memory_bank"]["peer_source_record_filter"] = source_filter
    preflight["population_experience"] = {
        "filter_choice": filter_choice,
        "policy_id": source_filter,
        "source_model_dir": (bank.get("source_provenance") or {}).get("source_model_dir"),
        "source_model_manifest_sha256": (bank.get("source_provenance") or {}).get(
            "model_manifest_sha256"
        ),
    }
    personas = list(bank["persona_ids"])
    # The evaluator and voting policy that qualified the source bank are
    # authoritative for Scaling.  Require an explicit path: inferring it from
    # the bank location previously skipped this inheritance silently.
    source_protocol_path = args.source_protocol.resolve()
    if not source_protocol_path.is_file():
        raise FileNotFoundError(f"source protocol is missing: {source_protocol_path}")
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    source_models = source_protocol.get("tested_models") or {}
    if bank["tested_agent_model"] not in set(source_models.values()):
        raise ValueError("source protocol does not contain the bank's tested agent")
    preflight["execution_models"]["evaluator"] = source_protocol.get(
        "evaluator_model", preflight["execution_models"]["evaluator"]
    )
    preflight["evaluation_policy"]["evaluator_model"] = preflight["execution_models"]["evaluator"]
    preflight["execution_models"]["evaluation_strategy"] = source_protocol.get(
        "evaluation_strategy", "single"
    )
    preflight["execution_models"]["secondary_evaluator"] = source_protocol.get(
        "secondary_evaluator_model"
    )
    preflight["evaluation_policy"]["evaluation_strategy"] = preflight[
        "execution_models"
    ]["evaluation_strategy"]
    preflight["evaluation_policy"]["secondary_evaluator_model"] = preflight[
        "execution_models"
    ]["secondary_evaluator"]
    evaluation_strategy = preflight["execution_models"]["evaluation_strategy"]
    preflight["evaluation_policy"].update({
        "semantic_evaluations_per_task": 2 if evaluation_strategy == "2plus1" else 1,
        "maximum_semantic_evaluations_per_task": 3 if evaluation_strategy == "2plus1" else 1,
        "double_evaluation": evaluation_strategy == "2plus1",
        "disagreement_test": evaluation_strategy == "2plus1",
        "tiebreak_policy": (
            "one primary tie-break when the two initial valid votes disagree"
            if evaluation_strategy == "2plus1" else "none"
        ),
        "malformed_or_transport_failure": "retry the invalid vote; unresolved remains pass=null",
    })
    if source_protocol.get("recent_memory_token_budget") is not None:
        preflight["naiverag_execution"] = {
            "recent_memory_token_budget": source_protocol["recent_memory_token_budget"],
            "older_memory_token_budget": source_protocol["older_memory_token_budget"],
            "tested_agent_max_output_tokens": source_protocol["tested_agent_max_output_tokens"],
            "common_prompt_sha256": source_protocol["common_prompt_sha256"],
        }
    preflight["source_protocol"] = {
        "path": str(source_protocol_path),
        "protocol_sha256": source_protocol.get("protocol_sha256"),
    }
    preflight["target_selection"] = {
        "method": "full_population_all_users; no performance-based target subsampling",
        "selection_audit": None,
    }
    preflight["selected_target_persona_ids"] = personas
    preflight["targets"] = [
        {
            "persona_id": persona_id,
            "family_id": persona_id.split("_", 1)[0],
            "candidate_persona_ids": {
                "all_user": [candidate for candidate in personas if candidate != persona_id]
            },
            "lifelong_baseline": {
                "summary_path": str(args.model_dir.resolve() / persona_id / "summary.json"),
                "task_results_path": str(args.model_dir.resolve() / persona_id / "task_results.jsonl"),
            },
        }
        for persona_id in personas
    ]
    preflight["conditions"] = [{
        "condition_id": "all_user_k_2",
        "candidate_mode": "all_user",
        "peer_k": 2,
        "peer_source_record_filter": source_filter,
    }]
    preflight["checkpoint_policy"] = {
        "first_pause_after_task_runs": 0,
        "unit": "disabled_for_explicit_full_population_rapid_run",
        "requires_explicit_continue": False,
        "pilot_lifelines": [],
    }
    preflight["target_persona_count"] = len(personas)
    preflight["condition_count"] = 1
    preflight["planned_user_lifeline_runs"] = len(personas)
    preflight["planned_task_runs"] = len(personas) * 50
    preflight["planned_semantic_evaluator_results"] = len(personas) * 50
    preflight["rapid_population_protocol"] = {
        "candidate_mode": "all_user",
        "peer_k": 2,
        "peer_source_record_filter": source_filter,
        "target_persona_count": 20,
        "parallel_lifeline_limit": 20,
        "relay_key_assignment": "configured tested-agent credentials",
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"preflight already exists: {output}")
    output.write_text(json.dumps(preflight, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"preflight_path": str(output), "planned_task_runs": preflight["planned_task_runs"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

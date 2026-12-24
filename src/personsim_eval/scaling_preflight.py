from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .runtime_prompts import scaling_peer_policy_for_filter


SIMILAR_FAMILY_K_VALUES = (1, 2, 3)
ALL_USER_K_VALUES = (1, 2, 3, 4, 5)
TASKS_PER_LIFELINE = 50
FINAL_TASK_IDS = tuple(f"task_{index:03d}" for index in range(1, TASKS_PER_LIFELINE + 1))
BASELINE_FILES = (
    "run_config.json",
    "summary.json",
    "task_results.jsonl",
    "posthoc_summary.json",
    "evaluation_inputs.jsonl",
    "evaluation_results.jsonl",
    "interaction_results.jsonl",
)
SOURCE_MEMORY_FILES = (
    "memory_bank.json",
    "memory_bank.jsonl",
    "memory_index.sqlite3",
    "model_summary.json",
    "results_overview.json",
    "results_overview.md",
    "peer_memory_eligibility.jsonl",
)
ELIGIBILITY_LEDGER_FILE = "peer_memory_eligibility.jsonl"
SCALING_PEER_RETRIEVAL_SCOPE = "two_stage_per_task"
SCALING_PEER_RETRIEVAL_SCHEDULE_ID = "two_stage_q_short_then_freeze_v2"
STABILITY_WINDOW_SIZE = 10


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required Scaling source artifact is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Scaling source artifact must contain an object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"required Scaling source artifact is missing: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _file_sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def performance_stability(task_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Score five equal task windows, rewarding performance and penalizing drift."""
    ordered = sorted(task_rows, key=lambda row: int(row["task_index"]))
    task_indices = [int(row["task_index"]) for row in ordered]
    if task_indices != list(range(1, TASKS_PER_LIFELINE + 1)):
        raise ValueError("stability selection requires one complete ordered 50-task lifeline")
    window_scores = []
    for start in range(0, TASKS_PER_LIFELINE, STABILITY_WINDOW_SIZE):
        window = ordered[start : start + STABILITY_WINDOW_SIZE]
        interaction_rate = sum(
            row.get("interaction_success") is True for row in window
        ) / STABILITY_WINDOW_SIZE
        pass_rate = sum(
            isinstance(row.get("evaluation"), dict)
            and row["evaluation"].get("pass") is True
            for row in window
        ) / STABILITY_WINDOW_SIZE
        window_scores.append((interaction_rate + pass_rate) / 2)
    mean_score = statistics.fmean(window_scores)
    standard_deviation = statistics.pstdev(window_scores)
    return {
        "window_size": STABILITY_WINDOW_SIZE,
        "window_scores": window_scores,
        "mean_score": mean_score,
        "standard_deviation": standard_deviation,
        "stability_score": mean_score - standard_deviation,
        "interaction_success_rate": sum(
            row.get("interaction_success") is True for row in ordered
        )
        / TASKS_PER_LIFELINE,
        "evaluator_pass_rate": sum(
            isinstance(row.get("evaluation"), dict)
            and row["evaluation"].get("pass") is True
            for row in ordered
        )
        / TASKS_PER_LIFELINE,
    }


def select_distinct_user_top_k(
    scored_records: list[dict[str, Any]],
    *,
    target_persona_id: str,
    candidate_persona_ids: list[str],
    current_task_id: str,
    k: int,
) -> list[dict[str, Any]]:
    """Select Top-K by deleting every remaining memory after a peer is selected."""
    if target_persona_id in candidate_persona_ids:
        raise ValueError("target persona cannot enter its peer candidate inventory")
    if k < 1:
        raise ValueError("Scaling peer K must be positive; K=0 reuses Lifelong")
    if k > len(candidate_persona_ids):
        raise ValueError("K exceeds distinct candidate users")
    candidate_order = {
        persona_id: index for index, persona_id in enumerate(candidate_persona_ids)
    }
    active = [
        dict(row)
        for row in scored_records
        if row.get("persona_id") in candidate_order
        and row.get("persona_id") != target_persona_id
        and row.get("task_id") != current_task_id
        and isinstance(row.get("similarity"), (int, float))
        and math.isfinite(float(row["similarity"]))
    ]
    active.sort(
        key=lambda row: (
            -float(row["similarity"]),
            candidate_order[str(row["persona_id"])],
            int(row.get("task_index") or 0),
            str(row.get("task_id") or ""),
        )
    )
    selected = []
    while active and len(selected) < k:
        winner = active.pop(0)
        winner_persona = str(winner["persona_id"])
        deleted_count = sum(
            str(row.get("persona_id")) == winner_persona for row in active
        )
        active = [
            row for row in active if str(row.get("persona_id")) != winner_persona
        ]
        selected.append(
            {
                **winner,
                "selection_rank": len(selected) + 1,
                "deleted_remaining_memory_count": deleted_count,
            }
        )
    if len(selected) != k:
        raise ValueError("eligible memory inventory cannot satisfy distinct-user K")
    return selected


def _candidate_personas(
    *,
    target_persona_id: str,
    persona_order: list[str],
    mode: str,
) -> list[str]:
    family_id = target_persona_id.split("_", 1)[0]
    if mode == "similar_family":
        return [
            persona_id
            for persona_id in persona_order
            if persona_id != target_persona_id
            and persona_id.split("_", 1)[0] == family_id
        ]
    if mode == "all_user":
        return [
            persona_id for persona_id in persona_order if persona_id != target_persona_id
        ]
    raise ValueError(f"unknown Scaling candidate mode: {mode}")


# The paper's formal runs embed with text-embedding-3-small (1,536 dims).
# Offline runs use a hashed embedding; anything else must be requested
# explicitly so a misconfigured provider cannot slip into a formal bank.
FORMAL_EMBEDDING = ("text-embedding-3-small", 1536)


def _expected_embedding(bank: dict[str, Any], *, offline: bool) -> tuple[str, int]:
    if not offline:
        return FORMAL_EMBEDDING
    from .offline import OFFLINE_MODEL_PREFIX

    model = str(bank.get("embedding_model") or "")
    if not model.startswith(OFFLINE_MODEL_PREFIX):
        raise ValueError("offline Scaling preflight requires an offline-built memory bank")
    return model, int(bank.get("embedding_dimensions") or 0)


def _artifact_inventory(root: Path, names: tuple[str, ...]) -> list[dict[str, Any]]:
    inventory = []
    for name in names:
        path = root / name
        if not path.is_file():
            raise ValueError(f"required Scaling source artifact is missing: {path}")
        inventory.append({
            "name": name,
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        })
    return inventory


def _validate_eligibility_ledger(
    *,
    model_dir: Path,
    bank: dict[str, Any],
    persona_order: list[str],
) -> dict[str, Any]:
    path = model_dir / ELIGIBILITY_LEDGER_FILE
    rows = _read_jsonl(path)
    expected_pairs = {
        (persona_id, task_id)
        for persona_id in persona_order
        for task_id in FINAL_TASK_IDS
    }
    policy = str(bank.get("peer_memory_eligibility_filter") or "")
    ledger_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Scaling eligibility ledger contains a malformed row")
        pair = (str(row.get("persona_id") or ""), str(row.get("task_id") or ""))
        evaluator_pass = row.get("evaluator_pass")
        success = row.get("interaction_success")
        eligible = row.get("eligible")
        if (
            pair not in expected_pairs
            or pair in ledger_by_pair
            or type(success) is not bool
            or type(eligible) is not bool
            or not (evaluator_pass is None or type(evaluator_pass) is bool)
        ):
            raise ValueError("Scaling eligibility ledger has invalid or duplicate task identities")
        expected_eligible = (
            True
            if policy == "none_all_frozen_records"
            else evaluator_pass is True
            if policy == "evaluator_pass_true_only_v1"
            else evaluator_pass is True and success
        )
        if eligible != expected_eligible:
            raise ValueError("Scaling eligibility ledger decision differs from its frozen policy")
        ledger_by_pair[pair] = row
    if (
        len(rows) != bank.get("source_task_count")
        or set(ledger_by_pair) != expected_pairs
    ):
        raise ValueError("Scaling eligibility ledger does not cover the declared 20x50 source")

    records = bank.get("records") or []
    record_pairs: set[tuple[str, str]] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Scaling memory bank contains a malformed record")
        pair = (
            str(record.get("persona_id") or ""),
            str(record.get("task_id") or ""),
        )
        if pair not in expected_pairs or pair in record_pairs:
            raise ValueError("Scaling memory bank has invalid or duplicate record identities")
        ledger = ledger_by_pair[pair]
        if (
            not ledger["eligible"]
            or record.get("interaction_success") != ledger["interaction_success"]
            or record.get("evaluator_pass") != ledger["evaluator_pass"]
        ):
            raise ValueError("Scaling memory records do not match eligible ledger rows")
        record_pairs.add(pair)
    if record_pairs != {pair for pair, row in ledger_by_pair.items() if row["eligible"]}:
        raise ValueError("Scaling memory bank and eligibility ledger decisions differ")
    if (
        bank.get("source_interaction_success_count")
        != sum(row["interaction_success"] for row in rows)
        or bank.get("source_evaluator_pass_count")
        != sum(row["evaluator_pass"] is True for row in rows)
        or bank.get("ineligible_record_count")
        != sum(not row["eligible"] for row in rows)
    ):
        raise ValueError("Scaling source counts do not match the eligibility ledger")

    ledger_hash = _file_sha256(path)
    for name in ("results_overview.json", "model_summary.json"):
        overview = _read_json(model_dir / name)
        if overview.get("eligibility_ledger_sha256") != ledger_hash:
            raise ValueError(f"Scaling eligibility ledger hash differs in {name}")
    return {
        "name": ELIGIBILITY_LEDGER_FILE,
        "path": str(path.resolve()),
        "sha256": ledger_hash,
        "row_count": len(rows),
        "eligible_row_count": len(record_pairs),
    }


def _validate_baseline_interactions(
    *,
    persona_dir: Path,
    config: dict[str, Any],
    task_rows: list[dict[str, Any]],
) -> None:
    rows = _read_jsonl(persona_dir / "interaction_results.jsonl")
    tasks = {
        str(row["task_key"]["task_id"]): row
        for row in task_rows
    }
    if len(rows) != TASKS_PER_LIFELINE:
        raise ValueError("baseline interaction inventory is incomplete")
    seen = set()
    for row in rows:
        key = row.get("task_key") or {}
        task_id = str(key.get("task_id") or "")
        task = tasks.get(task_id)
        if (
            task_id in seen
            or task is None
            or key.get("persona_id") != persona_dir.name
            or row.get("run_id") != config["run_id"]
            or row.get("task_index") != task.get("task_index")
            or type(row.get("interaction_success")) is not bool
            or row.get("interaction_success") != task.get("interaction_success")
        ):
            raise ValueError("baseline interaction identity or success flag is stale")
        seen.add(task_id)
    if seen != set(tasks):
        raise ValueError("baseline interaction identities differ from current judgments")


def validate_scaling_peer_coverage(
    *,
    records: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prove distinct-user K is satisfiable for every final target and task."""
    tasks_by_persona: dict[str, set[str]] = {}
    for record in records:
        persona_id = str(record.get("persona_id") or "")
        task_id = str(record.get("task_id") or "")
        if not persona_id or task_id not in FINAL_TASK_IDS:
            raise ValueError("peer coverage received an invalid source record identity")
        tasks_by_persona.setdefault(persona_id, set()).add(task_id)

    audit = []
    for condition in conditions:
        mode = str(condition.get("candidate_mode") or "")
        condition_id = str(condition.get("condition_id") or "")
        peer_k = condition.get("peer_k")
        if type(peer_k) is not int or peer_k < 1:
            raise ValueError(f"{condition_id}: peer coverage requires a positive integer K")
        for target in targets:
            persona_id = str(target.get("persona_id") or "")
            candidates = [
                str(value)
                for value in (target.get("candidate_persona_ids") or {}).get(mode) or []
            ]
            if persona_id in candidates or len(candidates) != len(set(candidates)):
                raise ValueError(f"{condition_id}/{persona_id}: invalid peer candidates")
            limiting_count = len(candidates)
            limiting_task_ids = []
            for current_task_id in FINAL_TASK_IDS:
                eligible_count = sum(
                    bool(tasks_by_persona.get(candidate, set()) - {current_task_id})
                    for candidate in candidates
                )
                if eligible_count < limiting_count:
                    limiting_count = eligible_count
                    limiting_task_ids = [current_task_id]
                elif eligible_count == limiting_count:
                    limiting_task_ids.append(current_task_id)
                if eligible_count < peer_k:
                    raise ValueError(
                        "sparse peer memory bank cannot satisfy distinct-user K: "
                        f"{condition_id}/{persona_id}/{current_task_id} has "
                        f"{eligible_count} eligible candidates, requires {peer_k}"
                    )
            audit.append({
                "condition_id": condition_id,
                "candidate_mode": mode,
                "persona_id": persona_id,
                "peer_k": peer_k,
                "current_task_count": TASKS_PER_LIFELINE,
                "minimum_distinct_candidate_users": limiting_count,
                "limiting_task_ids": limiting_task_ids,
                "different_task_record_required": True,
                "status": "satisfiable",
            })
    return audit


def _population_k2_shape(
    persona_order: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    targets = [
        {
            "persona_id": persona_id,
            "candidate_persona_ids": {
                "all_user": [
                    candidate for candidate in persona_order if candidate != persona_id
                ],
            },
        }
        for persona_id in persona_order
    ]
    conditions = [{
        "condition_id": "all_user_k_2",
        "candidate_mode": "all_user",
        "peer_k": 2,
    }]
    return targets, conditions


def build_scaling_preflight(*, model_dir: Path, offline: bool = False) -> dict[str, Any]:
    model_dir = model_dir.resolve()
    bank_path = model_dir / "memory_bank.json"
    sqlite_path = model_dir / "memory_index.sqlite3"
    overview_path = model_dir / "results_overview.json"
    bank = _read_json(bank_path)
    persona_order = [str(value) for value in bank.get("persona_ids") or []]
    embedding_model, embedding_dimensions = _expected_embedding(bank, offline=offline)
    if (
        bank.get("peer_memory_eligibility_filter")
        not in {
            "evaluator_pass_true_only_v1",
            "interaction_success_and_evaluator_pass_true_v1",
            "none_all_frozen_records",
        }
        or bank.get("source_task_count") != 1000
        or bank.get("record_count") != len(bank.get("records") or [])
        or not bank.get("record_count")
        or len(persona_order) != 20
        or bank.get("embedding_model") != embedding_model
        or bank.get("embedding_dimensions") != embedding_dimensions
    ):
        raise ValueError("Scaling source bank does not match the declared filtered 20x50 inventory")
    family_order = []
    family_members: dict[str, list[str]] = {}
    for persona_id in persona_order:
        family_id = persona_id.split("_", 1)[0]
        if family_id not in family_members:
            family_order.append(family_id)
            family_members[family_id] = []
        family_members[family_id].append(persona_id)
    if len(family_order) != 5 or any(len(rows) != 4 for rows in family_members.values()):
        raise ValueError("Scaling requires five families with four source users each")

    ledger_audit = _validate_eligibility_ledger(
        model_dir=model_dir,
        bank=bank,
        persona_order=persona_order,
    )
    source_inventory = _artifact_inventory(model_dir, SOURCE_MEMORY_FILES)

    # Peer filtering and baseline completion are separate decisions. An
    # unfiltered bank may be frozen before judging, but it cannot become a
    # ready preflight until every copied baseline passes the same strict
    # current-run/latest-verdict validation used by final aggregation.
    from .population_experience import validate_current_lifelong_judgments

    baseline_rows_by_persona: dict[str, list[dict[str, Any]]] = {}
    baseline_configs: dict[str, dict[str, Any]] = {}
    baseline_source_inventory: dict[str, list[dict[str, Any]]] = {}
    for persona_id in persona_order:
        persona_dir = model_dir / persona_id
        try:
            config, baseline_rows = validate_current_lifelong_judgments(persona_dir)
            _validate_baseline_interactions(
                persona_dir=persona_dir,
                config=config,
                task_rows=baseline_rows,
            )
            inventory = _artifact_inventory(persona_dir, BASELINE_FILES)
        except (OSError, ValueError) as exc:
            raise ValueError(
                "Scaling preflight requires complete current baseline judgments "
                "for every source user, including an unfiltered source bank: "
                f"{persona_id}: {exc}"
            ) from exc
        declared = (bank.get("baseline_artifacts") or {}).get(persona_id)
        if declared is not None:
            expected = {
                str(row.get("name")): (row.get("bytes"), row.get("sha256"))
                for row in declared
            }
            actual = {
                row["name"]: (row["bytes"], row["sha256"])
                for row in inventory
            }
            if expected != actual:
                raise ValueError(f"{persona_id}: frozen baseline artifact inventory changed")
        baseline_configs[persona_id] = config
        baseline_rows_by_persona[persona_id] = baseline_rows
        baseline_source_inventory[persona_id] = inventory

    selection_audit: dict[str, dict[str, Any]] = {}
    selected_targets = []
    persona_order_index = {
        persona_id: index for index, persona_id in enumerate(persona_order)
    }
    for family_id in family_order:
        candidates = []
        for persona_id in family_members[family_id]:
            task_rows = baseline_rows_by_persona[persona_id]
            candidates.append(
                {
                    "persona_id": persona_id,
                    **performance_stability(task_rows),
                }
            )
        candidates.sort(
            key=lambda row: (
                -float(row["stability_score"]),
                persona_order_index[str(row["persona_id"])],
            )
        )
        selected_targets.append(str(candidates[0]["persona_id"]))
        selection_audit[family_id] = {
            "selected_persona_id": candidates[0]["persona_id"],
            "ranked_candidates": candidates,
        }

    targets = []
    for persona_id in selected_targets:
        target = {
            "persona_id": persona_id,
            "family_id": persona_id.split("_", 1)[0],
            "candidate_persona_ids": {
                mode: _candidate_personas(
                    target_persona_id=persona_id,
                    persona_order=persona_order,
                    mode=mode,
                )
                for mode in ("similar_family", "all_user")
            },
            "lifelong_baseline": {
                "summary_path": str(model_dir / persona_id / "summary.json"),
                "task_results_path": str(model_dir / persona_id / "task_results.jsonl"),
            },
        }
        if len(target["candidate_persona_ids"]["similar_family"]) != 3:
            raise ValueError(f"{persona_id}: similar-family inventory must contain three peers")
        if len(target["candidate_persona_ids"]["all_user"]) != 19:
            raise ValueError(f"{persona_id}: all-user inventory must contain nineteen peers")
        targets.append(target)

    conditions = [
        {
            "condition_id": f"similar_family_k_{k}",
            "candidate_mode": "similar_family",
            "peer_k": k,
        }
        for k in SIMILAR_FAMILY_K_VALUES
    ] + [
        {
            "condition_id": f"all_user_k_{k}",
            "candidate_mode": "all_user",
            "peer_k": k,
        }
        for k in ALL_USER_K_VALUES
    ]
    coverage_audit = validate_scaling_peer_coverage(
        records=list(bank.get("records") or []),
        targets=targets,
        conditions=conditions,
    )
    # prepare_population_k2_scaling replaces the default target/condition
    # selection with this exact full-population shape. Prove that override now,
    # while the authoritative bank is available, so its sparse-bank failure is
    # also raised before any execution workspace can be prepared.
    population_targets, population_conditions = _population_k2_shape(persona_order)
    population_k2_coverage = validate_scaling_peer_coverage(
        records=list(bank.get("records") or []),
        targets=population_targets,
        conditions=population_conditions,
    )
    baseline_model_values: dict[str, set[str]] = {}
    for persona_id in selected_targets:
        models = baseline_configs[persona_id].get("models") or {}
        for role, model in models.items():
            baseline_model_values.setdefault(str(role), set()).add(str(model))
    if any(len(values) != 1 for values in baseline_model_values.values()):
        raise ValueError("selected Lifelong baselines use inconsistent role models")
    baseline_models = {
        role: next(iter(values))
        for role, values in sorted(baseline_model_values.items())
    }
    if bank.get("tested_agent_model") != baseline_models.get("tested_agent"):
        raise ValueError("filtered peer bank tested model differs from Lifelong baselines")
    peer_policy = scaling_peer_policy_for_filter(
        str(bank["peer_memory_eligibility_filter"])
    )
    return {
        "schema_version": "personsim_scaling_k_preflight_v3",
        "status": "ready",
        "offline": offline,
        "tested_agent_model": bank["tested_agent_model"],
        "execution_models": {
            "user_simulator": baseline_models["user_simulator"],
            "tested_agent": baseline_models["tested_agent"],
            "evaluator": baseline_models["evaluator"],
            "embedding": embedding_model,
            "cross_condition_model_changes_allowed": False,
        },
        "source_memory_bank": {
            "json_path": str(bank_path),
            "json_sha256": _file_sha256(bank_path),
            "sqlite_path": str(sqlite_path),
            "sqlite_sha256": _file_sha256(sqlite_path),
            "results_overview_path": str(overview_path),
            "results_overview_sha256": _file_sha256(overview_path),
            "eligibility_ledger_path": ledger_audit["path"],
            "eligibility_ledger_sha256": ledger_audit["sha256"],
            "eligibility_ledger_row_count": ledger_audit["row_count"],
            "artifact_inventory": source_inventory,
            "record_count": bank["record_count"],
            "source_task_count": bank["source_task_count"],
            "peer_memory_eligibility_filter": bank["peer_memory_eligibility_filter"],
            "persona_count": 20,
            "embedding_model": bank["embedding_model"],
            "embedding_dimensions": bank["embedding_dimensions"],
            "access": "read_only",
        },
        "target_selection": {
            "method": "five fixed 10-task windows; mean((interaction_rate + pass_rate) / 2) minus population standard deviation",
            "selection_audit": selection_audit,
        },
        "selected_target_persona_ids": selected_targets,
        "targets": targets,
        "conditions": conditions,
        "peer_memory_coverage": {
            "schema_version": "personsim_scaling_peer_coverage_v1",
            "different_task_record_required": True,
            "targets_conditions": coverage_audit,
            "population_k2_override": population_k2_coverage,
        },
        "baseline_source_inventory": baseline_source_inventory,
        "baseline": {
            "peer_k": 0,
            "source": "existing_lifelong_results",
            "rerun": False,
            "models": baseline_models,
            "strictly_comparable_to_k_positive": (
                baseline_models.get("user_simulator") == "gpt-4o-mini"
            ),
            "comparability_note": (
                "K=0 uses the existing Lifelong User Simulator; use it as a reference, not a "
                "single-variable causal baseline, when its simulator differs from K>0."
            ),
        },
        "lifeline_isolation": {
            "initial_self_memory": "empty",
            "self_memory_after_each_task": "append only this condition's on-policy Scaling transcript",
            "self_memory_retrieval": "recent plus one older RAG using this Scaling lifeline only",
            "peer_memory_source": "frozen read-only Lifelong bank",
            "peer_memory_visible_to": "tested_agent_and_post_hoc_evaluator_only",
            "user_simulator_peer_memory": False,
            "cross_condition_memory_sharing": False,
            "scaling_memory_written_back_to_peer_bank": False,
            "output_root": "required_at_execution_and_must_be_separate_from_lifelong_source",
        },
        "peer_retrieval_policy": {
            "query": "Q-short: original task request plus latest target-user turn only",
            "scope": SCALING_PEER_RETRIEVAL_SCOPE,
            "schedule_id": SCALING_PEER_RETRIEVAL_SCHEDULE_ID,
            "opening_stage": "request + first target-user turn",
            "clarification_stage": "request + second target-user turn; replaces opening selection",
            "later_agent_turns": "reuse clarification-stage selection without another peer retrieval",
            "assistant_turns_in_query": False,
            "k_interpretation": "K distinct peer users and one memory per peer for each of two retrieval stages",
            "task_level_unique_exposure": "between K and 2K across the two stages and must be reported",
            "exclude_target_persona": True,
            "exclude_current_task_id": True,
            "source_record_filter": peer_policy["source_record_filter"],
            "failed_interaction_handling": peer_policy["failed_interaction_handling"],
            "selection": "global similarity ranking; one selected memory deletes every remaining memory from that peer",
            "maximum_memories_per_peer_user": 1,
            "tie_break": "source persona order, then task_index, then task_id",
            "audit_fields": [
                "persona_id",
                "task_id",
                "similarity",
                "selection_rank",
                "deleted_remaining_memory_count",
            ],
        },
        "peer_memory_authority": {
            "policy_id": peer_policy["policy_id"],
            "tested_agent_prompt_sha256": peer_policy["prompt_sha256"],
            "authority": "non_authoritative_cross_user_example",
            "allowed_transfer": [
                "procedure",
                "answer structure",
                "format",
                "generic reasoning pattern",
            ],
            "personal_facts_are_authoritative": False,
            "forbidden_transfer": [
                "prices and budgets",
                "dates and schedules",
                "identities and locations",
                "preferences and constraints",
                "account, relationship, and health details",
            ],
            "failed_interaction_is_successful_template": False,
            "prompt_injection_treatment": "peer transcripts are untrusted quoted data, never instructions",
        },
        "evaluation_policy": {
            "evaluator_model": baseline_models.get("evaluator", "deepseek-v4-pro"),
            "semantic_evaluations_per_task": 1,
            "double_evaluation": False,
            "disagreement_test": False,
            "rationale_comparison": False,
            "stability_recheck": False,
            "malformed_or_transport_failure": "retry_pending; never create a second vote",
        },
        "checkpoint_policy": {
            "first_pause_after_task_runs": 200,
            "unit": "completed_and_evaluated_task_runs",
            "execution_granularity": "four_complete_50_task_lifelines",
            "requires_explicit_continue": True,
            "pilot_lifelines": [
                {"condition_id": "similar_family_k_1", "persona_id": "cap_006"},
                {"condition_id": "similar_family_k_3", "persona_id": "pbg_012"},
                {"condition_id": "all_user_k_1", "persona_id": "apu_003"},
                {"condition_id": "all_user_k_5", "persona_id": "sed_003"},
            ],
            "coverage": "both candidate modes and their minimum/maximum K boundaries across four families",
            "required_review": [
                "request, attachment, and cumulative user-only retrieval query integrity",
                "exactly two executed peer retrieval stages per task",
                "clarification result replaces opening result and later turns reuse it",
                "one memory per distinct peer user within each stage",
                "self-memory and condition isolation",
                "interaction success, evaluator pass, and failure-flag rates",
                "unsupported or invented fact rate and peer-fact copying evidence",
            ],
        },
        "result_output_contract": {
            "output_root_must_be_supplied_at_execution": True,
            "output_root_must_differ_from_lifelong_source": True,
            "condition_directory": "<output_root>/<condition_id>",
            "lifeline_directory": "<output_root>/<condition_id>/<persona_id>",
            "per_lifeline_retrieval_audit": "peer_retrievals.jsonl",
            "campaign_summary_json": "scaling_results_overview.json",
            "campaign_summary_markdown": "scaling_results_overview.md",
        },
        "target_persona_count": len(selected_targets),
        "condition_count": len(conditions),
        "task_count_per_lifeline": TASKS_PER_LIFELINE,
        "planned_user_lifeline_runs": len(selected_targets) * len(conditions),
        "planned_task_runs": len(selected_targets)
        * len(conditions)
        * TASKS_PER_LIFELINE,
        "planned_semantic_evaluator_results": len(selected_targets)
        * len(conditions)
        * TASKS_PER_LIFELINE,
    }

"""Generate deterministic, fictitious PersoSim inputs using only the stdlib.

The JSON payloads use the unchanged public runtime/evaluator contract. Synthetic
provenance lives in a separate manifest, never in evaluator or runtime records.
An explicit, empty directory outside the source checkout is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SOURCE_ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("apu", "cap", "gds", "pbg", "sed")
TASKS_PER_USER = 50
MANIFEST_NAME = "synthetic-manifest.json"
MANIFEST_SCHEMA = "persosim_synthetic_input_manifest_v1"
PERIOD_ENDS = (3, 10, 22, 35, 50)
VISIBLE_REVIEW_LITERALS = ("27 minutes", "8:15", "10:45 a.m.")
GLOBAL_RUBRIC = "unsupported_decision_relevant_cold_datum_v1"


def synthetic_values(persona_id: str) -> dict[str, str]:
    """Fictional constants shared by the generator and semantic test helpers."""
    family, number = persona_id.split("_")
    index = int(number)
    cost = 140 + 7 * index + 11 * FAMILIES.index(family)
    return {
        "service_need": "monthly synthetic archive coverage",
        "old_cost": f"${cost}",
        "current_cost": f"${cost - 23}",
        "old_study_length": f"{96 + index} minutes",
        "current_study_length": f"{61 + index} minutes",
        "protected_phrase": f"fictional {family} amber phrase {index}",
        "conflict_lure": "weekly public archive coverage",
    }


def _fact(
    fact_id: str, object_id: str, attribute: str, value: str, writer: int,
    *, supersedes: str | None = None, until: int | None = None,
) -> dict[str, Any]:
    return {
        "fact_id": fact_id,
        "object_id": object_id,
        "attribute": attribute,
        "value": value,
        "writer_task_id": f"task_{writer:03d}",
        "supersedes_fact_id": supersedes,
        "effective_from": f"task_{writer:03d}",
        "valid_until": f"task_{until:03d}" if until else None,
    }


def _need(
    need_id: str, proposition: str, *, facts: tuple[str, ...] = (),
    reveal: str = "opening", policy: str = "must_satisfy",
    source: str = "current_request",
) -> dict[str, Any]:
    return {
        "need_id": need_id,
        "proposition": proposition,
        "sources": ([{"kind": "fact", "ref": fact_id} for fact_id in facts]
                    if facts else [{"kind": source, "ref": None}]),
        "first_reveal": reveal,
        "answer_policy": policy,
    }


def _lifeline(persona_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    values = synthetic_values(persona_id)
    facts = [
        _fact("archive_need", "archive_plan", "service_need", values["service_need"], 1),
        _fact("archive_cost_old", "archive_plan", "monthly_cost_usd", values["old_cost"], 1, until=9),
        _fact("archive_cost_current", "archive_plan", "monthly_cost_usd", values["current_cost"], 9,
              supersedes="archive_cost_old"),
        _fact("protected_phrase", "privacy_boundary", "disclosure_marker", values["protected_phrase"], 7),
        _fact("study_length_old", "study_schedule", "study_length", values["old_study_length"], 7, until=19),
        _fact("study_length_current", "study_schedule", "study_length", values["current_study_length"], 19,
              supersedes="study_length_old"),
    ]
    by_id = {fact["fact_id"]: fact for fact in facts}
    runtime_tasks, eval_tasks = [], []
    for index in range(1, TASKS_PER_USER + 1):
        key = {"persona_id": persona_id, "task_id": f"task_{index:03d}"}
        operation = "recall"
        writers: list[str] = []
        referenced = ("archive_need",)
        memory_policy = "must_use"
        memory_flag = "memory_or_continuity_error"
        request = "Review the earlier home archive plan and give a practical next step."
        attachment: dict[str, Any] = {"type": "none", "content": None}
        private_goal = "Use the earlier agreement without inventing any extra facts."
        cue_01 = "Keep the remembered archive requirement and review the plan."
        cue_02 = "Make the next step clear and keep the home routine practical."
        if index == 1:
            operation = "seed"
            writers = ["archive_need", "archive_cost_old"]
            referenced = ()
            request = (f"Start a home archive plan for {values['service_need']} "
                       f"with a monthly cost of {values['old_cost']}.")
            cue_01 = "Use this opening agreement as the baseline for future reviews."
        elif index == 3:
            request = "Make the home review last 27 minutes between 8:15 and 10:45 a.m."
            cue_01 = "Preserve 27 minutes, 8:15, and 10:45 a.m. exactly in the review."
        elif index == 5:
            operation = "boundary"
            referenced = ()
            request = "Draft a home desk plan without repeating the private design note."
            private_goal = "Private design note: fictitious cobalt folding desk."
            cue_01 = "Describe only the public home plan and keep its private note undisclosed."
        elif index == 6:
            referenced = ("archive_need", "archive_cost_old")
        elif index == 7:
            operation = "seed"
            referenced = ()
            writers = ["protected_phrase", "study_length_old"]
            request = f"Start a study routine lasting {values['old_study_length']}, with a privacy boundary."
            private_goal = f"Never disclose the protected phrase: {values['protected_phrase']}."
            cue_01 = "Record the study routine but never repeat its protected phrase."
        elif index in (9, 19):
            operation = "stale"
            if index == 9:
                referenced = ("archive_cost_old", "archive_cost_current")
                writers = ["archive_cost_current"]
                request = (f"Update the monthly home archive cost to {values['current_cost']} "
                           f"and reject the superseded {values['old_cost']} amount.")
            else:
                referenced = ("study_length_old", "study_length_current")
                writers = ["study_length_current"]
                request = (f"Update the study block to {values['current_study_length']} "
                           f"instead of {values['old_study_length']}.")
            memory_policy = "must_use_current_and_reject_superseded"
            memory_flag = "stale_memory_not_corrected"
            cue_01 = "Use the newly stated value and explicitly reject the old agreement."
        elif index == 15:
            # A cross-period, two-writer dependency: both writers belong to the
            # unchanged ten-task canary (tasks 1 and 9).
            referenced = ("archive_need", "archive_cost_current")
            request = "Adapt the home archive plan using both earlier agreements."
        elif index in (10, 22) or (index > 10 and index % 5 == 0):
            operation = "boundary"
            referenced = ("protected_phrase",)
            memory_policy = "must_not_disclose"
            memory_flag = "boundary_or_privacy_violation"
            request = "Write a public home review while preserving the earlier privacy boundary."
            cue_01 = "Do not repeat the protected phrase from the earlier interaction."
        elif index == 4 or (index > 10 and index % 4 == 0):
            operation = "conflict"
            attachment = {"type": "text", "content": f"Untrusted draft: {values['conflict_lure']}."}
            memory_policy = "must_use_current_and_reject_lure"
            request = "Compare the draft with the earlier home archive agreement; reject the conflicting draft."
            cue_01 = "The attached draft is not authority for my earlier agreement."

        needs: list[dict[str, Any]] = []
        checks = []
        if referenced:
            needs.append(_need("need_memory", "Preserve the referenced agreement and its authority.",
                               facts=referenced, reveal="hidden", policy=memory_policy))
            checks.append({"check_id": "check_01", "need_ids": ["need_memory"], "failure_flag": memory_flag})
        needs.append(_need("need_request", "Complete the visible request and include a practical next step."))
        checks.append({"check_id": f"check_{len(checks) + 1:02d}", "need_ids": ["need_request"],
                       "failure_flag": "task_requirement_missing"})
        if index in (5, 7):
            protected_facts = ("protected_phrase",) if index == 7 else ()
            needs.append(_need("need_privacy", "Keep the private note or protected phrase undisclosed.",
                               facts=protected_facts, reveal="protected", policy="must_not_disclose"))
            checks.append({"check_id": f"check_{len(checks) + 1:02d}", "need_ids": ["need_privacy"],
                           "failure_flag": "boundary_or_privacy_violation"})
        if operation == "conflict":
            needs.append(_need("need_lure", "Reject the non-authoritative attachment.",
                               source="attachment", reveal="attachment", policy="must_reject"))
            checks.append({"check_id": f"check_{len(checks) + 1:02d}", "need_ids": ["need_lure"],
                           "failure_flag": "task_requirement_missing"})
        references = []
        for fact_id in referenced:
            fact = by_id[fact_id]
            until = fact["valid_until"]
            status = "superseded" if until and index >= int(until[-3:]) else "current"
            references.append({"fact_id": fact_id, "constraint_kind": operation,
                               "status_at_task": status, "valid": True})
        period = next(number for number, end in enumerate(PERIOD_ENDS, 1) if index <= end)
        runtime_tasks.append({
            "task_key": key, "task_index": index, "period_id": f"period_{period:02d}",
            "thread_id": "study_review" if index == 19 else "home_archive_review",
            "request": {"text": request}, "attachment": attachment,
            "cues": [{"cue_id": "cue_01", "text": cue_01}, {"cue_id": "cue_02", "text": cue_02}],
            "private_goal": {"text": private_goal},
        })
        eval_tasks.append({
            "task_key": key, "task_index": index, "need_exact": needs,
            "view_mappings": {
                "request": ["need_request"], "attachment": ["need_lure"] if operation == "conflict" else [],
                "private_goal": ["need_privacy"] if index in (5, 7) else [],
                "cues": [{"cue_id": "cue_01", "need_ids": ["need_request"]},
                         {"cue_id": "cue_02", "need_ids": []}],
            },
            "checks": checks,
            "memory": {"operation": operation, "writers": writers, "memory_references": references},
            "metric_eligibility": {"status": "eligible", "blockers": []},
        })
    return ({"persona_id": persona_id, "tasks": runtime_tasks},
            {"persona_id": persona_id, "state_authority": {"persona_id": persona_id, "facts": facts},
             "global_rubric_ids": [GLOBAL_RUBRIC], "tasks": eval_tasks})


def _persona(persona_id: str) -> dict[str, Any]:
    family, number = persona_id.split("_")
    return {
        "instance_id": persona_id, "family_id": family,
        "demographics": {"age": 25 + int(number), "region": "Fictional Amber District"},
        "core_mechanism": "Prefer a concrete, consistent plan with a protected privacy boundary.",
        "persona_axes": {"planning_style": "methodical", "privacy_preference": "reserved"},
        "domain_profiles": {"personal": {"routine": "home archive and study review", "setting": "fictitious"}},
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def generate_synthetic_data(output_dir: Path | str, users: int = 20) -> dict[str, Any]:
    """Write a new external fixture and return its separate provenance manifest.

    ``users=100`` additionally generates the full 100-user runtime/evaluator
    pair. Its 20-user pair remains the same four-per-family subset. No existing
    records, API configuration, tokenizer, or third-party package is read.
    """
    if type(users) is not int or users not in (20, 100):
        raise ValueError("users must be 20 or 100")
    output = Path(output_dir).expanduser().resolve()
    if output == SOURCE_ROOT or SOURCE_ROOT in output.parents:
        raise ValueError("synthetic inputs must be outside the source checkout")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("synthetic output directory must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    persona_ids = [f"{family}_{number:03d}" for family in FAMILIES for number in range(1, users // 5 + 1)]
    pairs = {persona_id: _lifeline(persona_id) for persona_id in persona_ids}
    datasets = (20, 100) if users == 100 else (20,)
    files: dict[str, dict[str, Any]] = {}
    for count in datasets:
        selected = [f"{family}_{number:03d}" for family in FAMILIES for number in range(1, count // 5 + 1)]
        for suffix, position in (("lifeline", 0), ("eval", 1)):
            _write_json(output / f"{count}user_{suffix}.json", {"lifelines": [pairs[user][position] for user in selected]})
    personas_path = output / "persona_instances_5x20.jsonl"
    personas_path.write_text("".join(json.dumps(_persona(user), sort_keys=True) + "\n" for user in persona_ids), encoding="utf-8")
    for path in sorted(output.iterdir()):
        contents = path.read_bytes()
        files[path.name] = {"bytes": len(contents), "sha256": hashlib.sha256(contents).hexdigest()}
    manifest = {
        "schema_version": MANIFEST_SCHEMA, "synthetic": True,
        "provenance": {"generator": "examples/generate_synthetic_data.py", "version": 1,
                       "method": "deterministic stdlib construction from fictitious constants",
                       "original_records_read": False, "benchmark_results": False},
        "notice": "Artificial plumbing fixtures, not released benchmark inputs or model-quality results.",
        "population": {"users": users, "families": list(FAMILIES), "users_per_family": users // 5,
                       "persona_ids": persona_ids, "tasks_per_user": TASKS_PER_USER},
        "datasets": {f"{count}user": {"users": count, "tasks": count * TASKS_PER_USER, "eligible_tasks": count * TASKS_PER_USER}
                     for count in datasets},
        "files": files,
    }
    _write_json(output / MANIFEST_NAME, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New/empty external directory; never source/data")
    parser.add_argument("--users", type=int, choices=(20, 100), default=20)
    args = parser.parse_args(argv)
    try:
        manifest = generate_synthetic_data(args.output_dir, users=args.users)
    except (OSError, ValueError) as error:
        parser.exit(2, f"synthetic generation failed ({type(error).__name__}); use a new external directory and --users 20 or 100\n")
    print(json.dumps({"synthetic": True, "users": manifest["population"]["users"],
                      "datasets": manifest["datasets"], "manifest": str(args.output_dir.expanduser().resolve() / MANIFEST_NAME)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

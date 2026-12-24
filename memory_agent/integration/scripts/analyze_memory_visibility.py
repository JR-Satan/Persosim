"""Read-only post-hoc audit for provenance versus agent-visible facts.

This never opens or changes a native store.  It consumes frozen evaluator inputs
and produces protocol-neutral diagnostics for a campaign directory.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


NUMERIC = re.compile(r"\d")


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _required_facts(evaluator_input: dict[str, Any], check_id: str) -> list[dict[str, Any]]:
    for check in evaluator_input.get("checks") or []:
        if str(check.get("check_id")) != check_id:
            continue
        return [
            fact
            for need in check.get("needs") or []
            for fact in need.get("resolved_facts") or []
            if fact.get("fact_id") and fact.get("writer_task_id")
        ]
    return []


def analyze_campaign(campaign_root: Path, *, sample_limit: int = 50) -> dict[str, Any]:
    campaign_root = campaign_root.resolve()
    users = campaign_root / "users"
    if not users.is_dir():
        raise FileNotFoundError(f"campaign users directory is missing: {users}")
    run_id = campaign_root.name
    total_checks = total_writers = retrieved_writers = 0
    total_facts = visible_facts = total_numeric = visible_numeric = 0
    all_visible_checks = 0
    samples: list[dict[str, Any]] = []

    for user_root in sorted(path for path in users.iterdir() if path.is_dir()):
        inputs = user_root / "runtime" / run_id / "evaluation_inputs.jsonl"
        for row in _rows(inputs):
            evaluator_input = row.get("evaluator_input") or {}
            diagnostics = (evaluator_input.get("retrieval_diagnostics") or {}).get(
                "memory_checks"
            ) or {}
            visible_fact_ids = {
                str(fact.get("fact_id"))
                for fact in evaluator_input.get("retrieved_support_facts") or []
                if fact.get("fact_id")
            }
            for check_id, status in diagnostics.items():
                facts = _required_facts(evaluator_input, str(check_id))
                writers = [str(value) for value in status.get("required_writer_task_ids") or []]
                retrieved = [str(value) for value in status.get("retrieved_writer_task_ids") or []]
                total_checks += 1
                total_writers += len(writers)
                retrieved_writers += len(retrieved)
                total_facts += len(facts)
                visible = [fact for fact in facts if str(fact["fact_id"]) in visible_fact_ids]
                visible_facts += len(visible)
                numeric = [fact for fact in facts if NUMERIC.search(str(fact.get("value") or ""))]
                visible_numeric_rows = [
                    fact for fact in numeric if str(fact["fact_id"]) in visible_fact_ids
                ]
                total_numeric += len(numeric)
                visible_numeric += len(visible_numeric_rows)
                all_visible = bool(facts) and len(visible) == len(facts)
                all_visible_checks += int(all_visible)
                writer_hit = bool(writers) and set(writers).issubset(retrieved)
                if writer_hit and not all_visible and len(samples) < sample_limit:
                    samples.append(
                        {
                            "persona_id": evaluator_input.get("persona_id"),
                            "task_id": evaluator_input.get("task_id"),
                            "check_id": check_id,
                            "required_writer_task_ids": writers,
                            "visible_fact_ids": [str(fact["fact_id"]) for fact in visible],
                            "missing_facts": [
                                {
                                    "fact_id": fact["fact_id"],
                                    "writer_task_id": fact["writer_task_id"],
                                    "value": fact.get("value"),
                                }
                                for fact in facts
                                if str(fact["fact_id"]) not in visible_fact_ids
                            ],
                        }
                    )
    return {
        "schema_version": "personsim_memory_visibility_audit_v1",
        "campaign_root": str(campaign_root),
        "writer_provenance": {
            "required_writer_count": total_writers,
            "retrieved_required_writer_count": retrieved_writers,
            "required_writer_provenance_recall": (
                retrieved_writers / total_writers if total_writers else None
            ),
        },
        "fact_visibility": {
            "required_fact_count": total_facts,
            "visible_fact_count": visible_facts,
            "required_fact_visibility": visible_facts / total_facts if total_facts else None,
            "all_required_facts_visible_rate": (
                all_visible_checks / total_checks if total_checks else None
            ),
            "required_numeric_fact_count": total_numeric,
            "visible_numeric_fact_count": visible_numeric,
            "exact_numeric_fact_visibility": (
                visible_numeric / total_numeric if total_numeric else None
            ),
        },
        "writer_hit_fact_missing_samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-limit", type=int, default=50)
    args = parser.parse_args()
    if args.sample_limit < 1:
        raise ValueError("sample-limit must be positive")
    report = analyze_campaign(args.campaign_root, sample_limit=args.sample_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Small online canary for the updated formal Lifelong protocol.

This is a stability check. It uses the same roles, voting,
memory budget, and temperature as run_formal_main_experiments.sh while allowing
an expandable task horizon for resume testing.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

from personsim_eval.aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from personsim_eval.config import parse_markdown_api_config
from personsim_eval.models import EmbeddingSettings, RoleSettings
from personsim_eval.paths import DATA_DIR, configure_tokenizer_cache

configure_tokenizer_cache()

DS = "dashscope.deepseek-v4.1-flash-1017"
KIMI = "dashscope.kimi-k3.1-pro"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tested-agent-model", required=True)
    parser.add_argument("--api-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--persona-id", default="cap_002")
    parser.add_argument("--task-limit", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluation-workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.task_limit <= 50:
        raise ValueError("task-limit must be between 1 and 50")

    config = parse_markdown_api_config(args.api_config.resolve())
    pool = config["chatanywhere_pool"]
    deepseek = config["deepseek"]
    embedding = config.get("embedding") or {}
    roles = {
        "tested_agent": RoleSettings(
            role="tested_agent",
            model=args.tested_agent_model,
            temperature=0.0,
            max_output_tokens=4096,
            timeout_seconds=240,
            max_retries=2,
            api_key=pool["key_01"],
            base_url=pool["base_url"],
        ),
        "user_simulator": RoleSettings(
            role="user_simulator",
            model=DS,
            temperature=0.0,
            max_output_tokens=2048,
            timeout_seconds=150,
            max_retries=3,
            api_key=deepseek["api_key"],
            base_url=deepseek["base_url"],
        ),
        "evaluator": RoleSettings(
            role="evaluator",
            model=DS,
            temperature=0.0,
            max_output_tokens=32768,
            timeout_seconds=180,
            max_retries=2,
            response_format_json=True,
            api_key=deepseek["api_key"],
            base_url=deepseek["base_url"],
        ),
    }
    summary = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=args.output_root,
            run_id=args.run_id,
            persona_id=args.persona_id,
            task_ids=tuple(
                f"task_{index:03d}" for index in range(1, args.task_limit + 1)
            ),
            live=True,
            resume=args.resume,
            evaluation_workers=args.evaluation_workers,
            evaluation_strategy="2plus1",
            evaluator_secondary_model=KIMI,
        ),
        role_settings=roles,
        secondary_evaluator_settings=replace(roles["evaluator"], model=KIMI),
        embedding_settings=EmbeddingSettings(
            model=str(embedding.get("model") or "text-embedding-3-small"),
            timeout_seconds=int(embedding.get("timeout_seconds") or 90),
            max_retries=int(embedding.get("max_retries") or 4),
            api_key=str(embedding.get("api_key") or pool["key_01"]),
            base_url=str(embedding.get("base_url") or pool["base_url"]),
        ),
    ).run()
    output_dir = args.output_root.resolve() / args.run_id
    evaluations = [
        json.loads(line)
        for line in (output_dir / "evaluation_results.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    votes = [row["evaluation_voting"] for row in evaluations]
    report = {
        "status": summary["status"],
        "tested_agent": args.tested_agent_model,
        "user_simulator": DS,
        "judge_strategy": "2plus1",
        "tasks": summary["completed_task_count"],
        "evaluated": summary["evaluated_task_count"],
        "degraded": summary["degraded_task_count"],
        "judge_calls": sum(int(row["evaluation_call_count"]) for row in votes),
        "tiebreaks": sum(bool(row["tiebreak_called"]) for row in votes),
        "unresolved": sum(row["selected_vote"] is None for row in votes),
        "output_dir": str(output_dir),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

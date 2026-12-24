from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401  (adds memory_agent/ and src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401
from personsim_eval import paths as repo_paths  # noqa: E402
MEMORY_AGENT_ROOT = repo_paths.MEMORY_AGENT_ROOT

from personsim_eval.aggregate_runtime import load_aggregate_runtime

from integration.api_routing import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_SECONDARY_EVALUATOR_MODEL,
    DEFAULT_USER_SIMULATOR_MODEL,
    load_api_routing,
)
from integration.runtime_factory import build_condition_resources, build_task_metadata
from integration.native_runner import (
    NATIVE_MEMORY_BUDGET_SCOPE,
    NATIVE_MEMORY_TOKEN_BUDGET,
    NATIVE_OLDER_MEMORY_TOKEN_BUDGET,
    NATIVE_RECENT_MEMORY_TOKEN_BUDGET,
)
from integration.scaling_preflight import load_scaling_preflight


DEFAULT_API_CONFIG = (
    repo_paths.API_CONFIG_PATH
)


def _selected_personas(
    available: tuple[str, ...], requested: list[str] | None
) -> tuple[str, ...]:
    selected = tuple(requested or available)
    if not selected:
        raise ValueError("campaign requires at least one persona")
    if len(set(selected)) != len(selected):
        raise ValueError("campaign persona selection contains duplicates")
    unknown = [persona_id for persona_id in selected if persona_id not in available]
    if unknown:
        raise ValueError("unknown campaign personas: " + ", ".join(unknown))
    return selected


def _user_resume_mode(user_root: Path, requested: bool) -> bool:
    native_exists = (user_root / "native_store").is_dir()
    audit_exists = (user_root / "audit").is_dir()
    runtime_exists = (user_root / "runtime").exists()
    if not requested:
        return False
    if native_exists and audit_exists:
        return True
    if native_exists or audit_exists or runtime_exists:
        raise RuntimeError(
            f"{user_root.name}: incomplete resume state; runtime/native/audit disagree"
        )
    return False


def _jsonl_count(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def _user_is_complete(user_root: Path, *, run_id: str, expected_tasks: int) -> bool:
    summary_path = user_root / "runtime" / run_id / "summary.json"
    if not summary_path.is_file():
        return False
    try:
        summary_status = json.loads(
            summary_path.read_text(encoding="utf-8")
        ).get("status")
    except (OSError, json.JSONDecodeError):
        return False
    # Deferred runs complete the interaction phase without task_results.
    return (
        summary_status in {"complete", "run_complete"}
        and _jsonl_count(user_root / "audit" / "task_ledger.jsonl") == expected_tasks
        and (
            summary_status == "run_complete"
            or _jsonl_count(
                user_root / "runtime" / run_id / "task_results.jsonl"
            ) == expected_tasks
        )
    )


def _verify_completed_user_run_config(
    user_root: Path,
    *,
    run_id: str,
    setting: str,
    peer_k: int,
    scaling_preflight_schema_version: str | None,
    scaling_preflight_sha256: str | None,
) -> None:
    """A completed-user skip must retain the same native execution contract."""
    config_path = user_root / "runtime" / run_id / "run_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"{user_root.name}: completed user has no readable run_config.json"
        ) from error
    expected = {
        "setting": setting,
        "recent_memory_token_budget": NATIVE_RECENT_MEMORY_TOKEN_BUDGET,
        "older_memory_token_budget": NATIVE_OLDER_MEMORY_TOKEN_BUDGET,
        "memory_token_budget": NATIVE_MEMORY_TOKEN_BUDGET,
        "memory_budget_scope": NATIVE_MEMORY_BUDGET_SCOPE,
    }
    if setting == "scaling":
        expected.update(
            {
                "peer_k": peer_k,
                "scaling_preflight_schema_version": scaling_preflight_schema_version,
                "scaling_preflight_sha256": scaling_preflight_sha256,
            }
        )
    mismatches = [
        field for field, value in expected.items() if config.get(field) != value
    ]
    if mismatches:
        raise ValueError(
            f"{user_root.name}: completed user run_config mismatch: "
            + ", ".join(mismatches)
        )


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stage.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a sequential 20-user PersonSim native-memory campaign"
    )
    parser.add_argument(
        "--system",
        choices=("mem0", "a_mem", "structmem", "lightmem"),
        required=True,
    )
    parser.add_argument("--setting", choices=("lifelong", "scaling"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pool-manifest", type=Path)
    parser.add_argument("--scaling-preflight", type=Path)
    parser.add_argument("--peer-k", type=int, default=1)
    parser.add_argument("--task-limit", type=int, default=50)
    parser.add_argument("--persona-id", action="append", dest="persona_ids")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--api-config", type=Path, default=DEFAULT_API_CONFIG)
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
    if args.setting == "scaling" and args.pool_manifest is None:
        raise ValueError("Scaling requires --pool-manifest")
    if args.setting == "lifelong" and args.pool_manifest is not None:
        raise ValueError("Lifelong must not receive --pool-manifest")
    if args.setting == "scaling" and args.peer_k == 2 and args.scaling_preflight is None:
        raise ValueError("native Scaling K=2 requires --scaling-preflight")
    if args.scaling_preflight is not None and (
        args.setting != "scaling" or args.peer_k != 2
    ):
        raise ValueError("--scaling-preflight requires --setting scaling --peer-k 2")
    preflight_identity = {
        "peer_k": args.peer_k if args.setting == "scaling" else None,
        "scaling_preflight_schema_version": None,
        "scaling_preflight_sha256": None,
    }
    if args.scaling_preflight is not None:
        preflight_document, preflight_sha256 = load_scaling_preflight(
            args.scaling_preflight
        )
        preflight_identity.update(
            {
                "scaling_preflight_schema_version": preflight_document["schema_version"],
                "scaling_preflight_sha256": preflight_sha256,
            }
        )

    bundle = load_aggregate_runtime(args.data_dir.resolve())
    personas = _selected_personas(tuple(bundle.persona_ids), args.persona_ids)
    campaign_root = (
        args.output_root.resolve() / args.system / args.setting / args.run_id
    )
    manifest_path = campaign_root / "campaign_manifest.json"
    relay_slots = {
        persona_id: (index % 5) + 1 for index, persona_id in enumerate(personas)
    }
    manifest = {
        "schema_version": "personsim_memory_campaign_v1",
        "status": "running",
        "memory_system": args.system,
        "setting": args.setting,
        "run_id": args.run_id,
        "task_limit": args.task_limit,
        "persona_ids": list(personas),
        "relay_key_slots": relay_slots,
        "agent_model": args.agent_model,
        "evaluator_model": args.evaluator_model,
        "completed_users": [],
        **preflight_identity,
    }
    if args.resume:
        if not manifest_path.is_file():
            if campaign_root.exists() and any(campaign_root.iterdir()):
                raise RuntimeError("resume campaign is missing campaign_manifest.json")
        else:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            for field in (
                "memory_system",
                "setting",
                "run_id",
                "task_limit",
                "persona_ids",
                "relay_key_slots",
                "agent_model",
                "evaluator_model",
                "peer_k",
                "scaling_preflight_schema_version",
                "scaling_preflight_sha256",
            ):
                if existing.get(field) != manifest[field]:
                    raise ValueError(f"resume campaign changes frozen field: {field}")
            manifest["completed_users"] = list(existing.get("completed_users") or [])
    elif campaign_root.exists():
        raise FileExistsError(f"fresh campaign output already exists: {campaign_root}")
    completed: list[str] = []
    if args.resume:
        for persona_id in personas:
            user_root = campaign_root / "users" / persona_id
            if not _user_is_complete(
                user_root,
                run_id=args.run_id,
                expected_tasks=args.task_limit,
            ):
                continue
            _verify_completed_user_run_config(
                user_root,
                run_id=args.run_id,
                setting=args.setting,
                peer_k=args.peer_k,
                scaling_preflight_schema_version=preflight_identity[
                    "scaling_preflight_schema_version"
                ],
                scaling_preflight_sha256=preflight_identity[
                    "scaling_preflight_sha256"
                ],
            )
            completed.append(persona_id)
    manifest["completed_users"] = list(completed)
    # All campaign-level and completed-user resume checks happen before the
    # first manifest write, so rejected transitions leave the record untouched.
    _write_json(manifest_path, manifest)
    for persona_id in personas:
        if persona_id in completed:
            print(
                json.dumps(
                    {
                        "status": "user_already_complete",
                        "memory_system": args.system,
                        "setting": args.setting,
                        "persona_id": persona_id,
                        "completed_user_count": len(completed),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            continue
        metadata = build_task_metadata(args.data_dir, persona_id)
        task_ids = tuple(
            task_id
            for task_id, _ in sorted(
                metadata.items(), key=lambda row: int(row[1]["task_index"])
            )
        )
        if args.task_limit < 1 or args.task_limit > len(task_ids):
            raise ValueError("task-limit is outside the persona task inventory")
        user_root = campaign_root / "users" / persona_id
        user_resume = _user_resume_mode(user_root, args.resume)
        routing = load_api_routing(
            args.api_config,
            relay_slot=relay_slots[persona_id],
            agent_model=args.agent_model,
            user_simulator_model=args.user_simulator_model,
            evaluator_model=args.evaluator_model,
        )
        routing_path = user_root / "api_routing.json"
        routing_record = routing.audit_record()
        if routing_path.is_file():
            existing_routing = json.loads(routing_path.read_text(encoding="utf-8"))
            if existing_routing != routing_record:
                raise ValueError(f"{persona_id}: API routing changed during resume")
        else:
            _write_json(routing_path, routing_record)
        resources = build_condition_resources(
            memory_system=args.system,
            setting=args.setting,
            data_dir=args.data_dir,
            runtime_output_root=user_root / "runtime",
            native_store_dir=user_root / "native_store",
            audit_dir=user_root / "audit",
            run_id=args.run_id,
            persona_id=persona_id,
            task_ids=task_ids[: args.task_limit],
            api_key=routing.memory_api_key,
            pool_manifest_path=args.pool_manifest,
            scaling_preflight_path=args.scaling_preflight,
            peer_k=args.peer_k,
            require_complete_pool=True,
            live=True,
            resume=user_resume,
            role_settings=routing.role_settings,
            embedding_settings=routing.embedding_settings,
            memory_base_url=routing.memory_base_url,
            evaluation_strategy=args.evaluation_strategy,
            secondary_evaluator_model=args.secondary_evaluator_model,
        )
        summary = resources.run()
        if summary.get("status") != "complete":
            raise RuntimeError(f"{persona_id}: condition did not complete")
        completed.append(persona_id)
        manifest["completed_users"] = list(completed)
        _write_json(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "status": "user_complete",
                    "memory_system": args.system,
                    "setting": args.setting,
                    "persona_id": persona_id,
                    "relay_key_slot": relay_slots[persona_id],
                    "resumed": user_resume,
                    "completed_user_count": len(completed),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    manifest["status"] = "complete"
    _write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "status": "complete",
                "memory_system": args.system,
                "setting": args.setting,
                "run_id": args.run_id,
                "completed_user_count": len(completed),
                "completed_users": completed,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

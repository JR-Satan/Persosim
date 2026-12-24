"""Run one native memory system through the full Lifelong -> Scaling chain offline.

    memory_agent/<system>/.venv/bin/python memory_agent/integration/scripts/run_native_offline_chain.py \\
        --system lightmem --users 3 --tasks 6

Starts the loopback OpenAI-compatible server from ``personsim_eval.offline_server``
and points every role *and* the native memory system's own vendor LLM/embedding
client at it.  The chain is:

1. Lifelong: each user runs with an empty native store that grows only from
   that user's own completed tasks.
2. Freeze: the per-user native stores are snapshotted into an immutable pool.
3. Qualify: only tasks whose interaction succeeded *and* whose post-hoc
   evaluation passed become eligible Population Experience.
4. Scaling: each target user starts a fresh store and reads the frozen pool
   of the *other* users through the system's native retrieval.

No request leaves the machine.  Pass rates are artificial installation checks.
"""

from __future__ import annotations

import argparse
import json
import threading
import tempfile
from pathlib import Path


try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401  (adds memory_agent/ and src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401
from personsim_eval import paths as repo_paths  # noqa: E402

repo_paths.configure_tokenizer_cache()

from personsim_eval.aggregate_runtime import load_aggregate_runtime  # noqa: E402
from personsim_eval.models import EmbeddingSettings, RoleSettings  # noqa: E402
from personsim_eval.offline_server import serve
from personsim_eval.posthoc import evaluate_persona  # noqa: E402

from integration.qualification import build_qualified_population_manifest  # noqa: E402
from integration.runtime_factory import build_condition_resources, build_task_metadata  # noqa: E402
from integration.scripts.freeze_population import freeze_population  # noqa: E402


OFFLINE_KEY = "offline-no-credential"


def _roles(base_url: str) -> dict[str, RoleSettings]:
    def role(name: str, model: str) -> RoleSettings:
        return RoleSettings(
            role=name, model=model, temperature=0.0, max_output_tokens=4096,
            timeout_seconds=60, max_retries=0, api_key=OFFLINE_KEY, base_url=base_url,
        )

    return {
        "tested_agent": role("tested_agent", "gpt-4o-mini"),
        "user_simulator": role("user_simulator", "gpt-4o-mini"),
        "evaluator": role("evaluator", "deepseek-v4-pro"),
    }


def _run_user(*, system: str, setting: str, root: Path, run_id: str, persona_id: str,
              task_ids: tuple[str, ...], base_url: str, pool_manifest: Path | None,
              peer_k: int) -> dict:
    user_root = root / system / setting / run_id / "users" / persona_id
    resources = build_condition_resources(
        memory_system=system,
        setting=setting,
        data_dir=repo_paths.DATA_DIR,
        runtime_output_root=user_root / "runtime",
        native_store_dir=user_root / "native_store",
        audit_dir=user_root / "audit",
        run_id=run_id,
        persona_id=persona_id,
        task_ids=task_ids,
        api_key=OFFLINE_KEY,
        pool_manifest_path=pool_manifest,
        peer_k=peer_k,
        require_complete_pool=False,
        live=False,
        resume=False,
        role_settings=_roles(base_url),
        embedding_settings=EmbeddingSettings(
            model="text-embedding-3-small", dimensions=None, timeout_seconds=60,
            max_retries=0, api_key=OFFLINE_KEY, base_url=base_url,
        ),
        memory_base_url=base_url,
        defer_evaluation=True,
    )
    run_summary = resources.run()
    if run_summary.get("status") != "run_complete":
        raise RuntimeError("native offline interaction phase did not complete")
    # Judge frozen artifacts through the same loopback route, after interaction
    # completion; source qualification requires this separate current judgment.
    with tempfile.TemporaryDirectory(prefix="persosim-native-offline-route.") as temp:
        api_config = Path(temp) / "api.local.md"
        route_values = {"api_key": OFFLINE_KEY, "base_url": base_url}
        api_config.write_text("[deepseek]\n" + "".join(
            f"{name}={json.dumps(value)}\n" for name, value in route_values.items()), encoding="utf-8")
        summary = evaluate_persona(persona_dir=resources.runner.output_dir, api_config=api_config,
                                   concurrency=2, max_rounds=3, offline=False)
    if summary.get("status") != "complete":
        raise RuntimeError(f"{system}/{setting}/{persona_id}: did not complete")
    return {"persona_id": persona_id, "status": summary["status"],
            "evaluated": summary.get("evaluated"),
            "pass_rate": (summary.get("pass", 0) / summary["evaluated"] if summary.get("evaluated") else None), "user_root": str(user_root)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", choices=repo_paths.NATIVE_SYSTEMS, required=True)
    parser.add_argument("--users", type=int, default=3, help="Source users (>= 2 so Scaling has peers)")
    parser.add_argument("--tasks", type=int, default=6, help="Tasks per user, from task_001")
    parser.add_argument("--peer-k", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=repo_paths.NATIVE_OUTPUT_ROOT / "offline_chain")
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args(argv)
    if args.users < 2 or args.peer_k >= args.users:
        parser.error("need at least two users and peer_k < users")

    bundle = load_aggregate_runtime(repo_paths.DATA_DIR)
    personas = tuple(bundle.persona_ids[: args.users])
    root = args.output_root.resolve()
    lifelong_run, scaling_run = "offline_lifelong", "offline_scaling"
    if (root / args.system).exists():
        raise FileExistsError(f"offline chain output already exists: {root / args.system}")

    server = serve(port=args.port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    report: dict = {"system": args.system, "base_url": base_url, "personas": list(personas)}
    try:
        def tasks_for(persona_id: str) -> tuple[str, ...]:
            metadata = build_task_metadata(repo_paths.DATA_DIR, persona_id)
            ordered = sorted(metadata, key=lambda task_id: int(metadata[task_id]["task_index"]))
            return tuple(ordered[: args.tasks])

        report["lifelong"] = [
            _run_user(system=args.system, setting="lifelong", root=root, run_id=lifelong_run,
                      persona_id=persona_id, task_ids=tasks_for(persona_id), base_url=base_url,
                      pool_manifest=None, peer_k=args.peer_k)
            for persona_id in personas
        ]
        lifelong_root = root / args.system / "lifelong" / lifelong_run
        pool_root = root / args.system / "pool" / lifelong_run
        freeze_population(
            memory_system=args.system,
            source_users_root=lifelong_root / "users",
            pool_root=pool_root,
            source_run_id=lifelong_run,
            persona_ids=personas,
            required_task_count=args.tasks,
        )
        qualified_path = pool_root / "qualified_population_manifest.json"
        qualified = build_qualified_population_manifest(
            frozen_population_manifest_path=pool_root / "population_manifest.json",
            lifelong_run_root=lifelong_root,
            output_path=qualified_path,
            required_task_count=args.tasks,
        )
        report["pool"] = {
            "users": qualified["user_count"],
            "source_tasks": qualified["source_task_count"],
            "eligible_tasks": qualified["eligible_task_count"],
            "filter": qualified["eligibility_filter"]["id"],
        }
        report["scaling"] = [
            _run_user(system=args.system, setting="scaling", root=root, run_id=scaling_run,
                      persona_id=persona_id, task_ids=tasks_for(persona_id), base_url=base_url,
                      pool_manifest=qualified_path, peer_k=args.peer_k)
            for persona_id in personas
        ]
        report["server_requests"] = dict(sorted(server.router.counts.items()))
    finally:
        server.shutdown()
        server.server_close()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

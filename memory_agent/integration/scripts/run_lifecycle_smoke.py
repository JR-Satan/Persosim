from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any


try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401  (adds memory_agent/ and src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401
from personsim_eval import paths as repo_paths  # noqa: E402
MEMORY_AGENT_ROOT = repo_paths.MEMORY_AGENT_ROOT

from integration.contracts import TaskMemoryRecord
from integration.freeze import (
    freeze_store,
    verify_frozen_store,
    verify_population_manifest,
    write_population_manifest,
)
from integration.pool_manager import PopulationPoolManager
from integration.registry import ADAPTER_VERSION, SYSTEM_RELEASES, create_adapter


QUERY = "What is the weekly meal-prep budget and preferred preparation style?"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) < 2:
        raise ValueError("lifecycle smoke requires at least two completed task records")
    return rows


def _task_record(
    row: dict[str, Any],
    *,
    memory_system: str,
    persona_id: str,
    run_id: str,
    setting: str,
) -> TaskMemoryRecord:
    task_index = int(row["task_index"])
    return TaskMemoryRecord(
        run_id=run_id,
        setting=setting,
        memory_system=memory_system,
        persona_id=persona_id,
        task_id=str(row["task_id"]),
        task_index=task_index,
        period_id=f"period_{((task_index - 1) // 10) + 1:02d}",
        source_turns=tuple(
            {"role": str(turn["role"]), "content": str(turn["content"])}
            for turn in row["source_turns"]
        ),
        interaction_success=row.get("interaction_success") is True,
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def run_lifecycle_smoke(
    *,
    memory_system: str,
    input_path: Path,
    output_dir: Path,
    api_key: str,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"smoke output already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    rows = _read_jsonl(input_path.resolve())
    target_user = "apu_002"
    peer_user = "smoke_peer_001"
    lifelong_run = f"{memory_system}_lifelong_smoke"
    target_run = lifelong_run
    peer_run = lifelong_run

    target_store = output_dir / "lifelong" / target_user
    target = create_adapter(
        memory_system,
        store_dir=target_store,
        persona_id=target_user,
        run_id=target_run,
        setting="lifelong",
        api_key=api_key,
    )
    target_receipts = [
        target.write_task(
            _task_record(
                row,
                memory_system=memory_system,
                persona_id=target_user,
                run_id=target_run,
                setting="lifelong",
            )
        )
        for row in rows[:2]
    ]
    target_retrieval = target.retrieve_self(QUERY, 3)
    target_update = target.periodic_update(
        int(rows[1]["task_index"]),
        f"period_{((int(rows[1]['task_index']) - 1) // 10) + 1:02d}",
    )
    target_checkpoint = target.checkpoint()
    target.close()
    del target
    gc.collect()

    peer_store = output_dir / "lifelong" / peer_user
    peer = create_adapter(
        memory_system,
        store_dir=peer_store,
        persona_id=peer_user,
        run_id=peer_run,
        setting="lifelong",
        api_key=api_key,
    )
    peer_receipt = peer.write_task(
        _task_record(
            rows[0],
            memory_system=memory_system,
            persona_id=peer_user,
            run_id=peer_run,
            setting="lifelong",
        )
    )
    peer_update = peer.periodic_update(
        int(rows[0]["task_index"]),
        f"period_{((int(rows[0]['task_index']) - 1) // 10) + 1:02d}",
    )
    peer.close()
    del peer
    gc.collect()

    pool_root = output_dir / "population_pool"
    target_manifest = freeze_store(
        source_dir=target_store,
        frozen_dir=pool_root / "users" / target_user,
        memory_system=memory_system,
        persona_id=target_user,
        source_run_id=target_run,
        completed_task_count=2,
    )
    peer_manifest = freeze_store(
        source_dir=peer_store,
        frozen_dir=pool_root / "users" / peer_user,
        memory_system=memory_system,
        persona_id=peer_user,
        source_run_id=peer_run,
        completed_task_count=1,
    )
    population_manifest = write_population_manifest(
        pool_root=pool_root,
        memory_system=memory_system,
        source_run_id=lifelong_run,
        expected_user_ids=(target_user, peer_user),
        adapter_version=ADAPTER_VERSION,
        **SYSTEM_RELEASES[memory_system],
    )

    frozen_peer = create_adapter(
        memory_system,
        store_dir=pool_root / "users" / peer_user / "native_store",
        persona_id=peer_user,
        run_id=peer_run,
        setting="lifelong",
        api_key=api_key,
        read_only=True,
    )
    pool = PopulationPoolManager(
        memory_system=memory_system,
        shards={peer_user: frozen_peer},
        eligible_task_ids_by_user={peer_user: frozenset({"task_001", "task_002"})},
        eligibility_filter_id="evaluator_pass_true_only_v1",
    )

    peer_retrieval = pool.retrieve_peers(
        query=QUERY,
        target_user_id=target_user,
        candidate_user_ids=(peer_user,),
        k=1,
    )
    pool_audit = list(pool.audit)
    pool.close()
    del pool, frozen_peer
    gc.collect()

    scaling_run = f"{memory_system}_scaling_smoke_target"
    scaling_store = output_dir / "scaling" / target_user
    scaling = create_adapter(
        memory_system,
        store_dir=scaling_store,
        persona_id=target_user,
        run_id=scaling_run,
        setting="scaling",
        api_key=api_key,
    )
    scaling_initial = scaling.retrieve_self(QUERY, 1)
    scaling_receipt = scaling.write_task(
        _task_record(
            rows[0],
            memory_system=memory_system,
            persona_id=target_user,
            run_id=scaling_run,
            setting="scaling",
        )
    )
    scaling_retrieval = scaling.retrieve_self(QUERY, 1)
    scaling_update = scaling.periodic_update(
        int(rows[0]["task_index"]),
        f"period_{((int(rows[0]['task_index']) - 1) // 10) + 1:02d}",
    )
    scaling_checkpoint = scaling.checkpoint()
    scaling.close()
    del scaling
    gc.collect()

    verified_target = verify_frozen_store(
        pool_root / "users" / target_user / "shard_manifest.json"
    )
    verified_peer = verify_frozen_store(
        pool_root / "users" / peer_user / "shard_manifest.json"
    )
    verified_population = verify_population_manifest(
        pool_root / "population_manifest.json"
    )
    checks = {
        "lifelong_target_wrote_two_tasks": len(target_receipts) == 2,
        "lifelong_target_retrieval_nonempty": bool(target_retrieval),
        "lifelong_peer_write_nonempty": peer_receipt.native_memory_count > 0,
        "population_contains_target_and_peer_shards": bool(target_manifest and peer_manifest),
        "population_manifest_binds_both_lifelong_shards": (
            verified_population["user_count"] == 2
            and population_manifest == verified_population
        ),
        "scaling_self_started_empty": not scaling_initial,
        "scaling_peer_retrieval_nonempty": bool(peer_retrieval),
        "scaling_peer_excludes_target": all(
            row.source_user_id != target_user for row in peer_retrieval
        ),
        "scaling_self_write_nonempty": scaling_receipt.native_memory_count > 0,
        "scaling_self_retrieval_nonempty": bool(scaling_retrieval),
        "frozen_pool_hashes_unchanged": (
            verified_target["canonical_store_sha256"]
            == target_manifest["canonical_store_sha256"]
            and verified_peer["canonical_store_sha256"]
            == peer_manifest["canonical_store_sha256"]
        ),
    }
    result = {
        "schema_version": "personsim_memory_lifecycle_smoke_v1",
        "memory_system": memory_system,
        "status": "complete" if all(checks.values()) else "failed",
        "evaluator_called": False,
        "input_path": str(input_path.resolve()),
        "checks": checks,
        "lifelong": {
            "target_receipts": [asdict(receipt) for receipt in target_receipts],
            "target_retrieval": [asdict(row) for row in target_retrieval],
            "target_update": target_update,
            "target_checkpoint": target_checkpoint,
            "peer_receipt": asdict(peer_receipt),
            "peer_update": peer_update,
        },
        "population_pool": {
            "target_manifest": target_manifest,
            "peer_manifest": peer_manifest,
            "population_manifest": population_manifest,
            "retrieval_audit": pool_audit,
        },
        "scaling": {
            "initial_self_retrieval": [asdict(row) for row in scaling_initial],
            "peer_retrieval": [asdict(row) for row in peer_retrieval],
            "self_receipt": asdict(scaling_receipt),
            "self_retrieval": [asdict(row) for row in scaling_retrieval],
            "self_update": scaling_update,
            "self_checkpoint": scaling_checkpoint,
        },
    }
    _write_json(output_dir / "result.json", result)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one native memory-system Lifelong/freeze/Scaling smoke"
    )
    parser.add_argument("--system", choices=("mem0", "a_mem", "structmem", "lightmem"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-key-env", default="CHATANYWHERE_API_KEY")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    api_key = os.getenv(args.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"missing API key environment variable: {args.api_key_env}")
    result = run_lifecycle_smoke(
        memory_system=args.system,
        input_path=args.input,
        output_dir=args.output,
        api_key=api_key,
    )
    print(json.dumps({"status": result["status"], "checks": result["checks"]}, sort_keys=True))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

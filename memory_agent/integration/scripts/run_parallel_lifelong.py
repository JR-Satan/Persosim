from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401  (adds memory_agent/ and src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401
from personsim_eval import paths as repo_paths  # noqa: E402
MEMORY_AGENT_ROOT = repo_paths.MEMORY_AGENT_ROOT

from personsim_eval.aggregate_runtime import load_aggregate_runtime
from personsim_eval.shared_slots import SharedSlotPool
from integration.api_routing import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_SECONDARY_EVALUATOR_MODEL,
    DEFAULT_USER_SIMULATOR_MODEL,
)
from integration.scaling_preflight import load_scaling_preflight


SYSTEMS = ("mem0", "a_mem", "structmem", "lightmem")
RELAY_SLOT_COUNT = 5


def _relay_slot(persona_index: int, system_index: int, system_count: int) -> int:
    """Give each system its own relay slot for a persona.

    The previous ``persona_index % 5`` mapping put all systems of the same
    persona on one relay key.  Scaling runs four systems for the same persona,
    so they serialized on a single slot.  Rotating by the flattened
    (persona, system) index keeps the five-key invariant while letting the
    systems run concurrently.
    """
    if system_count < 1:
        raise ValueError("system_count must be positive")
    return ((persona_index * system_count + system_index) % RELAY_SLOT_COUNT) + 1
DATA_DIR = repo_paths.DATA_DIR
CONDITION_SCRIPT = Path(__file__).with_name("run_condition.py")
DEFAULT_API_CONFIG = repo_paths.API_CONFIG_PATH


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stage.replace(path)


def _venv_python(system: str) -> Path:
    value = MEMORY_AGENT_ROOT / system / ".venv" / "bin" / "python"
    if not value.is_file():
        raise FileNotFoundError(f"{system} Python is missing: {value}")
    return value


def _pool_manifests(
    values: list[str] | None, *, systems: list[str], setting: str
) -> dict[str, dict[str, str]]:
    if setting == "lifelong":
        if values:
            raise ValueError("Lifelong must not receive --pool-manifest")
        return {}
    parsed: dict[str, dict[str, str]] = {}
    for value in values or []:
        system, separator, raw_path = value.partition("=")
        if not separator or system not in systems or not raw_path:
            raise ValueError("--pool-manifest must be SYSTEM=/absolute/or/relative/path")
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"pool manifest is missing: {path}")
        if system in parsed:
            raise ValueError(f"pool manifest repeats system: {system}")
        parsed[system] = {
            "path": str(path),
            "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    missing = [system for system in systems if system not in parsed]
    if missing:
        raise ValueError("Scaling requires one --pool-manifest per system: " + ", ".join(missing))
    return parsed


def _scaling_preflights(
    values: list[str] | None, *, systems: list[str], setting: str, peer_k: int
) -> dict[str, dict[str, str]]:
    """Resolve and hash each system's validated formal K=2 plan."""
    constrained = setting == "scaling" and peer_k == 2
    if not constrained:
        if values:
            raise ValueError(
                "--scaling-preflight is forbidden for Lifelong and non-K=2 smoke runs"
            )
        return {}
    parsed: dict[str, dict[str, str]] = {}
    for value in values or []:
        system, separator, raw_path = value.partition("=")
        if not separator or system not in systems or not raw_path:
            raise ValueError(
                "--scaling-preflight must be SYSTEM=/absolute/or/relative/path"
            )
        if system in parsed:
            raise ValueError(f"Scaling preflight repeats system: {system}")
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Scaling preflight is missing: {path}")
        document, digest = load_scaling_preflight(path)
        if document.get("memory_system") != system:
            raise ValueError(f"Scaling preflight belongs to another memory system: {system}")
        parsed[system] = {
            "path": str(path),
            "schema_version": str(document["schema_version"]),
            "sha256": digest,
        }
    missing = [system for system in systems if system not in parsed]
    if missing:
        raise ValueError(
            "native Scaling K=2 requires one --scaling-preflight per system: "
            + ", ".join(missing)
        )
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run isolated Lifelong or Scaling users with a global concurrency ceiling"
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--supervisor-root", type=Path, required=True)
    parser.add_argument("--system", choices=SYSTEMS, action="append", required=True)
    parser.add_argument("--setting", choices=("lifelong", "scaling"), default="lifelong")
    parser.add_argument(
        "--pool-manifest",
        action="append",
        dest="pool_manifests",
        help="Scaling only; repeat SYSTEM=/path/to/qualified_population_manifest.json",
    )
    parser.add_argument(
        "--scaling-preflight",
        action="append",
        dest="scaling_preflights",
        help="Formal native K=2 only; repeat SYSTEM=/path/to/scaling_preflight.json",
    )
    parser.add_argument("--peer-k", type=int, default=1)
    parser.add_argument("--task-limit", type=int, required=True)
    parser.add_argument("--max-parallel-users", type=int, default=10)
    parser.add_argument(
        "--shared-slot-dir",
        type=Path,
        default=None,
        help="Cross-process slot directory shared with the naive scheduler",
    )
    parser.add_argument("--shared-slots", type=int, default=5)
    parser.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL)
    parser.add_argument("--user-simulator-model", default=DEFAULT_USER_SIMULATOR_MODEL)
    parser.add_argument("--evaluator-model", default=DEFAULT_EVALUATOR_MODEL)
    parser.add_argument(
        "--secondary-evaluator-model", default=DEFAULT_SECONDARY_EVALUATOR_MODEL
    )
    parser.add_argument(
        "--evaluation-strategy", choices=("single", "2plus1"), default="2plus1"
    )
    parser.add_argument(
        "--cpu-threads-per-worker",
        type=int,
        help="Optional per-worker CPU thread cap for CPU-bound native systems",
    )
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=10)
    parser.add_argument("--retry-delay-seconds", type=int, default=30)
    parser.add_argument("--api-config", type=Path, default=DEFAULT_API_CONFIG)
    parser.add_argument("--persona-id", action="append", dest="persona_ids")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reset-failed-attempts",
        action="store_true",
        help="Recovery only: reset retry counters after a verified infrastructure fix.",
    )
    return parser


def _is_complete(
    job: dict[str, Any],
    *,
    output_root: Path,
    setting: str,
    run_id: str,
    task_limit: int,
    scaling_preflight: dict[str, str] | None = None,
) -> bool:
    runtime = (
        output_root
        / job["system"]
        / setting
        / run_id
        / "users"
        / job["persona_id"]
        / "runtime"
        / run_id
    )
    summary = runtime / "summary.json"
    if not summary.is_file():
        return False
    try:
        value = json.loads(summary.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    complete = (
        value.get("status") in {"complete", "run_complete"}
        and int(value.get("completed_task_count") or 0) >= task_limit
        and int(value.get("degraded_task_count") or 0) == 0
    )
    if not complete or scaling_preflight is None:
        return complete
    try:
        config = json.loads((runtime / "run_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    task_ids = config.get("task_ids")
    return (
        config.get("schema_version") == "personsim_run_config_v2"
        and config.get("run_id") == run_id
        and config.get("persona_id") == job["persona_id"]
        and config.get("memory_system") == job["system"]
        and config.get("setting") == "scaling"
        and type(config.get("peer_k")) is int
        and config.get("peer_k") == 2
        and config.get("scaling_preflight_schema_version")
        == scaling_preflight.get("schema_version")
        and config.get("scaling_preflight_sha256") == scaling_preflight.get("sha256")
        and config.get("evaluation_deferred") is True
        and isinstance(task_ids, list)
        and len(task_ids) >= task_limit
    )


def _user_resume_mode(user_root: Path) -> bool:
    """An API-routing file alone is not a resumable native condition."""
    native_exists = (user_root / "native_store").is_dir()
    audit_exists = (user_root / "audit").is_dir()
    if native_exists and audit_exists:
        return True
    if native_exists or audit_exists:
        raise RuntimeError(
            f"{user_root}: incomplete resume state; native-store/audit disagree"
        )
    return False


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.task_limit < 1 or args.task_limit > 50:
        raise ValueError("task-limit must be between 1 and 50")
    if args.max_parallel_users < 1 or args.max_parallel_users > 40:
        raise ValueError("max-parallel-users must be between 1 and 40")
    if args.cpu_threads_per_worker is not None and args.cpu_threads_per_worker < 1:
        raise ValueError("cpu-threads-per-worker must be positive")
    if args.max_attempts < 1:
        raise ValueError("max-attempts must be positive")
    if args.peer_k < 0 or args.peer_k > 19:
        raise ValueError("peer-k must be between 0 and 19")
    if len(set(args.system)) != len(args.system):
        raise ValueError("memory systems must not repeat")

    pool_manifests = _pool_manifests(
        args.pool_manifests, systems=args.system, setting=args.setting
    )
    scaling_preflights = _scaling_preflights(
        args.scaling_preflights,
        systems=args.system,
        setting=args.setting,
        peer_k=args.peer_k,
    )

    bundle = load_aggregate_runtime(DATA_DIR)
    available = tuple(bundle.persona_ids)
    personas = tuple(args.persona_ids or available)
    unknown = [persona for persona in personas if persona not in available]
    if unknown or len(set(personas)) != len(personas):
        raise ValueError("persona selection is unknown or contains duplicates")
    for system in args.system:
        _venv_python(system)

    output_root = args.output_root.resolve()
    supervisor_root = args.supervisor_root.resolve()
    api_config = args.api_config.resolve()
    if not api_config.is_file():
        raise FileNotFoundError(f"API config is missing: {api_config}")
    manifest_path = supervisor_root / "parallel_manifest.json"
    if not args.resume:
        if manifest_path.exists() or (supervisor_root.exists() and any(supervisor_root.iterdir())):
            raise FileExistsError("fresh supervisor root is not empty")
        existing: dict[str, Any] | None = None
    else:
        if not manifest_path.is_file():
            raise FileNotFoundError("resume requires parallel_manifest.json")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_id") != args.run_id:
            raise ValueError("resume changes run_id")
        for field, expected in (
            ("systems", args.system),
            ("persona_ids", list(personas)),
            ("setting", args.setting),
            ("peer_k", args.peer_k),
            ("pool_manifests", pool_manifests),
            ("scaling_preflights", scaling_preflights),
            ("agent_model", args.agent_model),
            ("user_simulator_model", args.user_simulator_model),
            ("evaluator_model", args.evaluator_model),
            ("evaluation_strategy", args.evaluation_strategy),
            ("secondary_evaluator_model", args.secondary_evaluator_model),
        ):
            if existing.get(field) != expected:
                raise ValueError(f"resume changes frozen field: {field}")
        previous_limit = int(existing.get("task_limit") or 0)
        if args.task_limit < previous_limit:
            raise ValueError("resume cannot shrink task-limit")

    jobs = []
    # Interleave systems by persona.  With several systems selected this
    # creates one genuinely mixed worker pool instead of completing an entire
    # system before the next system receives any concurrency.
    for index, persona in enumerate(personas):
        for system_index, system in enumerate(args.system):
            jobs.append(
                {
                    "job_id": f"{system}:{persona}",
                    "system": system,
                    "persona_id": persona,
                    # Rotate across (persona, system), not persona alone, so
                    # different memory systems do not share one relay slot.
                    "relay_slot": _relay_slot(
                        index, system_index, len(args.system)
                    ),
                    "status": "pending",
                    "attempt": 0,
                    "pid": None,
                    "stdout_log": str(supervisor_root / "logs" / f"{system}__{persona}.stdout.log"),
                    "stderr_log": str(supervisor_root / "logs" / f"{system}__{persona}.stderr.log"),
                }
            )
    if existing is not None:
        previous = {row["job_id"]: row for row in existing.get("jobs") or []}
        for job in jobs:
            prior = previous.get(job["job_id"], {})
            complete = _is_complete(
                job,
                output_root=output_root,
                setting=args.setting,
                run_id=args.run_id,
                task_limit=args.task_limit,
                scaling_preflight=scaling_preflights.get(job["system"]),
            )
            if complete:
                job["status"] = "complete"
            elif args.reset_failed_attempts:
                job["attempt"] = 0
                job["recovered_from_failure"] = {
                    "previous_attempt_count": int(prior.get("attempt") or 0),
                    "recovered_at": _now(),
                }
            else:
                job["attempt"] = int(prior.get("attempt") or 0)

    supervisor_root.mkdir(parents=True, exist_ok=True)
    (supervisor_root / "logs").mkdir(exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": "personsim_parallel_native_campaign_v2",
        "run_id": args.run_id,
        "status": "running",
        "setting": args.setting,
        "systems": args.system,
        "persona_ids": list(personas),
        "task_limit": args.task_limit,
        "max_parallel_users": args.max_parallel_users,
        "agent_model": args.agent_model,
        "user_simulator_model": args.user_simulator_model,
        "evaluator_model": args.evaluator_model,
        "evaluation_strategy": args.evaluation_strategy,
        "secondary_evaluator_model": args.secondary_evaluator_model,
        "peer_k": args.peer_k,
        "pool_manifests": pool_manifests,
        "scaling_preflights": scaling_preflights,
        "cpu_threads_per_worker": args.cpu_threads_per_worker,
        "relay_policy": "persona_order_modulo_five",
        "started_at": (existing or {}).get("started_at") or _now(),
        "updated_at": _now(),
        "jobs": jobs,
    }
    _atomic_json(manifest_path, manifest)

    env = dict(os.environ)
    if args.cpu_threads_per_worker is not None:
        thread_cap = str(args.cpu_threads_per_worker)
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[name] = thread_cap
    env["PYTHONPATH"] = os.pathsep.join(
        [str(MEMORY_AGENT_ROOT), str(repo_paths.REPO_ROOT / "src"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    active: dict[str, dict[str, Any]] = {}
    active_shared_slots: dict[str, Any] = {}
    shared_slot_pool = (
        SharedSlotPool(args.shared_slot_dir, args.shared_slots)
        if args.shared_slot_dir is not None
        else None
    )
    failed: list[str] = []
    # A 10-user ceiling over the five relay keys means at most two concurrent
    # users per key.  Keep that invariant when a fast user is replaced, rather
    # than merely balancing the initial wave.
    per_slot_capacity = max(1, (args.max_parallel_users + 4) // 5)

    def start(job: dict[str, Any]) -> bool:
        shared_handle = None
        if shared_slot_pool is not None:
            shared_handle = shared_slot_pool.acquire(wait_seconds=0)
            if shared_handle is None:
                return False
        job["attempt"] = int(job["attempt"]) + 1
        user_root = output_root / job["system"] / args.setting / args.run_id / "users" / job["persona_id"]
        resume = _user_resume_mode(user_root)
        command = [
            str(_venv_python(job["system"])),
            str(CONDITION_SCRIPT),
            "--system", job["system"],
            "--setting", args.setting,
            "--data-dir", str(DATA_DIR),
            "--output-root", str(output_root),
            "--run-id", args.run_id,
            "--persona-id", job["persona_id"],
            "--api-config", str(api_config),
            "--relay-slot", str(job["relay_slot"]),
            "--agent-model", args.agent_model,
            "--user-simulator-model", args.user_simulator_model,
            "--evaluator-model", args.evaluator_model,
            "--evaluation-strategy", args.evaluation_strategy,
            "--secondary-evaluator-model", args.secondary_evaluator_model,
            "--defer-evaluation",
            "--task-limit", str(args.task_limit),
        ]
        if args.setting == "scaling":
            command.extend(
                [
                    "--pool-manifest", pool_manifests[job["system"]]["path"],
                    "--peer-k", str(args.peer_k),
                ]
            )
            if args.peer_k == 2:
                command.extend([
                    "--scaling-preflight",
                    scaling_preflights[job["system"]]["path"],
                ])
        if resume:
            command.append("--resume")
        stdout = Path(job["stdout_log"]).open("a", encoding="utf-8", newline="\n")
        stderr = Path(job["stderr_log"]).open("a", encoding="utf-8", newline="\n")
        process = subprocess.Popen(command, cwd=MEMORY_AGENT_ROOT, env=env, stdout=stdout, stderr=stderr)
        job.update({"status": "running", "pid": process.pid, "last_started_at": _now(), "resume": resume})
        active[job["job_id"]] = {"process": process, "stdout": stdout, "stderr": stderr, "job": job}
        active_shared_slots[job["job_id"]] = shared_handle
        return True

    while True:
        while len(active) < args.max_parallel_users:
            active_by_slot = {
                slot: sum(
                    1
                    for handles in active.values()
                    if int(handles["job"]["relay_slot"]) == slot
                )
                for slot in range(1, 6)
            }
            active_by_system = {
                system: sum(
                    1
                    for handles in active.values()
                    if handles["job"]["system"] == system
                )
                for system in args.system
            }
            candidates = [
                job
                for job in jobs
                if job["status"] == "pending"
                and active_by_slot[int(job["relay_slot"])] < per_slot_capacity
            ]
            if not candidates:
                break
            job = min(
                candidates,
                key=lambda row: (
                    active_by_slot[int(row["relay_slot"])],
                    active_by_system[row["system"]],
                    jobs.index(row),
                ),
            )
            if not start(job):
                break
            manifest["updated_at"] = _now()
            _atomic_json(manifest_path, manifest)
        if not active and not any(job["status"] == "pending" for job in jobs):
            break
        # Do not exit merely because every shared permit is held by the
        # naive/scaling side; pending jobs must remain schedulable.
        time.sleep(args.poll_seconds)
        for job_id, handles in list(active.items()):
            process = handles["process"]
            exit_code = process.poll()
            if exit_code is None:
                continue
            handles["stdout"].close()
            handles["stderr"].close()
            del active[job_id]
            if shared_slot_pool is not None:
                shared_slot_pool.release(active_shared_slots.pop(job_id, None))
            job = handles["job"]
            job.update({"pid": None, "exit_code": exit_code, "last_finished_at": _now()})
            if exit_code == 0 and _is_complete(
                job,
                output_root=output_root,
                setting=args.setting,
                run_id=args.run_id,
                task_limit=args.task_limit,
                scaling_preflight=scaling_preflights.get(job["system"]),
            ):
                job["status"] = "complete"
            elif int(job["attempt"]) < args.max_attempts:
                job["status"] = "pending"
                time.sleep(args.retry_delay_seconds)
            else:
                job["status"] = "failed"
                failed.append(job_id)
        manifest["updated_at"] = _now()
        _atomic_json(manifest_path, manifest)

    manifest["status"] = "failed" if failed else "run_complete"
    manifest["failed_jobs"] = failed
    manifest["finished_at"] = _now()
    manifest["updated_at"] = _now()
    _atomic_json(manifest_path, manifest)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

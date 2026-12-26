from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


try:  # run as a script or imported as integration.scripts.<name>
    import _bootstrap  # noqa: F401  (adds memory_agent/ and src/ to sys.path)
except ModuleNotFoundError:  # pragma: no cover
    from integration.scripts import _bootstrap  # noqa: F401
from personsim_eval import paths as repo_paths  # noqa: E402
MEMORY_AGENT_ROOT = repo_paths.MEMORY_AGENT_ROOT
DATA_DIR = repo_paths.DATA_DIR
OUTPUT_ROOT = repo_paths.NATIVE_OUTPUT_ROOT
CAMPAIGN_SCRIPT = Path(__file__).with_name("run_campaign.py")
SYSTEMS = ("mem0", "a_mem", "structmem", "lightmem")


def _venv_python(root: Path, system: str, *, os_name: str | None = None) -> Path:
    platform_name = os_name or os.name
    relative = Path("Scripts") / "python.exe" if platform_name == "nt" else Path("bin") / "python"
    return root / system / ".venv" / relative


PYTHON_EXECUTABLES = {
    system: _venv_python(MEMORY_AGENT_ROOT, system)
    for system in SYSTEMS
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stage.replace(path)


def campaign_command(
    *,
    system: str,
    run_id: str,
    resume: bool,
) -> list[str]:
    command = [
        str(PYTHON_EXECUTABLES[system]),
        str(CAMPAIGN_SCRIPT),
        "--system",
        system,
        "--setting",
        "lifelong",
        "--data-dir",
        str(DATA_DIR),
        "--output-root",
        str(OUTPUT_ROOT),
        "--run-id",
        run_id,
        "--task-limit",
        "50",
    ]
    if resume:
        command.append("--resume")
    return command


def campaign_progress(*, system: str, run_id: str) -> dict[str, Any]:
    campaign_root = OUTPUT_ROOT / system / "lifelong" / run_id
    users_root = campaign_root / "users"
    task_count = 0
    evaluated_count = 0
    user_count = 0
    if users_root.is_dir():
        for user_root in users_root.iterdir():
            if not user_root.is_dir():
                continue
            ledger = user_root / "audit" / "task_ledger.jsonl"
            if ledger.is_file():
                task_count += sum(
                    bool(line.strip())
                    for line in ledger.read_text(encoding="utf-8").splitlines()
                )
            task_results = user_root / "runtime" / run_id / "task_results.jsonl"
            if task_results.is_file():
                evaluated_count += sum(
                    bool(line.strip())
                    for line in task_results.read_text(encoding="utf-8").splitlines()
                )
            summary = user_root / "runtime" / run_id / "summary.json"
            if summary.is_file():
                try:
                    if json.loads(summary.read_text(encoding="utf-8")).get("status") == "complete":
                        user_count += 1
                except (OSError, json.JSONDecodeError):
                    pass
    return {
        "completed_task_count": task_count,
        "evaluated_task_count": evaluated_count,
        "completed_user_count": user_count,
        "target_task_count": 1000,
        "target_user_count": 20,
    }


def _pid_is_running(pid: int | None) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(
            process_query_limited_information,
            False,
            pid,
        )
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _host_id() -> str:
    return f"{platform.system()}:{socket.gethostname()}"


def _can_adopt_process(prior_host_id: str | None, pid: int | None) -> bool:
    return prior_host_id == _host_id() and _pid_is_running(pid)


def _campaign_is_complete(*, system: str, run_id: str) -> bool:
    root = OUTPUT_ROOT / system / "lifelong" / run_id
    manifest_path = root / "campaign_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    progress = campaign_progress(system=system, run_id=run_id)
    return (
        manifest.get("status") == "complete"
        and progress["completed_task_count"] == progress["target_task_count"]
        and progress["evaluated_task_count"] == progress["target_task_count"]
        and progress["completed_user_count"] == progress["target_user_count"]
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Supervise all four full 20-user x 50-task Lifelong campaigns"
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--supervisor-root", type=Path, required=True)
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=2,
        help=(
            "Number of memory-system campaign processes to run concurrently. "
            "This is system-level concurrency, not users per system; maximum 4."
        ),
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=20,
        help="Maximum campaign-process attempts per memory system.",
    )
    parser.add_argument("--retry-delay-seconds", type=int, default=60)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.max_parallel < 1 or args.max_parallel > len(SYSTEMS):
        raise ValueError(
            "max-parallel is system-level concurrency and must be between 1 and 4; "
            "user-level parallelism requires a separate isolated-store scheduler"
        )
    if args.max_attempts < 1:
        raise ValueError("max-attempts must be positive")
    for system, executable in PYTHON_EXECUTABLES.items():
        if not executable.is_file():
            raise FileNotFoundError(f"{system} Python is missing: {executable}")

    supervisor_root = args.supervisor_root.resolve()
    manifest_path = supervisor_root / "supervisor_manifest.json"
    if manifest_path.exists() and not args.resume:
        raise FileExistsError("supervisor manifest already exists; use --resume")
    if supervisor_root.exists() and not args.resume and any(supervisor_root.iterdir()):
        raise FileExistsError("fresh supervisor root is not empty")
    supervisor_root.mkdir(parents=True, exist_ok=True)
    (supervisor_root / "logs").mkdir(exist_ok=True)

    api_config = repo_paths.API_CONFIG_PATH
    existing = None
    if args.resume and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_id") != args.run_id:
            raise ValueError("supervisor resume changes run_id")
    manifest: dict[str, Any] = {
        "schema_version": "personsim_full_lifelong_supervisor_v1",
        "host_id": _host_id(),
        "run_id": args.run_id,
        "status": "running",
        "started_at": (existing or {}).get("started_at") or _now(),
        "updated_at": _now(),
        "max_parallel": args.max_parallel,
        "max_attempts": args.max_attempts,
        "protocol": {
            "setting": "lifelong",
            "memory_systems": list(SYSTEMS),
            "users_per_system": 20,
            "tasks_per_user": 50,
            "total_tasks": 4000,
            "concurrency_dimension": "memory_system_campaign_processes",
            "relay_policy": "deterministic_five_slot_rotation_by_persona_order",
            "evaluator_route": "configured evaluator credentials",
        },
        "input_sha256": {
            "20user_lifeline.json": _sha256(DATA_DIR / "20user_lifeline.json"),
            "20user_eval.json": _sha256(DATA_DIR / "20user_eval.json"),
            "api.local.md": _sha256(api_config),
        },
        "systems": {
            system: {
                "status": "pending",
                "attempt": 0,
                "pid": None,
                "exit_code": None,
                "stdout_log": str(supervisor_root / "logs" / f"{system}.stdout.log"),
                "stderr_log": str(supervisor_root / "logs" / f"{system}.stderr.log"),
                **campaign_progress(system=system, run_id=args.run_id),
            }
            for system in SYSTEMS
        },
    }
    if existing is not None:
        for system in SYSTEMS:
            prior = (existing.get("systems", {}).get(system, {}) or {})
            row = manifest["systems"][system]
            row["attempt"] = int(prior.get("attempt", 0))
            prior_pid = prior.get("pid")
            if prior.get("status") == "complete" and _campaign_is_complete(
                system=system,
                run_id=args.run_id,
            ):
                row.update({"status": "complete", "pid": None, "exit_code": 0})
            elif prior.get("status") == "running" and _can_adopt_process(
                existing.get("host_id"), prior_pid
            ):
                row.update(
                    {
                        "status": "running",
                        "pid": int(prior_pid),
                        "exit_code": None,
                        "resume": bool(prior.get("resume")),
                        "last_started_at": prior.get("last_started_at"),
                    }
                )
    _atomic_json(manifest_path, manifest)

    pending = [
        system
        for system in SYSTEMS
        if manifest["systems"][system]["status"] == "pending"
    ]
    active: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        row = manifest["systems"][system]
        if row["status"] == "running":
            active[system] = {
                "process": None,
                "stdout": None,
                "stderr": None,
            }
    failed: list[str] = []
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(MEMORY_AGENT_ROOT),
            str(repo_paths.REPO_ROOT / "src"),
            env.get("PYTHONPATH", ""),
        ]
    ).rstrip(os.pathsep)

    def start(system: str) -> None:
        row = manifest["systems"][system]
        row["attempt"] = int(row.get("attempt", 0)) + 1
        campaign_root = OUTPUT_ROOT / system / "lifelong" / args.run_id
        resume = campaign_root.exists()
        command = campaign_command(system=system, run_id=args.run_id, resume=resume)
        stdout = Path(row["stdout_log"]).open("a", encoding="utf-8", newline="\n")
        stderr = Path(row["stderr_log"]).open("a", encoding="utf-8", newline="\n")
        process = subprocess.Popen(
            command,
            cwd=MEMORY_AGENT_ROOT,
            env=env,
            stdout=stdout,
            stderr=stderr,
            creationflags=creation_flags,
        )
        row.update(
            {
                "status": "running",
                "pid": process.pid,
                "exit_code": None,
                "last_started_at": _now(),
                "resume": resume,
            }
        )
        active[system] = {"process": process, "stdout": stdout, "stderr": stderr}

    while pending or active:
        while pending and len(active) < args.max_parallel:
            start(pending.pop(0))
            manifest["updated_at"] = _now()
            _atomic_json(manifest_path, manifest)

        time.sleep(args.poll_seconds)
        for system, handles in list(active.items()):
            process = handles["process"]
            if process is None:
                exit_code = (
                    None
                    if _pid_is_running(manifest["systems"][system].get("pid"))
                    else (
                        0
                        if _campaign_is_complete(system=system, run_id=args.run_id)
                        else 1
                    )
                )
            else:
                exit_code = process.poll()
            manifest["systems"][system].update(
                campaign_progress(system=system, run_id=args.run_id)
            )
            if exit_code is None:
                continue
            if handles["stdout"] is not None:
                handles["stdout"].close()
            if handles["stderr"] is not None:
                handles["stderr"].close()
            del active[system]
            row = manifest["systems"][system]
            row["pid"] = None
            row["exit_code"] = exit_code
            row["last_finished_at"] = _now()
            if exit_code == 0:
                row["status"] = "complete"
                continue
            if int(row["attempt"]) < args.max_attempts:
                row["status"] = "retry_wait"
                manifest["updated_at"] = _now()
                _atomic_json(manifest_path, manifest)
                time.sleep(args.retry_delay_seconds)
                pending.insert(0, system)
            else:
                row["status"] = "failed"
                failed.append(system)
        manifest["updated_at"] = _now()
        _atomic_json(manifest_path, manifest)

    manifest["status"] = "failed" if failed else "complete"
    manifest["finished_at"] = _now()
    manifest["updated_at"] = _now()
    _atomic_json(manifest_path, manifest)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

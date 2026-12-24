from __future__ import annotations

import json
import os
from pathlib import Path

from integration.scripts.run_full_lifelong_supervisor import (
    _can_adopt_process,
    _campaign_is_complete,
    _host_id,
    _pid_is_running,
    _venv_python,
    campaign_command,
    campaign_progress,
)


def test_full_campaign_command_freezes_20x50_and_adds_resume_only_when_requested() -> None:
    fresh = campaign_command(system="mem0", run_id="full_001", resume=False)
    resumed = campaign_command(system="mem0", run_id="full_001", resume=True)

    assert fresh[-2:] == ["--task-limit", "50"]
    assert "--resume" not in fresh
    assert resumed[-1] == "--resume"


def test_campaign_progress_counts_ledgers_evaluations_and_completed_users(
    tmp_path: Path, monkeypatch
) -> None:
    import integration.scripts.run_full_lifelong_supervisor as supervisor

    monkeypatch.setattr(supervisor, "OUTPUT_ROOT", tmp_path)
    user = tmp_path / "mem0" / "lifelong" / "full_001" / "users" / "apu_001"
    (user / "audit").mkdir(parents=True)
    (user / "audit" / "task_ledger.jsonl").write_text(
        '{"task_id":"task_001"}\n{"task_id":"task_002"}\n',
        encoding="utf-8",
    )
    runtime = user / "runtime" / "full_001"
    runtime.mkdir(parents=True)
    (runtime / "task_results.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    (runtime / "summary.json").write_text(
        json.dumps({"status": "complete"}), encoding="utf-8"
    )

    progress = campaign_progress(system="mem0", run_id="full_001")

    assert progress["completed_task_count"] == 2
    assert progress["evaluated_task_count"] == 2
    assert progress["completed_user_count"] == 1


def test_pid_probe_detects_current_process() -> None:
    assert _pid_is_running(os.getpid()) is True


def test_venv_python_is_cross_platform(tmp_path: Path) -> None:
    assert _venv_python(tmp_path, "mem0", os_name="nt") == (
        tmp_path / "mem0" / ".venv" / "Scripts" / "python.exe"
    )
    assert _venv_python(tmp_path, "mem0", os_name="posix") == (
        tmp_path / "mem0" / ".venv" / "bin" / "python"
    )


def test_supervisor_never_adopts_a_pid_from_another_host(monkeypatch) -> None:
    import integration.scripts.run_full_lifelong_supervisor as supervisor

    monkeypatch.setattr(supervisor, "_pid_is_running", lambda pid: True)

    assert _can_adopt_process(_host_id(), os.getpid()) is True
    assert _can_adopt_process("Linux:another-server", os.getpid()) is False
    assert _can_adopt_process(None, os.getpid()) is False


def test_campaign_complete_requires_full_progress(tmp_path: Path, monkeypatch) -> None:
    import integration.scripts.run_full_lifelong_supervisor as supervisor

    monkeypatch.setattr(supervisor, "OUTPUT_ROOT", tmp_path)
    root = tmp_path / "mem0" / "lifelong" / "full_001"
    root.mkdir(parents=True)
    (root / "campaign_manifest.json").write_text(
        json.dumps({"status": "complete"}), encoding="utf-8"
    )
    monkeypatch.setattr(
        supervisor,
        "campaign_progress",
        lambda **kwargs: {
            "completed_task_count": 1000,
            "evaluated_task_count": 1000,
            "completed_user_count": 20,
            "target_task_count": 1000,
            "target_user_count": 20,
        },
    )

    assert _campaign_is_complete(system="mem0", run_id="full_001") is True

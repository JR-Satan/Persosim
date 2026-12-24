from __future__ import annotations

from pathlib import Path

import pytest

from integration.scripts.run_campaign import (
    _selected_personas,
    _user_is_complete,
    _user_resume_mode,
)


def test_campaign_selects_requested_personas_in_stable_key_rotation_order() -> None:
    available = ("cap_002", "pbg_011", "apu_002", "sed_003", "gds_001")

    selected = _selected_personas(
        available,
        ["cap_002", "pbg_011", "apu_002", "sed_003", "gds_001"],
    )

    assert selected == available
    assert [(index % 5) + 1 for index, _ in enumerate(selected)] == [1, 2, 3, 4, 5]


def test_campaign_resume_starts_absent_users_and_resumes_existing_users(
    tmp_path: Path,
) -> None:
    absent = tmp_path / "absent"
    assert _user_resume_mode(absent, requested=True) is False

    existing = tmp_path / "existing"
    (existing / "native_store").mkdir(parents=True)
    (existing / "audit").mkdir()
    assert _user_resume_mode(existing, requested=True) is True


def test_campaign_resume_rejects_partial_user_state(tmp_path: Path) -> None:
    partial = tmp_path / "partial"
    (partial / "runtime").mkdir(parents=True)

    with pytest.raises(RuntimeError, match="incomplete resume state"):
        _user_resume_mode(partial, requested=True)


def test_campaign_skips_only_fully_complete_users(tmp_path: Path) -> None:
    user = tmp_path / "apu_001"
    audit = user / "audit"
    runtime = user / "runtime" / "run_001"
    audit.mkdir(parents=True)
    runtime.mkdir(parents=True)
    (audit / "task_ledger.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    (runtime / "task_results.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    (runtime / "summary.json").write_text('{"status":"complete"}', encoding="utf-8")

    assert _user_is_complete(user, run_id="run_001", expected_tasks=2) is True
    assert _user_is_complete(user, run_id="run_001", expected_tasks=3) is False

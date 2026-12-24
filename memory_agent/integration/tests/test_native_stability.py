from __future__ import annotations

import json
from pathlib import Path

from integration.native_runner import NativeLifelineRunner
from integration.scripts.run_parallel_lifelong import _is_complete
from personsim_eval.aggregate_runner import AggregateRunConfig
from personsim_eval.aggregate_runtime import load_aggregate_runtime
from personsim_eval.models import EmbeddingSettings, LLMResponse, RoleSettings

from personsim_eval.paths import DATA_DIR


class _Adapter:
    memory_system = "fixture"
    persona_id = "cap_002"

    def retrieve_self(self, query: str, limit: int):
        return []


class _Bridge:
    native_adapter = _Adapter()

    def retrieve(self, query: str, memory_count_limit: int):
        return []


class _EmptyThenAnswer:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, role, messages, settings, metadata=None):
        assert role == "tested_agent"
        self.calls += 1
        return LLMResponse(content="" if self.calls < 3 else "recovered answer")


def test_native_agent_retries_empty_answers_before_recording_task(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("integration.native_runner.time.sleep", lambda *_: None)
    client = _EmptyThenAnswer()
    runner = NativeLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="native_empty_retry",
            persona_id="cap_002",
            task_ids=("task_001",),
        ),
        client=client,
        role_settings={
            role: RoleSettings(role=role)
            for role in ("user_simulator", "tested_agent", "evaluator")
        },
        embedding_settings=EmbeddingSettings(model="fixture"),
        memory_store=_Bridge(),
    )
    runner._bundle = load_aggregate_runtime(DATA_DIR)

    answer, _, _ = runner._agent_turn(
        key=("cap_002", "task_001"),
        task=runner._bundle._runtime_tasks[("cap_002", "task_001")],
        transcript=[{"role": "user", "content": "current request"}],
        turn_index=2,
    )

    assert answer == "recovered answer"
    assert client.calls == 3
    assert len(runner._active_native_retrievals) == 1


def test_native_scheduler_does_not_accept_degraded_or_unevaluated_tasks(
    tmp_path: Path,
) -> None:
    job = {"system": "mem0", "persona_id": "cap_002"}
    run_id = "run_001"
    summary = (
        tmp_path / "mem0/lifelong" / run_id / "users/cap_002/runtime" / run_id / "summary.json"
    )
    summary.parent.mkdir(parents=True)
    base = {
        "status": "complete",
        "completed_task_count": 2,
        "evaluated_task_count": 2,
        "degraded_task_count": 0,
    }
    summary.write_text(json.dumps(base), encoding="utf-8")
    assert _is_complete(job, output_root=tmp_path, setting="lifelong", run_id=run_id, task_limit=2)

    summary.write_text(json.dumps({**base, "degraded_task_count": 1}), encoding="utf-8")
    assert not _is_complete(job, output_root=tmp_path, setting="lifelong", run_id=run_id, task_limit=2)

    # Post-hoc evaluation is now a separate phase: the run scheduler only
    # requires complete interactions and zero degraded rows.
    summary.write_text(json.dumps({**base, "evaluated_task_count": 1}), encoding="utf-8")
    assert _is_complete(job, output_root=tmp_path, setting="lifelong", run_id=run_id, task_limit=2)

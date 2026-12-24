from __future__ import annotations

from pathlib import Path

from integration.native_runner import NativeScalingRunConfig, NativeScalingRunner


DATA_DIR = Path(__file__).resolve().parents[3] / "data"


class RejectingPool:
    memory_system = "fixture"

    def __init__(self) -> None:
        self.calls = 0

    def retrieve_peers(self, **kwargs):
        self.calls += 1
        raise AssertionError("K=0 must not query the peer pool")


def test_native_scaling_k_zero_never_queries_peer_pool(tmp_path: Path) -> None:
    pool = RejectingPool()
    runner = NativeScalingRunner.__new__(NativeScalingRunner)
    runner.config = NativeScalingRunConfig(
        data_dir=DATA_DIR,
        output_root=tmp_path,
        run_id="native_k0_control",
        persona_id="cap_002",
        task_ids=("task_001",),
        condition_id="all_user_k_0",
        candidate_user_ids=("cap_001",),
        peer_k=0,
    )
    runner.peer_pool = pool
    runner._fixed_peer_candidates = None
    runner._fixed_peer_audit = None
    runner._current_peer_schedule = None
    task = {"request": {"text": "Current request"}}

    opening = runner._peer_candidates(
        query="unused", key=("cap_002", "task_001"), turn_index=2,
        task=task, transcript=[{"role": "user", "content": "Opening"}],
    )
    clarification = runner._peer_candidates(
        query="unused", key=("cap_002", "task_001"), turn_index=4,
        task=task,
        transcript=[
            {"role": "user", "content": "Opening"},
            {"role": "assistant", "content": "Answer"},
            {"role": "user", "content": "Clarification"},
        ],
    )
    reused = runner._peer_candidates(
        query="unused", key=("cap_002", "task_001"), turn_index=6,
        task=task, transcript=[],
    )

    assert opening == clarification == reused == []
    assert pool.calls == 0
    assert runner._fixed_peer_candidates == []
    assert runner._current_peer_schedule["retrieval_stage"] == "frozen_reuse"
    assert runner._current_peer_schedule["requested_peer_k"] == 0
    assert runner._current_peer_schedule["selected_peer_count"] == 0

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from personsim_eval.scaling_preflight import (
    ALL_USER_K_VALUES,
    SIMILAR_FAMILY_K_VALUES,
    build_scaling_preflight,
    performance_stability,
    select_distinct_user_top_k,
)
from personsim_eval.scaling_workspace import (
    audit_scaling_workspace,
    initialize_scaling_workspace,
)
from personsim_eval.models import EmbeddingResponse, EmbeddingSettings
from personsim_eval.scaling_runtime import ScalingPeerMemoryIndex
from personsim_eval.runtime_prompts import (
    SCALING_PEER_MEMORY_POLICY_ID,
    SCALING_PEER_MEMORY_PROMPT_SHA256,
)


ROOT = Path(__file__).resolve().parents[1]
DEEPSEEK_MODEL_DIR = (
    ROOT
    / "outputs"
    / "lifelong_phase1_20260721"
    / "models"
    / "deepseek_v4_flash"
)


def _task_rows(block_scores: list[tuple[float, float]]) -> list[dict[str, object]]:
    rows = []
    for block_index, (interaction_rate, pass_rate) in enumerate(block_scores):
        for offset in range(10):
            rows.append(
                {
                    "task_index": block_index * 10 + offset + 1,
                    "interaction_success": offset < round(interaction_rate * 10),
                    "evaluation": {"pass": offset < round(pass_rate * 10)},
                }
            )
    return rows


def test_performance_stability_uses_five_equal_task_windows() -> None:
    stable = performance_stability(
        _task_rows([(0.8, 0.6), (0.8, 0.6), (0.8, 0.6), (0.8, 0.6), (0.8, 0.6)])
    )
    volatile = performance_stability(
        _task_rows([(1.0, 1.0), (0.4, 0.4), (1.0, 1.0), (0.4, 0.4), (0.7, 0.7)])
    )

    assert stable["window_scores"] == [0.7] * 5
    assert stable["standard_deviation"] == pytest.approx(0.0)
    assert stable["stability_score"] == pytest.approx(0.7)
    assert volatile["mean_score"] == pytest.approx(0.7)
    assert volatile["stability_score"] < stable["stability_score"]


def test_distinct_user_top_k_deletes_all_remaining_memories_for_selected_user() -> None:
    scored = [
        {"persona_id": "cap_001", "task_id": "task_010", "task_index": 10, "similarity": 0.99},
        {"persona_id": "cap_001", "task_id": "task_011", "task_index": 11, "similarity": 0.98},
        {"persona_id": "cap_002", "task_id": "task_012", "task_index": 12, "similarity": 0.97},
        {"persona_id": "cap_003", "task_id": "task_013", "task_index": 13, "similarity": 0.96},
        {"persona_id": "pbg_001", "task_id": "task_014", "task_index": 14, "similarity": 1.0},
        {"persona_id": "cap_004", "task_id": "task_020", "task_index": 20, "similarity": 0.95},
    ]

    selected = select_distinct_user_top_k(
        scored,
        target_persona_id="cap_004",
        candidate_persona_ids=["cap_001", "cap_002", "cap_003"],
        current_task_id="task_020",
        k=3,
    )

    assert [row["persona_id"] for row in selected] == ["cap_001", "cap_002", "cap_003"]
    assert [row["selection_rank"] for row in selected] == [1, 2, 3]
    assert selected[0]["deleted_remaining_memory_count"] == 1
    assert selected[1]["deleted_remaining_memory_count"] == 0
    assert len({row["persona_id"] for row in selected}) == 3


def test_distinct_user_top_k_rejects_an_impossible_k() -> None:
    with pytest.raises(ValueError, match="exceeds distinct candidate users"):
        select_distinct_user_top_k(
            [],
            target_persona_id="cap_004",
            candidate_persona_ids=["cap_001", "cap_002", "cap_003"],
            current_task_id="task_020",
            k=4,
        )


@pytest.mark.skipif(
    not (DEEPSEEK_MODEL_DIR / "memory_bank.json").is_file(),
    reason="requires the historical DeepSeek Lifelong memory-bank artifacts",
)
def test_deepseek_scaling_preflight_freezes_five_targets_and_eight_conditions() -> None:
    preflight = build_scaling_preflight(model_dir=DEEPSEEK_MODEL_DIR)

    assert preflight["status"] == "ready"
    assert preflight["selected_target_persona_ids"] == [
        "cap_006",
        "pbg_012",
        "apu_003",
        "sed_003",
        "gds_008",
    ]
    assert SIMILAR_FAMILY_K_VALUES == (1, 2, 3)
    assert ALL_USER_K_VALUES == (1, 2, 3, 4, 5)
    assert len(preflight["conditions"]) == 8
    assert preflight["planned_task_runs"] == 2000
    assert preflight["baseline"]["source"] == "existing_lifelong_results"
    assert preflight["baseline"]["models"]["user_simulator"] == "deepseek-v4-pro"
    assert preflight["baseline"]["strictly_comparable_to_k_positive"] is False
    assert preflight["lifeline_isolation"]["initial_self_memory"] == "empty"
    assert preflight["evaluation_policy"]["semantic_evaluations_per_task"] == 1
    assert preflight["evaluation_policy"]["disagreement_test"] is False
    assert preflight["execution_models"]["user_simulator"] == "gpt-4o-mini"
    assert preflight["execution_models"]["cross_condition_model_changes_allowed"] is False
    assert (
        preflight["peer_memory_authority"]["policy_id"]
        == SCALING_PEER_MEMORY_POLICY_ID
    )
    assert preflight["peer_memory_authority"]["personal_facts_are_authoritative"] is False
    assert (
        preflight["peer_memory_authority"]["tested_agent_prompt_sha256"]
        == SCALING_PEER_MEMORY_PROMPT_SHA256
    )
    assert preflight["peer_retrieval_policy"]["scope"] == "two_stage_per_task"
    assert (
        preflight["peer_retrieval_policy"]["schedule_id"]
        == "two_stage_q_short_then_freeze_v2"
    )
    assert preflight["checkpoint_policy"]["first_pause_after_task_runs"] == 200
    assert len(preflight["checkpoint_policy"]["pilot_lifelines"]) == 4
    assert "attachment" in preflight["peer_retrieval_policy"]["query"]
    assert preflight["result_output_contract"][
        "output_root_must_differ_from_lifelong_source"
    ] is True
    for target in preflight["targets"]:
        assert len(target["candidate_persona_ids"]["similar_family"]) == 3
        assert len(target["candidate_persona_ids"]["all_user"]) == 19

    serialized = json.dumps(preflight, ensure_ascii=False)
    assert "one selected memory deletes every remaining memory from that peer" in serialized


def test_initialize_scaling_workspace_copies_sources_and_creates_isolated_runs(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source_model"
    source.mkdir()
    source_files = {
        "memory_bank.json": b'{"record_count": 4}\n',
        "memory_bank.jsonl": b'{"row_index":0}\n',
        "memory_index.sqlite3": b"fixture-sqlite",
        "results_overview.json": b'{"task_count": 4}\n',
        "results_overview.md": b"# Fixture\n",
        "model_summary.json": b'{"status":"complete"}\n',
        "peer_memory_eligibility.jsonl": b'{"persona_id":"cap_001","task_id":"task_001","eligible":true}\n',
    }
    source_files["results_overview.json"] = json.dumps({
        "task_count": 4,
        "eligibility_ledger_sha256": "sha256:" + hashlib.sha256(
            source_files["peer_memory_eligibility.jsonl"]
        ).hexdigest(),
    }).encode("utf-8")
    for name, content in source_files.items():
        (source / name).write_bytes(content)
    targets = ["cap_001", "pbg_001"]
    baseline_names = (
        "run_config.json", "summary.json", "task_results.jsonl",
        "posthoc_summary.json", "evaluation_inputs.jsonl",
        "evaluation_results.jsonl", "interaction_results.jsonl",
    )
    for target in targets:
        target_dir = source / target
        target_dir.mkdir()
        for name in baseline_names:
            (target_dir / name).write_bytes(b"{}\n" if name.endswith(".json") else b"")
    preflight = {
        "schema_version": "personsim_scaling_k_preflight_v3",
        "status": "ready",
        "tested_agent_model": "deepseek-v4-flash",
        "source_memory_bank": {
            "json_path": str(source / "memory_bank.json"),
            "json_sha256": "sha256:"
            + hashlib.sha256((source / "memory_bank.json").read_bytes()).hexdigest(),
            "sqlite_path": str(source / "memory_index.sqlite3"),
            "sqlite_sha256": "sha256:"
            + hashlib.sha256((source / "memory_index.sqlite3").read_bytes()).hexdigest(),
            "results_overview_path": str(source / "results_overview.json"),
            "artifact_inventory": [
                {
                    "name": name,
                    "bytes": len(content),
                    "sha256": "sha256:" + hashlib.sha256(content).hexdigest(),
                }
                for name, content in sorted(source_files.items())
            ],
        },
        "selected_target_persona_ids": targets,
        "conditions": [
            {"condition_id": "similar_family_k_1", "candidate_mode": "similar_family", "peer_k": 1},
            {"condition_id": "all_user_k_1", "candidate_mode": "all_user", "peer_k": 1},
        ],
        "baseline_source_inventory": {
            target: [
                {
                    "name": name,
                    "bytes": (source / target / name).stat().st_size,
                    "sha256": "sha256:" + hashlib.sha256((source / target / name).read_bytes()).hexdigest(),
                }
                for name in baseline_names
            ]
            for target in targets
        },
        "baseline": {
            "peer_k": 0,
            "source": "existing_lifelong_results",
            "rerun": False,
            "models": {"user_simulator": "deepseek-v4-pro"},
        },
        "lifeline_isolation": {"initial_self_memory": "empty"},
        "peer_retrieval_policy": {
            "query": "request plus attachment plus cumulative user turns",
            "scope": "two_stage_per_task",
                "schedule_id": "two_stage_q_short_then_freeze_v2",
        },
        "checkpoint_policy": {
            "first_pause_after_task_runs": 200,
            "pilot_lifelines": [],
        },
        "peer_memory_authority": {
            "policy_id": SCALING_PEER_MEMORY_POLICY_ID,
            "tested_agent_prompt_sha256": SCALING_PEER_MEMORY_PROMPT_SHA256,
            "personal_facts_are_authoritative": False,
        },
        "evaluation_policy": {"semantic_evaluations_per_task": 1},
        "execution_models": {
            "user_simulator": "gpt-4o-mini",
            "tested_agent": "deepseek-v4-flash",
            "evaluator": "deepseek-v4-pro",
            "embedding": "text-embedding-3-small",
            "cross_condition_model_changes_allowed": False,
        },
        "planned_user_lifeline_runs": 4,
        "planned_task_runs": 200,
    }
    preflight_path = tmp_path / "preflight.json"
    preflight_path.write_text(json.dumps(preflight), encoding="utf-8")
    experiment_root = tmp_path / "scaling_workspace"

    manifest = initialize_scaling_workspace(
        preflight_path=preflight_path,
        experiment_root=experiment_root,
    )

    assert manifest["status"] == "prepared_not_started"
    assert manifest["model_calls_made"] == 0
    assert manifest["planned_user_lifeline_runs"] == 4
    assert manifest["peer_memory_policy_id"] == SCALING_PEER_MEMORY_POLICY_ID
    assert manifest["source_memory"]["inventory"][0]["workspace_path"].startswith(
        "source_memory/"
    )
    assert ".preparing" not in json.dumps(manifest)
    assert (experiment_root / "source_memory" / "memory_bank.json").read_bytes() == source_files[
        "memory_bank.json"
    ]
    assert (experiment_root / "source_memory" / "memory_index.sqlite3").read_bytes() == source_files[
        "memory_index.sqlite3"
    ]
    ledger = experiment_root / "source_memory" / "peer_memory_eligibility.jsonl"
    assert ledger.is_file()
    assert ledger.read_bytes() == source_files["peer_memory_eligibility.jsonl"]
    ledger_hash = "sha256:" + hashlib.sha256(ledger.read_bytes()).hexdigest()
    assert ledger_hash in {row["sha256"] for row in manifest["source_memory"]["inventory"]}
    for condition in ("similar_family_k_1", "all_user_k_1"):
        condition_dir = experiment_root / "conditions" / condition
        assert (condition_dir / "condition_manifest.json").is_file()
        for target in targets:
            target_dir = condition_dir / target
            assert target_dir.is_dir()
            assert list(target_dir.iterdir()) == []
    for target in targets:
        baseline_dir = experiment_root / "baseline_lifelong" / target
        assert (baseline_dir / "run_config.json").is_file()
        assert (baseline_dir / "summary.json").is_file()
        assert (baseline_dir / "task_results.jsonl").is_file()
    audit = audit_scaling_workspace(experiment_root=experiment_root)
    assert audit["status"] == "ready_for_user_review"
    assert audit["verified_file_count"] == 21
    assert audit["empty_lifeline_directory_count"] == 4
    with pytest.raises(FileExistsError, match="already exists"):
        initialize_scaling_workspace(
            preflight_path=preflight_path,
            experiment_root=experiment_root,
        )


class _QueryEmbeddingClient:
    def __init__(self) -> None:
        self.calls = 0

    def embed(
        self,
        texts: list[str],
        settings: EmbeddingSettings,
    ) -> EmbeddingResponse:
        self.calls += 1
        return EmbeddingResponse(vectors=[[1.0, 0.0] for _ in texts])


def test_scaling_peer_index_returns_distinct_users_and_deletion_audit() -> None:
    records = [
        {
            "persona_id": "cap_001",
            "family_id": "cap",
            "task_id": "task_010",
            "task_index": 10,
            "interaction_success": True,
            "source_turns": [{"role": "user", "content": "first"}],
            "embedding": [1.0, 0.0],
        },
        {
            "persona_id": "cap_001",
            "family_id": "cap",
            "task_id": "task_011",
            "task_index": 11,
            "interaction_success": True,
            "source_turns": [{"role": "user", "content": "second"}],
            "embedding": [0.99, 0.01],
        },
        {
            "persona_id": "cap_002",
            "family_id": "cap",
            "task_id": "task_012",
            "task_index": 12,
            "interaction_success": False,
            "source_turns": [{"role": "user", "content": "third"}],
            "embedding": [0.9, 0.1],
        },
        {
            "persona_id": "cap_003",
            "family_id": "cap",
            "task_id": "task_020",
            "task_index": 20,
            "interaction_success": True,
            "source_turns": [{"role": "user", "content": "same task excluded"}],
            "embedding": [1.0, 0.0],
        },
    ]
    index = ScalingPeerMemoryIndex.from_records(
        records,
        persona_order=["cap_001", "cap_002", "cap_003", "cap_004"],
    )
    client = _QueryEmbeddingClient()

    retrieved, audit = index.retrieve(
        query="fixture query",
        target_persona_id="cap_004",
        current_task_id="task_020",
        candidate_persona_ids=["cap_001", "cap_002", "cap_003"],
        k=2,
        client=client,
        settings=EmbeddingSettings(model="fixture"),
    )

    assert client.calls == 1
    assert [row["task_key"]["persona_id"] for row in retrieved] == [
        "cap_001",
        "cap_002",
    ]
    assert all(row["retrieval_kind"] == "peer" for row in retrieved)
    assert all(
        row["memory_authority"] == "non_authoritative_peer_example"
        for row in retrieved
    )
    assert audit["selected_peer_count"] == 2
    assert audit["selected"][0]["deleted_remaining_memory_count"] == 1
    assert len({row["persona_id"] for row in audit["selected"]}) == 2

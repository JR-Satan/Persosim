"""Offline backends and the end-to-end offline chain.

These tests keep ``--offline`` honest: every stage must run without a
provider, and the Scaling guard must refuse to mix offline and formal state.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

from personsim_eval.aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from personsim_eval.models import EmbeddingSettings
from personsim_eval.offline import (
    OFFLINE_MODEL_PREFIX,
    OfflineChatClient,
    OfflineEmbeddingClient,
    offline_embedding_settings,
    offline_role_settings,
)
from personsim_eval.offline_server import OfflineRouter, serve
from personsim_eval.scaling_preflight import build_scaling_preflight


from personsim_eval.paths import DATA_DIR
from personsim_eval.population_experience import ELIGIBILITY_FILTER
ALL_TASKS = tuple(f"task_{index:03d}" for index in range(1, 51))


def _run(tmp_path: Path, persona_id: str = "cap_002", *, fail_rate: float = 0.25) -> dict:
    return AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id=persona_id,
            persona_id=persona_id,
            task_ids=ALL_TASKS,
        ),
        client=OfflineChatClient(fail_rate=fail_rate),
        role_settings=offline_role_settings(),
        embedding_client=OfflineEmbeddingClient(),
        embedding_settings=offline_embedding_settings(),
    ).run()


def test_offline_lifeline_completes_all_fifty_tasks(tmp_path: Path) -> None:
    summary = _run(tmp_path)
    assert summary["status"] == "complete"
    assert summary["evaluated_task_count"] == 50
    # Fixed-fraction check failures exercise both pass and fail aggregation.
    assert 0.0 < summary["evaluator_pass_rate"] < 1.0
    config = json.loads((tmp_path / "cap_002" / "run_config.json").read_text(encoding="utf-8"))
    assert all(model.startswith(OFFLINE_MODEL_PREFIX) for model in config["models"].values())
    assert config["embedding_model"].startswith(OFFLINE_MODEL_PREFIX)


def test_offline_verdicts_are_deterministic(tmp_path: Path) -> None:
    first = _run(tmp_path / "a")
    second = _run(tmp_path / "b")
    assert first["evaluator_pass_rate"] == second["evaluator_pass_rate"]
    rows = [
        [json.loads(line)["evaluation"]["pass"] for line in (root / "cap_002" / "task_results.jsonl").read_text().splitlines()]
        for root in (tmp_path / "a", tmp_path / "b")
    ]
    assert rows[0] == rows[1]


def test_retrieval_gate_overrides_a_lenient_evaluator(tmp_path: Path) -> None:
    """With fail_rate=0 the evaluator passes every check it is asked about, yet
    tasks whose required evidence writer was not retrieved must still fail with
    memory_or_continuity_error.  This is the runner's retrieval gate, not the
    evaluator's opinion, so it holds under any evaluator."""
    summary = _run(tmp_path, fail_rate=0.0)
    rows = [json.loads(line) for line in (tmp_path / "cap_002" / "task_results.jsonl").read_text().splitlines()]
    failed = [row for row in rows if not row["evaluation"]["pass"]]
    assert summary["evaluator_pass_rate"] < 1.0
    for row in failed:
        evaluation = row["evaluation"]
        assert not any(evaluation["check_failures"].values()) or any(
            not check["all_required_writers_retrieved"]
            for check in evaluation["retrieval_diagnostics"]["memory_checks"].values()
        )
        assert evaluation["failures"]["memory_or_continuity_error"] is True
        assert {flag for flag, value in evaluation["failures"].items() if value} == {"memory_or_continuity_error"}
    with pytest.raises(ValueError):
        OfflineChatClient(fail_rate=1.5)


def test_offline_embeddings_are_normalized_and_similarity_aware() -> None:
    client = OfflineEmbeddingClient()
    vectors = client.embed(
        ["monthly backup budget review", "monthly backup budget plan", "family dinner privacy"],
        EmbeddingSettings(model="offline"),
    ).vectors
    norms = [sum(value * value for value in vector) for vector in vectors]
    assert all(abs(norm - 1.0) < 1e-9 for norm in norms)
    similar = sum(a * b for a, b in zip(vectors[0], vectors[1]))
    unrelated = sum(a * b for a, b in zip(vectors[0], vectors[2]))
    assert similar > unrelated


def test_offline_bank_is_rejected_by_the_formal_scaling_gate(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "memory_bank.json").write_text(json.dumps({
        "peer_memory_eligibility_filter": "evaluator_pass_true_only_v1",
        "source_task_count": 1000,
        "record_count": 1,
        "records": [{}],
        "persona_ids": [f"p_{index:03d}" for index in range(20)],
        "embedding_model": offline_embedding_settings().model,
        "embedding_dimensions": 64,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="declared filtered 20x50"):
        build_scaling_preflight(model_dir=model_dir)


def test_offline_preflight_rejects_a_formal_bank(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "memory_bank.json").write_text(json.dumps({
        "embedding_model": "text-embedding-3-small", "embedding_dimensions": 1536,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="offline-built memory bank"):
        build_scaling_preflight(model_dir=model_dir, offline=True)


@pytest.mark.parametrize(
    "system, user, expected",
    [
        ("You are the PersonSim post-hoc evaluator.", "{}", "evaluator"),
        ("# ROLE\nYou are a Memory Extractor", "msgs", "mem0_extract"),
        ("x", 'Format the response as a JSON object: {"keywords": [], "tags": []}', "a_mem_analyze"),
        ("x", 'Return should_evolve and actions', "a_mem_evolve"),
        ('Return {"data": [{"source_id": 0, "fact": "..."}]}', "topics", "lightmem_extract"),
        ('You are a Relational Memory Extractor. {"data": [{"source_id": 0, "relation": "..."}]}', "t", "lightmem_relational"),
        ("You are a professional conversation summarization assistant.", "records", "summary"),
        ('"action": "update" | "delete" | "ignore"', "Target memory: a", "lightmem_update"),
    ],
)
def test_router_identifies_every_native_operation(system: str, user: str, expected: str) -> None:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    assert OfflineRouter().classify(messages) == expected


def test_core_chain_uses_generated_external_inputs_and_fresh_outputs(
    synthetic_data_dir: Path, tmp_path: Path,
) -> None:
    """Exercise all 20 x 50 Lifelong and K2 Scaling tasks, not a tiny substitute."""
    from personsim_eval import config as api_config
    assert callable(getattr(api_config, "resolve_api_credentials", None))
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "offline-chain"
    env = dict(os.environ)
    env.update({"PERSOSIM_DATA_DIR": str(synthetic_data_dir),
                "PERSOSIM_OUTPUT_ROOT": str(tmp_path / "outputs"),
                "PERSOSIM_MODEL_CACHE": str(tmp_path / "models"),
                "PERSOSIM_LLM_CONFIG_DIR": str(tmp_path / "no-api-config")})
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(root / "scripts/run_offline_chain.py"),
         "--data-dir", str(synthetic_data_dir), "--output-root", str(output)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout[result.stdout.index("{"):])
    assert report["offline"] is True
    assert report["pipeline_complete"] is True
    assert report["lifelong"]["deepseek_v4_flash"]["tasks"] == 1000
    assert report["lifelong"]["deepseek_v4_flash"]["evaluated"] == 1000
    assert report["population_experience"]["source_tasks"] == 1000
    assert 0 < report["population_experience"]["evaluator_pass_records"] < 1000
    assert report["population_experience"]["filter"] == ELIGIBILITY_FILTER
    assert report["population_experience"]["qualification_passed"] is True
    assert report["scaling"]["peer_k"] == 2
    assert report["scaling"]["tasks"] == report["scaling"]["evaluated"] == 1000
    assert report["scaling"]["workspace_status"] == "complete"
    audit = report["peer_retrieval_audit"]
    assert audit["passed"] is True
    assert audit["executed_retrieval_stages"] == 2000  # opening and clarification per task
    assert audit["target_user_leaks"] == audit["duplicate_peer_users"] == audit["stages_without_k_peers"] == 0
    assert audit["current_task_leaks"] == audit["peer_budget_excesses"] == audit["unqualified_peer_records"] == 0
    assert not (tmp_path / "no-api-config").exists()
    assert not output.is_relative_to(root)


@pytest.mark.loopback
def test_loopback_server_speaks_the_openai_wire_format() -> None:
    server = serve(port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def post(path: str, body: dict) -> dict:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1{path}",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.load(response)

        chat = post("/chat/completions", {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "You are a Memory Extractor"},
                {"role": "user", "content": "I budget $80 a week."},
            ],
        })
        assert json.loads(chat["choices"][0]["message"]["content"])["memory"]
        assert chat["usage"]["total_tokens"] > 0
        embedding = post("/embeddings", {"model": "text-embedding-3-small", "input": ["a", "b"], "dimensions": 16})
        assert [len(row["embedding"]) for row in embedding["data"]] == [16, 16]
    finally:
        server.shutdown()
        server.server_close()

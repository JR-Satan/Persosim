from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from examples.generate_synthetic_data import FAMILIES, MANIFEST_NAME, SOURCE_ROOT, generate_synthetic_data
from personsim_eval.aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from personsim_eval.aggregate_runtime import AggregateRuntimeValidationError, load_aggregate_runtime
from personsim_eval.offline import OfflineChatClient, OfflineEmbeddingClient, offline_embedding_settings, offline_role_settings
from personsim_eval.paths import DATA_DIR, OUTPUT_ROOT
from synthetic_test_helpers import assert_task_contract, read_json, verified_manifest


def test_root_fixture_is_external_and_precedes_runtime_imports(synthetic_data_dir: Path) -> None:
    assert DATA_DIR == synthetic_data_dir
    assert os.environ["PERSOSIM_DATA_DIR"] == str(synthetic_data_dir)
    assert not DATA_DIR.is_relative_to(SOURCE_ROOT)
    assert not OUTPUT_ROOT.is_relative_to(SOURCE_ROOT)
    assert not (synthetic_data_dir / "100user_lifeline.json").exists()


def test_default_population_counts_order_contracts_and_hashes(synthetic_data_dir: Path) -> None:
    manifest = verified_manifest(synthetic_data_dir)
    bundle = load_aggregate_runtime(synthetic_data_dir)
    assert len(bundle.persona_ids) == 20
    assert Counter(user.split("_")[0] for user in bundle.persona_ids) == {family: 4 for family in FAMILIES}
    assert len(bundle.task_keys) == len(bundle.eligible_task_keys) == 1000
    assert not bundle.excluded_task_keys
    assert manifest["datasets"] == {"20user": {"users": 20, "tasks": 1000, "eligible_tasks": 1000}}
    personas = [json.loads(line) for line in (synthetic_data_dir / "persona_instances_5x20.jsonl").read_text().splitlines()]
    assert [row["instance_id"] for row in personas] == list(bundle.persona_ids)
    assert all(row["demographics"] and row["persona_axes"] and row["domain_profiles"]["personal"] for row in personas)
    assert_task_contract(bundle.runtime_payload, bundle.eval_payload)


def test_generated_facts_exercise_each_memory_operation_and_temporal_relation(synthetic_data_dir: Path, tmp_path: Path) -> None:
    bundle = load_aggregate_runtime(synthetic_data_dir)
    operations = {task["memory"]["operation"] for task in bundle._eval_tasks.values()}
    assert operations == {"seed", "recall", "stale", "conflict", "boundary"}
    for user in bundle.persona_ids:
        runner = AggregateLifelineRunner(
            AggregateRunConfig(data_dir=synthetic_data_dir, output_root=tmp_path, run_id="preflight", persona_id=user),
            client=OfflineChatClient(), role_settings=offline_role_settings(),
            embedding_client=OfflineEmbeddingClient(), embedding_settings=offline_embedding_settings(),
        )
        assert runner.preflight()["dependency_closed"] is True
        for task_id in ("task_009", "task_019"):
            projection = bundle._eval_tasks[(user, task_id)]
            references = projection["memory"]["memory_references"]
            assert Counter(reference["status_at_task"] for reference in references) == {"current": 1, "superseded": 1}
        dependency = bundle._eval_tasks[(user, "task_015")]
        facts = {fact["fact_id"]: fact for fact in bundle._eval_lifelines[user]["state_authority"]["facts"]}
        assert {facts[ref["fact_id"]]["writer_task_id"] for ref in dependency["memory"]["memory_references"]} == {"task_001", "task_009"}
        boundary = bundle._eval_tasks[(user, "task_022")]
        assert boundary["need_exact"][0]["answer_policy"] == "must_not_disclose"


def test_optional_full_population_preserves_the_twenty_user_subset(synthetic_100_data_dir: Path, synthetic_data_dir: Path) -> None:
    manifest = verified_manifest(synthetic_100_data_dir)
    bundle = load_aggregate_runtime(synthetic_100_data_dir, dataset="100user")
    assert len(bundle.persona_ids) == 100
    assert len(bundle.task_keys) == len(bundle.eligible_task_keys) == 5000
    assert Counter(user.split("_")[0] for user in bundle.persona_ids) == {family: 20 for family in FAMILIES}
    assert set(load_aggregate_runtime(synthetic_data_dir).persona_ids) <= set(bundle.persona_ids)
    for name in ("20user_lifeline.json", "20user_eval.json"):
        assert (synthetic_100_data_dir / name).read_bytes() == (synthetic_data_dir / name).read_bytes()
    assert manifest["population"]["users"] == 100
    assert_task_contract(bundle.runtime_payload, bundle.eval_payload)


def test_generation_is_byte_deterministic_and_never_overwrites(tmp_path: Path) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    generate_synthetic_data(first)
    generate_synthetic_data(second)
    for name in (*verified_manifest(first)["files"], MANIFEST_NAME):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    before = (first / MANIFEST_NAME).read_bytes()
    with pytest.raises(FileExistsError):
        generate_synthetic_data(first)
    assert (first / MANIFEST_NAME).read_bytes() == before


@pytest.mark.parametrize("users", [0, 4, 50, 101, 20.0, "20"])
def test_generator_rejects_unsupported_population_without_writing(tmp_path: Path, users: int) -> None:
    target = tmp_path / "not-created"
    with pytest.raises(ValueError, match="20 or 100"):
        generate_synthetic_data(target, users=users)
    assert not target.exists()


def test_generator_rejects_source_locations_and_symlink_aliases(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        generate_synthetic_data(SOURCE_ROOT / "synthetic-must-not-exist")
    link = tmp_path / "source-link"
    link.symlink_to(SOURCE_ROOT, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        generate_synthetic_data(link / "synthetic-must-not-exist")
    assert not (SOURCE_ROOT / "synthetic-must-not-exist").exists()


def test_generator_cli_runs_from_a_non_repository_working_directory(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(SOURCE_ROOT / "examples/generate_synthetic_data.py"), "--output-dir", str(tmp_path / "inputs")],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["users"] == 20
    assert verified_manifest(tmp_path / "inputs")["provenance"]["benchmark_results"] is False


@pytest.mark.parametrize("hidden", ["need_exact", "state_authority", "writer_edges"])
def test_synthetic_inputs_do_not_relax_hidden_authority_validation(tmp_path: Path, hidden: str) -> None:
    generate_synthetic_data(tmp_path / "inputs")
    path = tmp_path / "inputs/20user_lifeline.json"
    runtime = read_json(path)
    runtime["lifelines"][0]["tasks"][0][hidden] = {}
    path.write_text(json.dumps(runtime))
    with pytest.raises(AggregateRuntimeValidationError, match="hidden authority|runtime task contract"):
        load_aggregate_runtime(path.parent)

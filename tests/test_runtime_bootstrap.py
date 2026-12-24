from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from examples.generate_synthetic_data import MANIFEST_NAME, SOURCE_ROOT, generate_synthetic_data
from personsim_eval import paths
from personsim_eval.exact_tokenizer import (
    CL100K_TOKENIZER_CACHE_KEY, TOKENIZER_CACHE_KEY,
    cl100k_tokenizer_resource_path, tokenizer_resource_path,
)
from scripts import preflight_aggregate_runner, run_offline_chain
import setup_runtime as setup
from synthetic_test_helpers import read_json, verified_manifest


def _forbid_preparation(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("read-only check attempted preparation, download, or test execution")
    monkeypatch.setattr(setup.venv.EnvBuilder, "create", forbidden)
    monkeypatch.setattr(setup.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(setup, "prepare_tokenizer", forbidden)
    monkeypatch.setattr(setup, "prefetch_native_models", forbidden)
    monkeypatch.setattr(setup, "_run", forbidden)


def test_read_only_input_verification_never_copies_and_hashes_are_enforced(synthetic_data_dir: Path, tmp_path: Path, monkeypatch) -> None:
    before = verified_manifest(synthetic_data_dir)
    monkeypatch.setattr(setup.shutil, "copyfile", lambda *_args, **_kwargs: pytest.fail("inputs must not be copied"))
    assert setup.verify_inputs(synthetic_data_dir) == synthetic_data_dir
    assert verified_manifest(synthetic_data_dir) == before
    generated = tmp_path / "tampered"
    generate_synthetic_data(generated)
    path = generated / "20user_eval.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="mismatch"):
        setup.verify_inputs(generated)
    assert path.read_bytes().endswith(b" ")


def test_default_checks_need_no_full_release_inputs(synthetic_data_dir: Path) -> None:
    assert setup.verify_inputs(synthetic_data_dir) == synthetic_data_dir
    with pytest.raises(ValueError, match="requested runtime"):
        setup.verify_inputs(synthetic_data_dir, full_release=True)


def test_input_manifest_rejects_traversal_without_reading_outside(tmp_path: Path) -> None:
    source = tmp_path / "inputs"
    generate_synthetic_data(source)
    manifest = read_json(source / MANIFEST_NAME)
    manifest["files"]["../outside"] = {"bytes": 1, "sha256": "0" * 64}
    (source / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="contained"):
        setup.verify_inputs(source)


def test_check_only_missing_inputs_creates_nothing(tmp_path: Path, monkeypatch, capsys) -> None:
    _forbid_preparation(monkeypatch)
    cache = tmp_path / "tokenizer-missing"
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(cache))
    monkeypatch.setattr(setup, "MODEL_CACHE", tmp_path / "models-missing")
    assert setup.main(["--check-only", "--inputs", str(tmp_path / "inputs-missing"),
                       "--core-venv", str(tmp_path / "core-missing")]) == 1
    assert "external inputs" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_check_only_missing_core_environment_is_read_only(synthetic_data_dir: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    _forbid_preparation(monkeypatch)
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(tmp_path / "tokenizer-missing"))
    monkeypatch.setattr(setup, "MODEL_CACHE", tmp_path / "models-missing")
    before = verified_manifest(synthetic_data_dir)
    assert setup.main(["--check-only", "--inputs", str(synthetic_data_dir), "--core-venv", str(tmp_path / "core-missing")]) == 1
    assert "core packages" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    assert verified_manifest(synthetic_data_dir) == before


def test_check_only_missing_tokenizer_does_not_create_cache(synthetic_data_dir: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    _forbid_preparation(monkeypatch)
    monkeypatch.setattr(setup, "install_core", lambda **_kwargs: Path(sys.executable))
    monkeypatch.setattr(setup, "verify_packages", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(setup, "_capture", lambda *_args, **_kwargs: pytest.fail("missing tokenizer must fail before runtime validation"))
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(tmp_path / "tokenizer-missing"))
    monkeypatch.setattr(setup, "MODEL_CACHE", tmp_path / "models-missing")
    assert setup.main(["--check-only", "--inputs", str(synthetic_data_dir)]) == 1
    assert "tokenizer resource" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_explicit_local_tokenizer_preparation_verifies_and_uses_external_cache(tmp_path: Path, monkeypatch) -> None:
    source = tokenizer_resource_path()
    cl100k_source = cl100k_tokenizer_resource_path()
    cache = tmp_path / "prepared-tokenizer"
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(cache))
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("local preparation must not download"))
    assert setup.prepare_tokenizer(source, cl100k_source) == cache
    assert {path.name for path in cache.iterdir()} == {TOKENIZER_CACHE_KEY, CL100K_TOKENIZER_CACHE_KEY}
    assert (cache / TOKENIZER_CACHE_KEY).read_bytes() == source.read_bytes()
    assert (cache / CL100K_TOKENIZER_CACHE_KEY).read_bytes() == cl100k_source.read_bytes()
    assert setup.verify_tokenizer() == cache
    assert setup.verify_cl100k_tokenizer() == cache
    assert not cache.is_relative_to(SOURCE_ROOT)


def test_bad_local_tokenizer_is_rejected_before_cache_creation(tmp_path: Path, monkeypatch) -> None:
    bad = tmp_path / "invalid.table"
    bad.write_bytes(b"not a tokenizer")
    cache = tmp_path / "not-created"
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(cache))
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("local input must not download"))
    with pytest.raises(ValueError, match="mismatch"):
        setup.prepare_tokenizer(bad)
    assert not cache.exists()


@pytest.mark.parametrize("winner", ["PERSOSIM_TOKENIZER_CACHE", "TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR", "home"])
def test_cache_environment_precedence_matches_paths_setup_and_exact_adapter(tmp_path: Path, monkeypatch, winner: str) -> None:
    for name in ("PERSOSIM_TOKENIZER_CACHE", "TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(paths, "CACHE_ROOT", tmp_path / "home")
    if winner == "PERSOSIM_TOKENIZER_CACHE":
        monkeypatch.setenv("DATA_GYM_CACHE_DIR", str(tmp_path / "legacy"))
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "tiktoken"))
    if winner in {"PERSOSIM_TOKENIZER_CACHE", "TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"}:
        selected = tmp_path / winner.lower()
        monkeypatch.setenv(winner, str(selected))
    else:
        selected = tmp_path / "home/tokenizer"
    assert paths.configure_tokenizer_cache() == selected
    assert tokenizer_resource_path() == selected / TOKENIZER_CACHE_KEY
    assert setup._env()["TIKTOKEN_CACHE_DIR"] == str(selected)
    assert not selected.exists()


def test_native_python_version_is_validated_before_any_preparation(tmp_path: Path, monkeypatch, capsys) -> None:
    _forbid_preparation(monkeypatch)
    monkeypatch.setattr(setup, "_version", lambda *_args: (3, 12))
    assert setup.main(["--native", "a_mem", "--install-native", "--native-python", str(tmp_path / "python"), "--skip-check"]) == 1
    assert "native Python compatibility" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    assert setup.TORCH_VERSION == "2.5.1"


def test_package_preparation_requires_no_real_or_synthetic_inputs(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(setup, "install_core", lambda **kwargs: calls.append(kwargs) or Path(sys.executable))
    monkeypatch.setattr(setup, "verify_packages", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(setup, "verify_inputs", lambda *_args, **_kwargs: pytest.fail("package-only preparation needs no inputs"))
    monkeypatch.setattr(setup, "prepare_tokenizer", lambda *_args, **_kwargs: pytest.fail("no implicit tokenizer preparation"))
    assert setup.main(["--install-core", "--skip-check"]) == 0
    assert calls[0]["install"] is True


def test_model_prefetch_env_uses_adapters_actual_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(setup, "MODEL_CACHE", tmp_path / "models")
    env = setup._env()
    expected = tmp_path / "models/huggingface/hub"
    assert env["HF_HUB_CACHE"] == env["SENTENCE_TRANSFORMERS_HOME"] == str(expected)
    assert not (tmp_path / "models").exists()


def test_explicit_model_prefetch_targets_actual_adapter_cache_and_verifies_manifest(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / "models"
    hub = cache / "huggingface/hub"
    name = setup.NATIVE_HF_MODELS["a_mem"][0]
    definition = setup.model_spec(name)
    snapshot = hub / ("models--" + name.replace("/", "--")) / "snapshots" / definition["revision"]
    snapshot.mkdir(parents=True)
    for required in definition["required_files"]:
        target = snapshot / required
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{"synthetic_test_file": true}')
    (snapshot / "model.safetensors").write_bytes(b"synthetic-test-weights")
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    commands = []

    def capture(command, *, env):
        commands.append((command, env))
        return json.dumps({setup.NATIVE_HF_MODELS["a_mem"][0]: str(snapshot)})

    monkeypatch.setattr(setup, "_capture", capture)
    setup.prefetch_native_models("a_mem", Path(sys.executable))
    command, env = commands[0]
    assert command[-2] == hub
    assert json.loads(command[-1])[name]["revision"] == definition["revision"]
    assert "revision=spec[" in command[-3]
    assert env["PERSOSIM_MODEL_CACHE"] == str(cache)
    assert env["HF_HUB_CACHE"] == env["SENTENCE_TRANSFORMERS_HOME"] == str(hub)
    assert env["HF_HUB_OFFLINE"] == "0"  # Only the explicit preparation branch.
    manifest = cache / setup.NATIVE_MODEL_MANIFEST
    before = manifest.read_bytes()
    setup.verify_native_models("a_mem")
    assert manifest.read_bytes() == before
    (snapshot / "config.json").write_text("changed")
    with pytest.raises(ValueError, match="mismatch"):
        setup.verify_native_models("a_mem")


def test_missing_native_models_are_a_read_only_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(setup, "MODEL_CACHE", tmp_path / "models-missing")
    monkeypatch.setattr(setup, "prefetch_native_models", lambda *_args: pytest.fail("checks must not prefetch"))
    with pytest.raises(FileNotFoundError):
        setup.verify_native_models("a_mem")
    assert not list(tmp_path.iterdir())
    setup.verify_native_models("mem0")  # This adapter has no local public model.


def test_chain_reports_an_unready_shared_helper_before_writing(tmp_path: Path, monkeypatch, capsys) -> None:
    from personsim_eval import config as api_config
    monkeypatch.delattr(api_config, "resolve_api_credentials", raising=False)
    output = tmp_path / "not-created"
    with pytest.raises(SystemExit) as error:
        run_offline_chain.main(["--output-root", str(output)])
    assert error.value.code == 2
    assert "shared config.resolve_api_credentials helper" in capsys.readouterr().err
    assert not output.exists()


def test_preflight_default_output_is_path_module_output_root() -> None:
    args = preflight_aggregate_runner.build_parser().parse_args([])
    assert args.output_root == paths.OUTPUT_ROOT
    assert args.data_dir == paths.DATA_DIR


@pytest.mark.parametrize("defect,field", [
    ("task", "current_task_leaks"),
    ("budget", "peer_budget_excesses"),
    ("qualification", "unqualified_peer_records"),
])
def test_chain_peer_audit_rejects_task_budget_and_qualification_leaks(tmp_path: Path, defect: str, field: str) -> None:
    directory = tmp_path / "conditions/all_user_k_2/cap_001"
    directory.mkdir(parents=True)
    selected = [
        {"persona_id": "cap_002", "task_id": "task_009", "visible_token_count": 200},
        {"persona_id": "cap_003", "task_id": "task_010", "visible_token_count": 300},
    ]
    row = {"task_key": {"persona_id": "cap_001", "task_id": "task_001"},
           "retrievals_by_turn": [{"retrieval_executed": True, "peer_token_budget_per_source_user": 2048,
                                   "selected": selected}]}
    qualified = {("cap_002", "task_009"), ("cap_003", "task_010")}
    path = directory / "peer_retrievals.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert run_offline_chain.audit_peer_retrievals(tmp_path, peer_k=2, qualified_source_keys=qualified)["passed"]
    if defect == "task":
        selected[0]["task_id"] = "task_001"
    elif defect == "budget":
        selected[0]["visible_token_count"] = 2049
    else:
        qualified.remove(("cap_002", "task_009"))
    path.write_text(json.dumps(row) + "\n")
    report = run_offline_chain.audit_peer_retrievals(tmp_path, peer_k=2, qualified_source_keys=qualified)
    assert not report["passed"] and report[field] == 1


def test_preflight_cli_works_without_api_config_from_non_repo_cwd(synthetic_data_dir: Path, tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    env = dict(os.environ)
    env["PERSOSIM_LLM_CONFIG_DIR"] = str(tmp_path / "no-api-config")
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(SOURCE_ROOT / "scripts/preflight_aggregate_runner.py"),
         "--data-dir", str(synthetic_data_dir), "--report", str(report)],
        cwd=tmp_path, env=env, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert read_json(report)["model_call_count"] == 0
    assert read_json(report)["selected_task_count"] == 10
    assert not (tmp_path / "no-api-config").exists()


def test_setup_bootstraps_without_any_site_packages_or_resources(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PERSOSIM_TOKENIZER_CACHE"] = str(tmp_path / "missing-tokenizer")
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(SOURCE_ROOT / "setup_runtime.py"), "--help"],
        cwd=tmp_path, env=env, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--install-core" in result.stdout and "--prepare-tokenizer" in result.stdout
    assert not list(tmp_path.iterdir())


def test_read_only_setup_cli_succeeds_with_prepared_resources_from_non_repo_cwd(synthetic_data_dir: Path, tmp_path: Path) -> None:
    before = verified_manifest(synthetic_data_dir)
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(SOURCE_ROOT / "setup_runtime.py"), "--check-only",
         "--inputs", str(synthetic_data_dir), "--core-venv", str(Path(sys.executable).parents[1])],
        cwd=tmp_path, env=dict(os.environ), text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "read-only runtime checks passed" in result.stdout
    assert not list(tmp_path.iterdir())
    assert verified_manifest(synthetic_data_dir) == before

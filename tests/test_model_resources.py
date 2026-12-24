"""Public-model inventory and pinned-environment checks with artificial resources.

No public model weights or heavyweight native classes are loaded by this suite.
The offline loader snippet is exercised using isolated stand-in modules.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import sys
import types

import pytest

import setup_runtime as setup
from personsim_eval import model_resources


MINILM = "sentence-transformers/all-MiniLM-L6-v2"
LLMLINGUA = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"


def _files(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def _snapshot(cache: Path, name: str = MINILM) -> Path:
    definition = setup.model_spec(name)
    snapshot = cache / "huggingface/hub" / ("models--" + name.replace("/", "--")) / "snapshots" / definition["revision"]
    snapshot.mkdir(parents=True)
    for filename in definition["required_files"]:
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"artificial_resource": true}')
    (snapshot / definition["weight_alternatives"][0]).write_bytes(b"artificial-weight-fixture")
    return snapshot


def _inventory(cache: Path, snapshots: dict[str, Path]) -> dict:
    models = {}
    for name, snapshot in snapshots.items():
        definition = setup.model_spec(name)
        files = {path.relative_to(cache).as_posix(): {"bytes": path.stat().st_size,
                                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                 for path in snapshot.rglob("*") if path.is_file()}
        models[name] = {"revision": definition["revision"], "license": definition["license"], "files": files}
    result = {"schema_version": setup.NATIVE_MODEL_MANIFEST_SCHEMA, "models": models}
    (cache / setup.NATIVE_MODEL_MANIFEST).write_text(json.dumps(result))
    return result


def _fake_prefetch(monkeypatch, snapshots: dict[str, Path]) -> list:
    commands = []
    def capture(command, *, env):
        commands.append((command, env))
        return json.dumps({name: str(path) for name, path in snapshots.items()})
    monkeypatch.setattr(setup, "_capture", capture)
    return commands


def test_public_specifications_are_fixed_and_aliases_use_the_same_snapshot(tmp_path: Path) -> None:
    mini = model_resources.model_spec(MINILM)
    ling = model_resources.model_spec(LLMLINGUA)
    assert mini["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert ling["revision"] == "5f0c82792b7ea14c6484e015b6a072009496b7f2"
    assert mini["license"] == ling["license"] == "Apache-2.0"
    assert model_resources.model_spec("all-MiniLM-L6-v2") == mini
    snapshot = _snapshot(tmp_path)
    assert model_resources.pinned_model_path("all-MiniLM-L6-v2", tmp_path) == snapshot


@pytest.mark.parametrize("defect", ["list", "model-list", "revision", "traversal", "license"])
def test_public_specification_rejects_invalid_metadata(tmp_path: Path, monkeypatch, defect: str) -> None:
    value = json.loads(model_resources.MODEL_SPEC_PATH.read_text())
    if defect == "list":
        value = []
    elif defect == "model-list":
        value["models"] = []
    elif defect == "revision":
        value["models"][MINILM]["revision"] = "main"
    elif defect == "traversal":
        value["models"][MINILM]["required_files"] = ["../config.json"]
    else:
        value["models"][MINILM]["license"] = "unreviewed"
    manifest = tmp_path / "spec.json"
    manifest.write_text(json.dumps(value))
    monkeypatch.setattr(model_resources, "MODEL_SPEC_PATH", manifest)
    with pytest.raises(ValueError):
        model_resources.model_spec(MINILM)


@pytest.mark.parametrize("defect", ["unrelated-only", "missing-weights", "wrong-revision", "wrong-model"])
def test_prefetch_rejects_incomplete_or_wrong_snapshots_before_persisting_inventory(tmp_path: Path, monkeypatch, defect: str) -> None:
    cache = tmp_path / "models"
    snapshot = _snapshot(cache)
    if defect == "unrelated-only":
        for path in snapshot.rglob("*"):
            if path.is_file():
                path.unlink()
        (snapshot / "README.md").write_text("unrelated artificial content")
    elif defect == "missing-weights":
        (snapshot / "model.safetensors").unlink()
    else:
        destination = snapshot.parent / ("0" * 40) if defect == "wrong-revision" else cache / "huggingface/hub/models--other/snapshots" / snapshot.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        snapshot.rename(destination)
        snapshot = destination
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    _fake_prefetch(monkeypatch, {MINILM: snapshot})
    before = _files(cache)
    with pytest.raises((ValueError, FileNotFoundError)):
        setup.prefetch_native_models("a_mem", Path(sys.executable))
    assert _files(cache) == before
    assert not (cache / setup.NATIVE_MODEL_MANIFEST).exists()


@pytest.mark.parametrize("defect", ["unrelated-only", "missing-weights", "extra-file", "revision", "license", "hash", "invalid-json", "format"])
def test_read_only_inventory_verification_rejects_resource_defects(tmp_path: Path, monkeypatch, defect: str) -> None:
    cache = tmp_path / "models"
    snapshot = _snapshot(cache)
    inventory = _inventory(cache, {MINILM: snapshot})
    if defect == "unrelated-only":
        for path in snapshot.rglob("*"):
            if path.is_file():
                path.unlink()
        (snapshot / "README.md").write_text("unrelated artificial content")
        _inventory(cache, {MINILM: snapshot})
    elif defect == "missing-weights":
        (snapshot / "model.safetensors").unlink()
        _inventory(cache, {MINILM: snapshot})
    elif defect == "extra-file":
        (snapshot / "unexpected.json").write_text('{"extra": true}')
    elif defect == "invalid-json":
        (snapshot / "tokenizer.json").write_text('"invalid tokenizer structure"')
        _inventory(cache, {MINILM: snapshot})
    elif defect == "hash":
        (snapshot / "config.json").write_text('{"modified": true}')
    else:
        if defect == "revision":
            inventory["models"][MINILM]["revision"] = "0" * 40
        elif defect == "license":
            inventory["models"][MINILM]["license"] = "unreviewed"
        else:
            inventory["schema_version"] = "unsupported"
        (cache / setup.NATIVE_MODEL_MANIFEST).write_text(json.dumps(inventory))
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    monkeypatch.setattr(setup, "_capture", lambda *_args, **_kwargs: pytest.fail("invalid inventory reached a model loader"))
    before = _files(cache)
    with pytest.raises(ValueError):
        setup.verify_native_models("a_mem", python=Path(sys.executable))
    assert _files(cache) == before


def test_canonical_snapshot_directory_cannot_alias_another_revision(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path)
    actual = snapshot.parent / ("0" * 40)
    snapshot.rename(actual)
    snapshot.symlink_to(actual, target_is_directory=True)
    with pytest.raises(ValueError, match="fixed model and revision"):
        model_resources.pinned_model_path(MINILM, tmp_path)


@pytest.mark.parametrize("defect", ["outside-file", "directory-link", "nonregular"])
def test_inventory_rejects_untracked_links_and_nonregular_files(tmp_path: Path, monkeypatch, defect: str) -> None:
    cache = tmp_path / "models"
    snapshot = _snapshot(cache)
    if defect == "outside-file":
        outside = tmp_path / "outside"
        outside.write_text("artificial external file")
        (snapshot / "extra.txt").symlink_to(outside)
    elif defect == "directory-link":
        directory = cache / "another-directory"
        directory.mkdir()
        (snapshot / "extra-directory").symlink_to(directory, target_is_directory=True)
    else:
        import os
        os.mkfifo(snapshot / "fifo")
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    with pytest.raises(ValueError):
        setup._snapshot_inventory(MINILM, snapshot)


def test_hub_blob_file_links_inside_the_cache_are_verified_in_place(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / "models"
    snapshot = _snapshot(cache)
    weights = snapshot / "model.safetensors"
    blob = snapshot.parents[1] / "blobs/artificial-blob"
    blob.parent.mkdir()
    weights.rename(blob)
    weights.symlink_to(blob)
    _inventory(cache, {MINILM: snapshot})
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    monkeypatch.setattr(setup, "_capture", lambda *_args, **_kwargs: pytest.fail("inventory-only check loaded models"))
    before = _files(cache)
    setup.verify_native_models("a_mem")
    assert _files(cache) == before


def test_offline_loader_snippet_uses_local_paths_and_no_downloads(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / "models"
    snapshots = {name: _snapshot(cache, name) for name in (MINILM, LLMLINGUA)}
    _inventory(cache, snapshots)
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    calls = []
    sentence = types.ModuleType("sentence_transformers")
    def load_sentence(path, **kwargs):
        calls.append(("sentence", path, kwargs))
        return object()
    sentence.SentenceTransformer = load_sentence
    transformers = types.ModuleType("transformers")
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append(("tokenizer", path, kwargs))
            return object()
    class AutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append(("model", path, kwargs))
            return object()
    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModelForTokenClassification = AutoModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    def capture(command, *, env):
        assert command[1:4] == ["-I", "-B", "-c"]
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        monkeypatch.setattr(sys, "argv", ["loader", command[-1]])
        with redirect_stdout(io.StringIO()):
            exec(compile(command[-2], "offline-model-loader", "exec"), {})
        return "fixed public models loaded locally\n"
    monkeypatch.setattr(setup, "_capture", capture)
    monkeypatch.setattr(setup, "_run", lambda *_args, **_kwargs: pytest.fail("verification installed packages"))
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("verification downloaded resources"))
    before = _files(cache)
    setup.verify_native_models("structmem", python=Path(sys.executable))
    assert [(kind, path) for kind, path, kwargs in calls] == [
        ("sentence", str(snapshots[MINILM])), ("tokenizer", str(snapshots[LLMLINGUA])),
        ("model", str(snapshots[LLMLINGUA])),
    ]
    assert all(kwargs["local_files_only"] is True for _, _, kwargs in calls)
    assert calls[0][2]["device"] == "cpu"
    assert _files(cache) == before


@pytest.mark.parametrize("system", ["a_mem", "structmem", "lightmem"])
def test_check_only_requests_offline_model_load_and_never_prepares(synthetic_data_dir: Path, tmp_path: Path, monkeypatch, system: str) -> None:
    monkeypatch.setattr(setup, "validate_native_python", lambda *_args: None)
    monkeypatch.setattr(setup, "install_core", lambda **_kwargs: Path(sys.executable))
    monkeypatch.setattr(setup, "install_native", lambda *_args, **_kwargs: Path(sys.executable))
    monkeypatch.setattr(setup, "verify_packages", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(setup, "verify_tokenizer", lambda: None)
    for name in ("prefetch_native_models", "prepare_tokenizer", "_run"):
        monkeypatch.setattr(setup, name, lambda *_args, **_kwargs: pytest.fail("read-only checking attempted preparation"))
    calls = []
    monkeypatch.setattr(setup, "verify_native_models", lambda selected, **kwargs: calls.append((selected, kwargs)))
    monkeypatch.setattr(setup, "offline_check", lambda *_args, **_kwargs: None)
    assert setup.main(["--check-only", "--inputs", str(synthetic_data_dir), "--native", system]) == 0
    assert calls == [(system, {"python": Path(sys.executable)})]
    assert not list(tmp_path.iterdir())


def _package_capture(monkeypatch, *, mismatches: dict[str, str | None] | None = None):
    expected_records = []
    def capture(command, *, env):
        expected = json.loads(command[-1])
        expected_records.append(expected)
        def version(name):
            if name in (mismatches or {}):
                value = mismatches[name]
                if value is None:
                    raise importlib.metadata.PackageNotFoundError(name)
                return value
            wanted = expected[name]
            return wanted.removeprefix("==").removeprefix(">=") if wanted else "1.0"
        monkeypatch.setattr(importlib.metadata, "version", version)
        monkeypatch.setattr(sys, "argv", ["verify", command[-1]])
        output = io.StringIO()
        with redirect_stdout(output):
            exec(compile(command[-2], "package-version-verifier", "exec"), {})
        return output.getvalue()
    monkeypatch.setattr(setup, "_capture", capture)
    return expected_records


def test_core_version_check_consumes_the_complete_exact_lock(monkeypatch) -> None:
    expected = _package_capture(monkeypatch)
    setup.verify_packages(Path(sys.executable))
    locked = {line.split("==")[0]: "==" + line.split("==")[1]
              for line in (setup.REQUIREMENTS / "core-lock.txt").read_text().splitlines()
              if line and not line.startswith("#")}
    assert len(locked) == 27 and expected == [locked]


@pytest.mark.parametrize("defect", [{"tiktoken": "0.1.0"}, {"openai": None}])
def test_version_check_rejects_mismatch_and_missing_packages(monkeypatch, defect: dict) -> None:
    _package_capture(monkeypatch, mismatches=defect)
    with pytest.raises(ValueError, match="tiktoken:version-mismatch|openai:missing"):
        setup.verify_packages(Path(sys.executable))


def test_native_minimum_specifier_and_cpu_local_version_are_respected(monkeypatch) -> None:
    _package_capture(monkeypatch, mismatches={"rank-bm25": "0.2.3", "torch": "2.5.1+cpu"})
    setup.verify_packages(Path(sys.executable), system="lightmem")
    _package_capture(monkeypatch, mismatches={"rank-bm25": "0.2.1"})
    with pytest.raises(ValueError, match="rank-bm25:version-mismatch"):
        setup.verify_packages(Path(sys.executable), system="lightmem")


def test_core_install_selects_exact_lock_without_requiring_inputs(tmp_path: Path, monkeypatch) -> None:
    env = tmp_path / "core"
    python = setup._python(env)
    python.parent.mkdir(parents=True)
    python.write_bytes(b"artificial interpreter")
    monkeypatch.setattr(setup, "_version", lambda *_args: (3, 11))
    commands = []
    monkeypatch.setattr(setup, "_run", lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(setup.venv.EnvBuilder, "create", lambda *_args: pytest.fail("existing environment must be reused"))
    assert setup.install_core(install=True, env_dir=env) == python
    assert commands == [[python, "-m", "pip", "install", "-q", "-r", setup.REQUIREMENTS / "core-lock.txt", "-e", setup.ROOT]]


def test_unsupported_existing_core_python_fails_before_installation(tmp_path: Path, monkeypatch) -> None:
    env = tmp_path / "core"
    python = setup._python(env)
    python.parent.mkdir(parents=True)
    python.write_bytes(b"artificial interpreter")
    monkeypatch.setattr(setup, "_version", lambda *_args: (3, 9))
    monkeypatch.setattr(setup, "_run", lambda *_args, **_kwargs: pytest.fail("incompatible interpreter reached pip"))
    before = _files(tmp_path)
    with pytest.raises(ValueError, match="Python 3.10"):
        setup.install_core(install=True, env_dir=env)
    assert _files(tmp_path) == before


def test_prefetch_executes_revision_bound_download_calls(monkeypatch, tmp_path: Path) -> None:
    cache = tmp_path / "models"
    snapshots = {name: _snapshot(cache, name) for name in (MINILM, LLMLINGUA)}
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    hub = types.ModuleType("huggingface_hub")
    calls = []
    def download(name, **kwargs):
        calls.append((name, kwargs))
        return str(snapshots[name])
    hub.snapshot_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    def capture(command, *, env):
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "0"
        monkeypatch.setattr(sys, "argv", ["prepare", str(command[-2]), command[-1]])
        output = io.StringIO()
        with redirect_stdout(output):
            exec(compile(command[-3], "fixed-model-preparation", "exec"), {})
        return output.getvalue()
    monkeypatch.setattr(setup, "_capture", capture)
    setup.prefetch_native_models("lightmem", Path(sys.executable))
    assert len(calls) == 2
    for name, kwargs in calls:
        assert kwargs["revision"] == setup.model_spec(name)["revision"]
        assert kwargs["cache_dir"] == str(cache / "huggingface/hub")
        assert "*.safetensors" in kwargs["allow_patterns"]
    manifest = json.loads((cache / setup.NATIVE_MODEL_MANIFEST).read_text())
    assert manifest["schema_version"] == setup.NATIVE_MODEL_MANIFEST_SCHEMA
    assert set(manifest["models"]) == {MINILM, LLMLINGUA}


def test_failed_additional_model_preparation_preserves_existing_inventory(monkeypatch, tmp_path: Path) -> None:
    cache = tmp_path / "models"
    mini, ling = _snapshot(cache, MINILM), _snapshot(cache, LLMLINGUA)
    _inventory(cache, {MINILM: mini})
    (ling / "model.safetensors").unlink()
    before = _files(cache)
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    _fake_prefetch(monkeypatch, {MINILM: mini, LLMLINGUA: ling})
    with pytest.raises(ValueError, match="weights missing"):
        setup.prefetch_native_models("lightmem", Path(sys.executable))
    assert _files(cache) == before


def test_check_only_rejects_missing_model_weights_without_writes_or_preparation(synthetic_data_dir: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    cache = tmp_path / "models"
    snapshot = _snapshot(cache)
    (snapshot / "model.safetensors").unlink()
    _inventory(cache, {MINILM: snapshot})
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    monkeypatch.setattr(setup, "validate_native_python", lambda *_args: None)
    monkeypatch.setattr(setup, "install_core", lambda **_kwargs: Path(sys.executable))
    monkeypatch.setattr(setup, "install_native", lambda *_args, **_kwargs: Path(sys.executable))
    monkeypatch.setattr(setup, "verify_packages", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(setup, "verify_tokenizer", lambda: None)
    for name in ("prefetch_native_models", "prepare_tokenizer", "_run", "_capture", "offline_check"):
        monkeypatch.setattr(setup, name, lambda *_args, **_kwargs: pytest.fail("missing weights caused preparation or loading"))
    monkeypatch.setattr(setup.venv.EnvBuilder, "create", lambda *_args: pytest.fail("read-only check created an environment"))
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("read-only check downloaded a resource"))
    before = _files(tmp_path)
    assert setup.main(["--check-only", "--inputs", str(synthetic_data_dir), "--native", "a_mem"]) == 1
    assert "native public models" in capsys.readouterr().err
    assert _files(tmp_path) == before


def test_version_checks_refuse_unparsed_requirement_sources(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "core-lock.txt").write_text("tiktoken @ https://example.invalid/package.whl\n")
    monkeypatch.setattr(setup, "REQUIREMENTS", tmp_path)
    monkeypatch.setattr(setup, "_capture", lambda *_args, **_kwargs: pytest.fail("unsupported requirements were ignored"))
    with pytest.raises(ValueError, match="format is unsupported"):
        setup.verify_packages(Path(sys.executable))


def test_explicit_preparation_rebuilds_obsolete_inventory_after_validating_snapshots(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / "models"
    snapshot = _snapshot(cache)
    manifest = cache / setup.NATIVE_MODEL_MANIFEST
    manifest.write_text('{"models": {}}')
    monkeypatch.setattr(setup, "MODEL_CACHE", cache)
    _fake_prefetch(monkeypatch, {MINILM: snapshot})
    setup.prefetch_native_models("a_mem", Path(sys.executable))
    assert json.loads(manifest.read_text())["schema_version"] == setup.NATIVE_MODEL_MANIFEST_SCHEMA
    setup.verify_native_models("a_mem")

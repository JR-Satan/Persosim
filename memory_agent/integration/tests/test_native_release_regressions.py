from __future__ import annotations

import ast
import concurrent.futures
import json
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import pytest

from integration.adapters.a_mem_adapter import AMemAdapter
from integration.adapters.mem0_adapter import Mem0Adapter
from integration.adapters.lightmem_adapter import LightMemAdapter
from integration.adapters.structmem_adapter import StructMemAdapter
from integration.pool_manager import PopulationPoolManager
from integration.qualification import (SOURCE_ARTIFACT_NAMES, build_qualified_population_manifest,
                                       verify_qualified_population_manifest)
from integration.runtime_factory import ConditionResources
from integration.tests.native_source_fixtures import frozen_source
from personsim_eval.safe_diagnostics import safe_error_message

ROOT = Path(__file__).resolve().parents[2]


def qualify(tmp_path, verdicts):
    frozen, runs, runtime = frozen_source(tmp_path, verdicts=verdicts)
    output = tmp_path / "qualified.json"
    result = build_qualified_population_manifest(frozen_population_manifest_path=frozen,
        lifelong_run_root=runs, output_path=output, required_task_count=len(verdicts))
    return result, output, runtime


def test_latest_native_evaluation_attempt_can_recover(tmp_path):
    manifest, path, _ = qualify(tmp_path, {"task_001": [None, True]})
    assert manifest["eligible_task_count"] == 1
    assert verify_qualified_population_manifest(path) == manifest


def test_latest_unknown_never_recovers_an_older_pass(tmp_path):
    with pytest.raises(ValueError, match="incomplete|unresolved"):
        qualify(tmp_path, {"task_001": [True, None]})


def test_zero_qualified_sources_are_a_valid_manifest(tmp_path):
    manifest, path, _ = qualify(tmp_path, {"task_001": [False], "task_002": [False]})
    assert manifest["eligible_task_count"] == 0
    assert manifest["users"][0]["eligible_task_ids"] == []
    assert verify_qualified_population_manifest(path) == manifest


@pytest.mark.parametrize("tamper", ["empty_hashes", "missing_hash", "removed_artifact", "missing_eligible", "bad_count"])
def test_native_qualified_manifest_cannot_omit_evidence(tmp_path, tamper):
    manifest, path, runtime = qualify(tmp_path, {"task_001": [True]})
    assert set(manifest["users"][0]["source_artifacts"]) == SOURCE_ARTIFACT_NAMES
    user = manifest["users"][0]
    if tamper == "empty_hashes": user["source_artifacts"] = {}
    elif tamper == "missing_hash": user["source_artifacts"].pop("posthoc_summary.json")
    elif tamper == "removed_artifact": (runtime / "run_config.json").unlink()
    elif tamper == "missing_eligible":
        user["eligible_task_ids"] = []; user["eligible_task_count"] = 0; manifest["eligible_task_count"] = 0
    else: manifest["source_task_count"] = 9
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError): verify_qualified_population_manifest(path)


@pytest.mark.parametrize("artifact", ["task_results.jsonl", "evaluation_results.jsonl", "memory_records.jsonl",
                                     "interaction_results.jsonl", "evaluation_inputs.jsonl"])
def test_native_qualification_rejects_foreign_persona_evidence(tmp_path, artifact):
    frozen, runs, runtime = frozen_source(tmp_path, verdicts={"task_001": [True]})
    rows = [json.loads(line) for line in (runtime / artifact).read_text().splitlines()]
    rows[0]["task_key"]["persona_id"] = "foreign_persona"
    (runtime / artifact).write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="persona"):
        build_qualified_population_manifest(frozen_population_manifest_path=frozen,
            lifelong_run_root=runs, output_path=tmp_path / "qualified.json", required_task_count=1)


@pytest.mark.parametrize("adapter_class,backend_name", [(Mem0Adapter, "client"), (AMemAdapter, "system"),
                                                       (LightMemAdapter, "memory"), (StructMemAdapter, "memory")])
def test_native_config_keeps_route_only_in_transport_memory(tmp_path, adapter_class, backend_name):
    marker = uuid.uuid4().hex
    route = f"https://private-{marker}.invalid/path-{marker}?tenant={marker}"
    backend = SimpleNamespace(get_token_statistics=lambda: {})
    kwargs = {"store_dir": tmp_path / "store", "persona_id": "synthetic_user", "run_id": "synthetic_run",
              "setting": "lifelong", "api_key": "offline", backend_name: backend, "base_url": route}
    adapter = adapter_class(**kwargs)
    before = (kwargs["store_dir"] / "adapter_config.json").read_bytes()
    assert adapter.base_url == route
    assert marker.encode() not in before
    config = json.loads(before)
    assert config["schema_version"].endswith("_v2")
    assert config["base_url_fingerprint"].startswith("route-sha256:")
    assert "base_url" not in config
    frozen = adapter_class(**kwargs, read_only=True)
    assert frozen.base_url == route
    assert (kwargs["store_dir"] / "adapter_config.json").read_bytes() == before
    with pytest.raises(ValueError, match="identity"):
        adapter_class(**{**kwargs, "base_url": route + "x"})
    assert (kwargs["store_dir"] / "adapter_config.json").read_bytes() == before
    with pytest.raises(ValueError, match="authentication"):
        adapter_class(**{**kwargs, "store_dir": tmp_path / "invalid", "base_url": "https://" + marker + ":synthetic@" + "example.invalid"})
    assert not (tmp_path / "invalid" / "adapter_config.json").exists()


def test_native_run_error_survives_checkpoint_and_all_close_failures(tmp_path, caplog):
    marker = uuid.uuid4().hex
    primary = ValueError(marker)
    events = []
    class Runner:
        def run(self): events.append("run"); raise primary
    class Adapter:
        def checkpoint(self): events.append("checkpoint"); raise RuntimeError(marker)
        def close(self): events.append("target_close"); raise RuntimeError(marker)
    class Pool:
        def close(self): events.append("pool_close"); raise RuntimeError(marker)
    resource = ConditionResources(runner=Runner(), native_adapter=Adapter(), peer_pool=Pool(), audit_dir=tmp_path)
    with pytest.raises(ValueError) as error: resource.run()
    assert error.value is primary
    assert events == ["run", "checkpoint", "target_close", "pool_close"]
    assert marker not in caplog.text


def test_native_pool_closes_remaining_shards_after_first_failure():
    events = []
    failure = RuntimeError("synthetic close failure")
    class Shard:
        memory_system = "fixture"
        def __init__(self, user): self.persona_id = user
        def close(self):
            events.append(self.persona_id)
            if self.persona_id == "first": raise failure
    pool = PopulationPoolManager(memory_system="fixture", shards={user: Shard(user) for user in ("first", "second")},
        eligible_task_ids_by_user={user: frozenset() for user in ("first", "second")}, eligibility_filter_id="fixture")
    with pytest.raises(RuntimeError) as error: pool.close()
    assert error.value is failure
    assert events == ["first", "second"]


def isolated_method(path, method):
    tree = ast.parse(path.read_text())
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            for node in cls.body:
                if isinstance(node, ast.FunctionDef) and node.name == method:
                    namespace = {"__name__": "synthetic_vendor", "logging": logging,
                        "logger": logging.getLogger("synthetic_vendor"), "safe_error_message": safe_error_message,
                        "concurrent": concurrent, "json": json, "Any": Any, "Dict": Dict, "List": List,
                        "Optional": Optional, "Literal": Literal, "Tuple": Tuple, "Union": Union}
                    shell = ast.ClassDef(name="Fixture", bases=[], keywords=[], body=[node], decorator_list=[])
                    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), shell], type_ignores=[])
                    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
                    return namespace["Fixture"], namespace
    raise AssertionError("Expected vendor method missing")


@pytest.mark.parametrize("system", ["lightmem", "structmem"])
@pytest.mark.parametrize("manager", ["deepseek", "ollama", "vllm", "transformers", "vllm_offline"])
def test_optional_vendor_manager_failure_does_not_print_request_or_body(system, manager, capsys, caplog):
    marker = uuid.uuid4().hex
    cls, namespace = isolated_method(ROOT / system / "vendor" / "LightMem" / "src" / "lightmem" /
        "factory" / "memory_manager" / (manager + ".py"), "_extract_with_prompt")
    instance = cls()
    def failure(**kwargs): raise RuntimeError(marker)
    instance.generate_response = failure
    namespace["clean_response"] = lambda _: []
    transcript = [[[{"role": "user", "content": marker, "sequence_number": 0}]]]
    result = instance._extract_with_prompt("synthetic system", transcript, "hybrid", None, "factual")
    assert result[0]["cleaned_result"] == []
    captured = capsys.readouterr()
    assert marker not in captured.out + captured.err + caplog.text


@pytest.mark.parametrize("system", ["lightmem", "structmem"])
def test_vendor_config_validation_does_not_print_credentials(system, capsys, caplog):
    cls, namespace = isolated_method(ROOT / system / "vendor" / "LightMem" / "src" / "lightmem" /
        "memory" / "lightmem.py", "from_config")
    marker = uuid.uuid4().hex
    failure = ValueError(marker)
    def validation(**kwargs): raise failure
    namespace["BaseMemoryConfigs"] = validation
    namespace["ValidationError"] = ValueError
    with pytest.raises(ValueError) as error: cls.from_config({"api_key": marker})
    assert error.value is failure
    captured = capsys.readouterr()
    assert marker not in captured.out + captured.err + caplog.text


def test_amem_analysis_failure_preserves_prompt_and_hides_exception(capsys, caplog):
    cls, _ = isolated_method(ROOT / "a_mem" / "vendor" / "A-mem" / "agentic_memory" / "memory_system.py", "analyze_content")
    marker = uuid.uuid4().hex
    calls = []
    def failure(prompt, **kwargs): calls.append(prompt); raise RuntimeError(marker)
    instance = cls(); instance.llm_controller = SimpleNamespace(llm=SimpleNamespace(get_completion=failure))
    assert instance.analyze_content(marker) == {"keywords": [], "context": "General", "tags": []}
    assert marker in calls[0]
    captured = capsys.readouterr()
    assert marker not in captured.out + captured.err + caplog.text


def test_forged_complete_summary_does_not_hide_a_latest_unknown(tmp_path):
    frozen, runs, runtime = frozen_source(tmp_path, verdicts={"task_001": [True, None]})
    summary = json.loads((runtime / "posthoc_summary.json").read_text())
    summary["evaluated_task_count"] = 1
    (runtime / "posthoc_summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="unresolved"):
        build_qualified_population_manifest(frozen_population_manifest_path=frozen,
            lifelong_run_root=runs, output_path=tmp_path / "qualified.json", required_task_count=1)


@pytest.mark.parametrize("artifact", ["summary.json", "posthoc_summary.json", "run_config.json"])
def test_native_source_documents_require_full_identity(tmp_path, artifact):
    frozen, runs, runtime = frozen_source(tmp_path, verdicts={"task_001": [True]})
    document = json.loads((runtime / artifact).read_text())
    document["run_id"] = "foreign_run"
    (runtime / artifact).write_text(json.dumps(document))
    with pytest.raises(ValueError, match="identity"):
        build_qualified_population_manifest(frozen_population_manifest_path=frozen,
            lifelong_run_root=runs, output_path=tmp_path / "qualified.json", required_task_count=1)


def test_native_offline_user_runs_interactions_before_judging(tmp_path, monkeypatch):
    from integration.scripts import run_native_offline_chain as chain
    events = []
    persona = tmp_path / "runtime"
    class Resources:
        runner = SimpleNamespace(output_dir=persona)
        def run(self): events.append("run"); return {"status": "run_complete"}
    def build(**kwargs):
        assert kwargs["defer_evaluation"] is True
        return Resources()
    def judge(**kwargs):
        events.append("posthoc")
        assert kwargs["persona_dir"] == persona
        assert 'http://127.0.0.1:23456/v1' in kwargs["api_config"].read_text()
        assert kwargs["offline"] is False
        return {"status": "complete", "evaluated": 2, "pass": 1}
    monkeypatch.setattr(chain, "build_condition_resources", build)
    monkeypatch.setattr(chain, "evaluate_persona", judge)
    result = chain._run_user(system="mem0", setting="lifelong", root=tmp_path,
        run_id="synthetic_run", persona_id="synthetic_user", task_ids=("task_001", "task_002"),
        base_url="http://127.0.0.1:23456/v1", pool_manifest=None, peer_k=1)
    assert events == ["run", "posthoc"]
    assert result["evaluated"] == 2 and result["pass_rate"] == 0.5


@pytest.mark.parametrize("system", ["lightmem", "structmem"])
def test_invalid_source_warning_does_not_disclose_an_extracted_fact(system, capsys, caplog):
    path = ROOT / system / "vendor" / "LightMem" / "src" / "lightmem" / "memory" / "utils.py"
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
                and n.name == "convert_extraction_results_to_memory_entries")
    marker = uuid.uuid4().hex
    namespace = {"List": List, "Optional": Optional, "Dict": Dict, "MemoryEntry": object,
                 "_create_memory_entry_from_fact": lambda fact, *args, **kwargs: dict(fact)}
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    result = namespace[node.name](extracted_results=[{"cleaned_result": [{"source_id": 9, "fact": marker}]}],
        timestamps_list=[], weekday_list=[], topic_id_map={0: 0}, max_source_ids=[0], logger=logging.getLogger("synthetic_vendor"))
    assert result[0]["fact"] == marker
    captured = capsys.readouterr()
    assert marker not in captured.out + captured.err + caplog.text


def test_amem_readonly_embedder_uses_the_pinned_local_path(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from integration.adapters import a_mem_adapter as native
    local = tmp_path / "fixed_revision_snapshot"
    calls = []
    chroma = ModuleType("chromadb")
    chroma.PersistentClient = lambda **kwargs: SimpleNamespace(get_collection=lambda **_: SimpleNamespace(count=lambda: 0))
    transformer = ModuleType("sentence_transformers")
    transformer.SentenceTransformer = lambda path, **kwargs: calls.append((path, kwargs)) or object()
    monkeypatch.setitem(sys.modules, "chromadb", chroma)
    monkeypatch.setitem(sys.modules, "sentence_transformers", transformer)
    monkeypatch.setattr(native, "local_model_path", lambda _: str(local))
    monkeypatch.setattr(native, "_READ_ONLY_EMBEDDERS", {})
    adapter = object.__new__(AMemAdapter)
    adapter.embedding_model = native.DEFAULT_EMBEDDING_MODEL
    adapter._chroma_dir = tmp_path / "chroma"
    adapter.state_path = tmp_path / "state.json"
    adapter.state_path.write_text(json.dumps({"schema_version": "personsim_a_mem_state_v1", "evo_threshold": 10, "memories": []}))
    adapter._create_read_only_system()
    assert calls == [(str(local), {"device": "cpu"})]
    assert adapter.embedding_model == native.DEFAULT_EMBEDDING_MODEL

"""Campaign routing checks using artificial metadata, never released records."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(
        f"selected_routes_{name}", ROOT / "scripts" / f"{name}.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _campaign(tmp_path: Path, monkeypatch):
    module = _module("run_lifelong_phase1_campaign")
    data_dir = tmp_path / "artificial-data"
    data_dir.mkdir()
    runtime_path = data_dir / "runtime.json"
    eval_path = data_dir / "evaluation.json"
    runtime_path.write_text('"artificial runtime metadata"\n', encoding="utf-8")
    eval_path.write_text('"artificial evaluation metadata"\n', encoding="utf-8")
    bundle = SimpleNamespace(
        persona_ids=tuple(f"example_user_{index:02d}" for index in range(20)),
        dataset="20user",
        campaign_revision="artificial-routing-test",
        runtime_lifeline_path=runtime_path,
        eval_path=eval_path,
    )
    monkeypatch.setattr(module, "DATA_DIR", data_dir)
    monkeypatch.setattr(module, "load_aggregate_runtime", lambda *a, **k: bundle)
    config_dir = tmp_path / "private-config-example"
    config_dir.mkdir()
    monkeypatch.setattr(module, "API_CONFIG_PATH", config_dir / "api.local.md")
    captured = {}

    def run_models(**kwargs):
        captured.update(kwargs)
        return [
            {"slug": spec["slug"], "status": "run_complete"}
            for spec in kwargs["model_specs"]
        ]

    monkeypatch.setattr(module, "_run_models_jointly", run_models)
    return module, config_dir, captured


def _config(path: Path, label: str = "example") -> None:
    path.write_text(
        "\n".join(
            (
                "[deepseek]",
                'api_key = ' + json.dumps(f'synthetic-{label}-judge'),
                f'base_url = "https://{label}-judge.invalid/v1"',
                "[chatanywhere_pool]",
                f'base_url = "https://{label}-pool.invalid/v1"',
                *[
                    f'key_{index:02d} = "synthetic-{label}-slot-{index}"'
                    for index in range(1, 6)
                ],
            )
        )
        + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "slug,filename",
    [
        ("deepseek_v4_flash", "api.local.md"),
        ("gpt_5_4_mini", "api.external.local.md"),
        ("gemini_3_flash", "api.external.local.md"),
        ("claude_haiku_4_5", "api.external.local.md"),
    ],
)
def test_one_selected_model_needs_only_its_own_config(
    tmp_path: Path, monkeypatch, capsys, slug: str, filename: str
) -> None:
    module, config_dir, captured = _campaign(tmp_path, monkeypatch)
    config_path = config_dir / filename
    _config(config_path)
    parsed_paths = []
    parse = module.parse_markdown_api_config

    def selected_parse(path):
        parsed_paths.append(path)
        assert path == config_path
        return parse(path)

    monkeypatch.setattr(module, "parse_markdown_api_config", selected_parse)
    root = tmp_path / "campaign"
    assert module.main(
        ["--phase-root", str(root), "--model", slug, "--run-only"]
    ) == 0
    assert parsed_paths == [config_path]
    assert [spec["slug"] for spec in captured["model_specs"]] == [slug]
    assert captured["deepseek_key"] == "synthetic-example-judge"
    assert captured["pool_keys"] == [
        f"synthetic-example-slot-{index}" for index in range(1, 6)
    ]
    protocol = json.loads((root / "formal_protocol.json").read_text(encoding="utf-8"))
    # Selection is an execution decision, not a change to frozen model identity.
    assert protocol["tested_models"] == module.PHASE1_MODELS
    assert protocol["memory_protocol_id"] == "memory_vs_naiverag_fair_v3"
    assert protocol["memory_token_budget"] == 2048
    assert protocol["temperature"] == 0.0
    assert protocol["evaluation_strategy"] == "2plus1"
    assert protocol["user_simulator_model"] == "gpt-4o-mini"
    assert protocol["evaluator_model"] == "dashscope.deepseek-v4.1-flash-1017"
    assert protocol["secondary_evaluator_model"] == "dashscope.kimi-k3.1-pro"
    assert protocol["per_persona_max_attempts"] == 3
    assert len(protocol["task_ids"]) == 50
    assert "synthetic-example-judge" not in capsys.readouterr().out


def test_external_only_selection_parses_shared_file_once(
    tmp_path: Path, monkeypatch
) -> None:
    module, config_dir, captured = _campaign(tmp_path, monkeypatch)
    config_path = config_dir / "api.external.local.md"
    _config(config_path)
    parse = module.parse_markdown_api_config
    parsed_paths = []

    def record_parse(path):
        parsed_paths.append(path)
        return parse(path)

    monkeypatch.setattr(module, "parse_markdown_api_config", record_parse)
    slugs = [slug for slug in module.PHASE1_MODELS if slug != "deepseek_v4_flash"]
    assert module.main(
        ["--phase-root", str(tmp_path / "campaign"), "--run-only"]
        + [arg for slug in slugs for arg in ("--model", slug)]
    ) == 0
    assert parsed_paths == [config_path]
    assert [spec["slug"] for spec in captured["model_specs"]] == slugs


def test_shared_settings_initialize_from_first_selected_condition(
    tmp_path: Path, monkeypatch
) -> None:
    module, config_dir, captured = _campaign(tmp_path, monkeypatch)
    _config(config_dir / "api.local.md", "default")
    _config(config_dir / "api.external.local.md", "external")
    assert module.main(
        [
            "--phase-root", str(tmp_path / "campaign"), "--run-only",
            "--model", "gpt_5_4_mini", "--model", "deepseek_v4_flash",
        ]
    ) == 0
    assert captured["deepseek_key"] == "synthetic-external-judge"
    assert captured["pool_keys"][0] == "synthetic-external-slot-1"
    specs = {spec["slug"]: spec for spec in captured["model_specs"]}
    assert specs["deepseek_v4_flash"]["deepseek_key"] == "synthetic-default-judge"
    assert specs["gpt_5_4_mini"]["deepseek_key"] == "synthetic-external-judge"


def test_explicit_api_config_does_not_discover_default_files(
    tmp_path: Path, monkeypatch
) -> None:
    module, config_dir, captured = _campaign(tmp_path, monkeypatch)
    explicit = tmp_path / "artificial-route.md"
    _config(explicit)
    assert module.main(
        [
            "--phase-root", str(tmp_path / "campaign"), "--run-only",
            "--model", "gemini_3_flash", "--api-config", str(explicit),
        ]
    ) == 0
    assert not list(config_dir.iterdir())
    assert captured["model_specs"][0]["slug"] == "gemini_3_flash"


def test_selected_routes_resolve_named_environment_credentials(
    tmp_path: Path, monkeypatch
) -> None:
    module, config_dir, captured = _campaign(tmp_path, monkeypatch)
    for name, value in (
        ("EXAMPLE_JUDGE_KEY", "synthetic-judge"),
        ("EXAMPLE_JUDGE_URL", "https://judge.invalid/v1"),
        ("EXAMPLE_POOL_URL", "https://pool.invalid/v1"),
        ("EXAMPLE_EMBED_KEY", "synthetic-embedding"),
        ("EXAMPLE_EMBED_URL", "https://embedding.invalid/v1"),
        *[(f"EXAMPLE_POOL_KEY_{index}", f"synthetic-slot-{index}") for index in range(1, 6)],
    ):
        monkeypatch.setenv(name, value)
    (config_dir / "api.external.local.md").write_text(
        "\n".join(
            (
                "[deepseek]",
                'api_key_env = "EXAMPLE_JUDGE_KEY"',
                'base_url_env = "EXAMPLE_JUDGE_URL"',
                "[chatanywhere_pool]",
                'base_url_env = "EXAMPLE_POOL_URL"',
                *[f'key_{index:02d}_env = "EXAMPLE_POOL_KEY_{index}"' for index in range(1, 6)],
                "[embedding]",
                'api_key_env = "EXAMPLE_EMBED_KEY"',
                'base_url_env = "EXAMPLE_EMBED_URL"',
            )
        ) + "\n",
        encoding="utf-8",
    )
    assert module.main(
        ["--phase-root", str(tmp_path / "campaign"), "--model", "gpt_5_4_mini", "--run-only"]
    ) == 0
    route = captured["model_specs"][0]
    assert route["deepseek_key"] == "synthetic-judge"
    assert route["pool_keys"] == [f"synthetic-slot-{index}" for index in range(1, 6)]
    assert route["embedding_settings"].api_key == "synthetic-embedding"
    assert route["embedding_settings"].base_url == "https://embedding.invalid/v1"
    assert route["embedding_settings"].max_retries == 4
    assert route["embedding_settings"].timeout_seconds == 90


@pytest.mark.parametrize("contents", ["[embedding]\n", "[deepseek]\n"])
def test_incomplete_selected_config_fails_without_unbound_shared_settings(
    tmp_path: Path, monkeypatch, contents: str
) -> None:
    module, config_dir, _ = _campaign(tmp_path, monkeypatch)
    (config_dir / "api.external.local.md").write_text(contents, encoding="utf-8")
    with pytest.raises(RuntimeError, match="shared judge configuration is incomplete"):
        module.main(
            ["--phase-root", str(tmp_path / "campaign"), "--model", "gpt_5_4_mini"]
        )


def test_unselected_persona_exclusion_does_not_block_selected_condition(
    tmp_path: Path, monkeypatch
) -> None:
    module, config_dir, captured = _campaign(tmp_path, monkeypatch)
    _config(config_dir / "api.external.local.md")
    exclusions = [
        arg
        for index in range(20)
        for arg in ("--exclude-persona", f"deepseek_v4_flash:example_user_{index:02d}")
    ]
    assert module.main(
        ["--phase-root", str(tmp_path / "campaign"), "--model", "gpt_5_4_mini", "--run-only"]
        + exclusions
    ) == 0
    assert len(captured["model_specs"][0]["personas"]) == 20


def test_scaling_producer_consumer_defaults_share_output_root() -> None:
    producer = _module("prepare_scaling_k_experiment")
    consumer = _module("initialize_scaling_k_workspace")
    assert producer.DEFAULT_OUTPUT == consumer.DEFAULT_PREFLIGHT
    assert producer.DEFAULT_OUTPUT.parent == producer.OUTPUT_ROOT / "scaling-preflight"


def test_scaling_cli_overrides_are_preserved(tmp_path: Path, monkeypatch) -> None:
    producer = _module("prepare_scaling_k_experiment")
    consumer = _module("initialize_scaling_k_workspace")
    model_dir = tmp_path / "artificial-source"
    preflight = tmp_path / "custom-preflight" / "example.json"
    experiment = tmp_path / "custom-workspace"
    captured = {}

    def build_preflight(**kwargs):
        captured["producer"] = kwargs
        return {"artificial": True}

    def initialize(**kwargs):
        captured["consumer"] = kwargs
        return {
            "status": "not_started", "model_calls_made": False,
            "planned_user_lifeline_runs": 0, "planned_task_runs": 0,
        }

    monkeypatch.setattr(producer, "build_scaling_preflight", build_preflight)
    monkeypatch.setattr(consumer, "initialize_scaling_workspace", initialize)
    assert producer.main(["--model-dir", str(model_dir), "--output", str(preflight)]) == 0
    assert consumer.main(["--preflight", str(preflight), "--experiment-root", str(experiment)]) == 0
    assert captured["producer"] == {"model_dir": model_dir}
    assert captured["consumer"] == {"preflight_path": preflight, "experiment_root": experiment}
    assert json.loads(preflight.read_text(encoding="utf-8")) == {"artificial": True}


def test_default_pytest_scope_excludes_heavyweight_native_dirs(pytestconfig) -> None:
    assert pytestconfig.getini("testpaths") == ["tests", "memory_agent/integration/tests"]
    markers = pytestconfig.getini("markers")
    assert all(any(marker.startswith(f"{name}:") for marker in markers) for name in ("loopback", "native", "historical"))


def test_empty_embedding_values_keep_selected_pool_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    module, config_dir, captured = _campaign(tmp_path, monkeypatch)
    config_path = config_dir / "api.external.local.md"
    _config(config_path)
    with config_path.open("a", encoding="utf-8") as handle:
        handle.write('[embedding]\napi_key = ""\nbase_url = ""\n')
    assert module.main(
        ["--phase-root", str(tmp_path / "campaign"), "--model", "gpt_5_4_mini", "--run-only"]
    ) == 0
    settings = captured["model_specs"][0]["embedding_settings"]
    assert settings.api_key == "synthetic-example-slot-1"
    assert settings.base_url == "https://example-pool.invalid/v1"


def test_selected_condition_does_not_rewrite_frozen_protocol(
    tmp_path: Path, monkeypatch
) -> None:
    module, config_dir, captured = _campaign(tmp_path, monkeypatch)
    _config(config_dir / "api.local.md", "default")
    _config(config_dir / "api.external.local.md", "external")
    root = tmp_path / "campaign"
    assert module.main(
        ["--phase-root", str(root), "--model", "deepseek_v4_flash", "--run-only"]
    ) == 0
    protocol_path = root / "formal_protocol.json"
    frozen = protocol_path.read_bytes()
    assert module.main(
        ["--phase-root", str(root), "--model", "gpt_5_4_mini", "--run-only"]
    ) == 0
    assert protocol_path.read_bytes() == frozen
    assert captured["deepseek_key"] == "synthetic-external-judge"
    assert [spec["slug"] for spec in captured["model_specs"]] == ["gpt_5_4_mini"]


def test_missing_selected_config_has_an_actionable_failure(
    tmp_path: Path, monkeypatch
) -> None:
    module, _, _ = _campaign(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="gpt_5_4_mini: API config is missing"):
        module.main(
            ["--phase-root", str(tmp_path / "campaign"), "--model", "gpt_5_4_mini"]
        )


def test_persona_failure_summary_does_not_serialize_provider_text(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module("run_lifelong_phase1_campaign")
    monkeypatch.setattr(module, "_completed_result", lambda **kwargs: None)
    monkeypatch.setattr(module, "_validate_execution_config", lambda *args: None)
    monkeypatch.setattr(module, "_chat_client", lambda **kwargs: SimpleNamespace(calls=2))
    monkeypatch.setattr(module, "_embedding_client", lambda: SimpleNamespace(calls=1))
    monkeypatch.setattr(module, "_embedding_settings", lambda **kwargs: module.offline_embedding_settings())

    class FailedRunner:
        def __init__(self, *args, **kwargs):
            pass

        def run(self):
            raise ValueError("synthetic-sensitive-key https://private.invalid/v1?" + "token=" + "synthetic")

    monkeypatch.setattr(module, "AggregateLifelineRunner", FailedRunner)
    result = module._run_persona(
        model_dir=tmp_path / "artificial-model", persona_id="example-user", persona_index=0,
        tested_model="example-model", user_simulator_model="gpt-4o-mini",
        pool_key="synthetic-pool", pool_url="https://pool.invalid/v1",
        deepseek_key="synthetic-judge", deepseek_url="https://judge.invalid/v1",
        runtime_hash="artificial-runtime", eval_hash="artificial-evaluation",
        pro_semaphore=module.threading.BoundedSemaphore(1),
    )
    assert result["success"] is False
    assert result["error_type"] == "ValueError"
    assert result["error_message"] == "ValueError"
    assert result["chat_calls_this_attempt"] == 2
    assert result["embedding_calls_this_attempt"] == 1
    assert "synthetic-sensitive-key" not in json.dumps(result)
    assert "private.invalid" not in json.dumps(result)


def test_citation_matches_existing_project_version() -> None:
    import re

    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"$', project, re.MULTILINE)
    assert version and version.group(1) == "1.0.0"
    assert f"version: {version.group(1)}\n" in citation


def test_manifest_on_synthetic_inventory_excludes_private_and_legacy_paths() -> None:
    from setuptools._distutils.filelist import FileList

    reviewed = {
        "README.md", "pyproject.toml", "CITATION.cff", "MANIFEST.in", "conftest.py",
        ".env.example", "examples/generate_synthetic_data.py", "docs/CLEAN_VERSION.md",
        "configs/llm/api.example.md", "src/personsim_eval/paths.py",
        "data/README.md", "data/input-manifest.json",
        "data/20user_lifeline.json", "data/20user_eval.json",
        "data/100user_lifeline.json", "data/100user_eval.json",
        "data/persona_instances_5x20.jsonl",
        "scripts/filter_scaling_source.py",
        "scripts/run_lifelong_phase1_campaign.py", "tests/test_selected_model_routes.py",
        "requirements/a_mem-linux-lock.txt", "requirements/lightmem.txt",
        "memory_agent/mem0/README.md", "memory_agent/mem0/tests/test_native.py",
        "memory_agent/integration/scripts/run_condition.py",
        "memory_agent/a_mem/vendor/A-mem/LICENSE",
        "memory_agent/a_mem/vendor/A-mem/agentic_memory/memory_system.py",
        "memory_agent/lightmem/vendor/LightMem/LICENSE",
        "memory_agent/lightmem/vendor/LightMem/pyproject.toml",
        "memory_agent/lightmem/vendor/LightMem/src/lightmem/memory/graph.py",
        "memory_agent/lightmem/vendor/LightMem/src/lightmem/factory/retriever/embeddingretriever/qdrant.py",
        "memory_agent/structmem/vendor/LightMem/LICENSE",
        "memory_agent/structmem/vendor/LightMem/src/lightmem/configs/logging/utils.py",
    }
    excluded = {
        "requirements/a_mem.txt", "tools/one_off.py", "scripts/control_once.py",
        "docs/HANDOFF.md", "docs/historical_protocol.md",
        "outputs/past_run.json", ".secrets/private.json", "configs/llm/api.local.md",
        "src/personsim_eval/__pycache__/cached.py",
        "memory_agent/lightmem/.venv/lib/site-packages/private.py",
        "memory_agent/lightmem/vendor/LightMem/src/lightmem/memory/__pycache__/cached.py",
    }
    files = FileList()
    # An explicit fictitious inventory avoids even scanning private/cache trees.
    files.allfiles = sorted(reviewed | excluded)
    for line in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            files.process_template_line(line)
    assert set(files.files) == reviewed


def test_owned_documentation_links_resolve_without_server_paths() -> None:
    import re

    paths = [
        ROOT / "README.md", ROOT / "docs" / "EVAL_RUNTIME.md",
        ROOT / "docs" / "scaling_peer_memory_contract.md",
        ROOT / "docs" / "THIRD_PARTY.md", ROOT / "docs" / "CLEAN_VERSION.md",
        *[ROOT / "memory_agent" / system / "README.md" for system in ("mem0", "a_mem", "structmem", "lightmem")],
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "data/" + "hjr" not in text
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#")):
                continue
            assert (path.parent / target.split("#", 1)[0]).is_file(), (path, target)


def test_manifest_covers_retained_code_without_private_tree_scans() -> None:
    import os
    from setuptools._distutils.filelist import FileList

    source_roots = [
        "src/personsim_eval", "scripts", "tests", "memory_agent/integration",
        *[f"memory_agent/{system}/tests" for system in ("mem0", "a_mem", "structmem", "lightmem")],
        "memory_agent/a_mem/vendor/A-mem/agentic_memory",
        "memory_agent/lightmem/vendor/LightMem/src/lightmem",
        "memory_agent/structmem/vendor/LightMem/src/lightmem",
    ]
    code = {"conftest.py", "setup_runtime.py", "examples/generate_synthetic_data.py"}
    for name in source_roots:
        source = ROOT / name
        assert source.resolve().is_relative_to(ROOT)
        for parent, dirs, names in os.walk(source, followlinks=False):
            dirs[:] = [
                child for child in dirs
                if not child.startswith(".") and child not in {"__pycache__", "data", "outputs", "results", "cache"}
            ]
            code.update(
                (Path(parent) / filename).relative_to(ROOT).as_posix()
                for filename in names if filename.endswith(".py")
            )
    files = FileList()
    files.allfiles = sorted(code)
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "recursive-include" not in manifest and "graft " not in manifest
    for line in manifest.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            files.process_template_line(line)
    assert code <= set(files.files), sorted(code - set(files.files))


def test_documented_commands_match_retained_cli_flags() -> None:
    import ast
    import re
    import shlex

    documents = [
        ROOT / "README.md", ROOT / "docs" / "EVAL_RUNTIME.md",
        *[ROOT / "memory_agent" / system / "README.md" for system in ("mem0", "a_mem", "structmem", "lightmem")],
    ]
    for document in documents:
        for block in re.findall(r"```sh\n(.*?)\n```", document.read_text(encoding="utf-8"), re.DOTALL):
            for line in block.splitlines():
                tokens = shlex.split(line)
                scripts = [token for token in tokens if token.endswith(".py")]
                if not scripts:
                    continue
                assert len(scripts) == 1
                script = (ROOT / scripts[0]).resolve()
                assert script.is_relative_to(ROOT) and script.is_file()
                tree = ast.parse(script.read_text(encoding="utf-8"))
                flags = {
                    arg.value for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                    for arg in node.args if isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str) and arg.value.startswith("--")
                }
                used = {token for token in tokens if token.startswith("--")}
                assert used <= flags, (document, script, sorted(used - flags))
                if script.name == "setup_runtime.py":
                    if "--tokenizer-file" in used:
                        assert "--prepare-tokenizer" in used
                    if "--check-only" in used:
                        assert not used & {"--install-core", "--install-native", "--prepare-tokenizer", "--prepare-models", "--run-offline-tests"}

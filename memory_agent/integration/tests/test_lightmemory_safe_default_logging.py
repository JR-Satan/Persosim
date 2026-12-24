from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from integration.adapters import _lightmem_common as common
from integration.adapters.lightmem_adapter import LightMemAdapter
from integration.adapters.structmem_adapter import StructMemAdapter


MEMORY_AGENT_ROOT = Path(__file__).resolve().parents[2]
DIALOGUE = "SYNTHETIC_DIALOGUE_SENTINEL"
ASSISTANT = "SYNTHETIC_ASSISTANT_SENTINEL"
ERROR_BODY = "SYNTHETIC_ERROR_BODY_SENTINEL"
RESPONSE_BODY = "SYNTHETIC_RESPONSE_BODY_SENTINEL"


def load_source(path: Path, name: str, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["lightmem", "structmem"])
def vendor(request, monkeypatch):
    def forbid_backend(*args, **kwargs):
        raise AssertionError("A native backend must not be initialized in this test")

    for name in ("lightmem", "lightmem.memory", "lightmem.configs", "lightmem.configs.memory_manager"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    for name, attributes in {
        "openai": {"OpenAI": forbid_backend},
        "httpx": {"Client": forbid_backend},
        "lightmem.memory.prompts": {"EXTRACTION_PROMPTS": {}, "METADATA_GENERATE_PROMPT": "synthetic_system"},
        "lightmem.configs.memory_manager.base_config": {"BaseMemoryManagerConfig": SimpleNamespace},
        "lightmem.memory.utils": {"clean_response": lambda raw: json.loads(raw)["data"]},
    }.items():
        module = ModuleType(name)
        for attribute, value in attributes.items():
            setattr(module, attribute, value)
        monkeypatch.setitem(sys.modules, name, module)
    source_root = MEMORY_AGENT_ROOT / request.param / "vendor" / "LightMem" / "src" / "lightmem"
    module = load_source(
        source_root / "factory" / "memory_manager" / "openai.py",
        f"synthetic_{request.param}_memory_manager", monkeypatch,
    )
    return request.param, module, source_root


def extraction_input():
    return [[[
        {"role": "user", "content": DIALOGUE, "sequence_number": 0, "speaker_name": "Synthetic Name"},
        {"role": "assistant", "content": ASSISTANT, "sequence_number": 1},
    ]]]


def assert_private_text_absent(capsys, caplog):
    captured = capsys.readouterr()
    assert captured.out == ""
    combined = captured.err + caplog.text
    assert all(text not in combined for text in (DIALOGUE, ASSISTANT, ERROR_BODY, RESPONSE_BODY))
    return combined


@pytest.mark.parametrize("messages_use", ["user_only", "assistant_only", "hybrid"])
def test_vendor_default_diagnostics_do_not_change_or_print_extraction_evidence(
    vendor, capsys, caplog, messages_use
) -> None:
    _, module, _ = vendor
    manager = object.__new__(module.OpenaiManager)
    calls = []
    raw = json.dumps({"data": [{"source_id": 0, "fact": RESPONSE_BODY}]})
    usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}

    def generate(**kwargs):
        calls.append(kwargs)
        return raw, usage

    manager.generate_response = generate
    caplog.set_level(logging.DEBUG, logger=module.__name__)
    result = manager._extract_with_prompt(
        "synthetic_system", extraction_input(), messages_use, [[17]], "factual"
    )
    lines = []
    if messages_use != "assistant_only":
        lines.append(f"0.Synthetic Name: {DIALOGUE}")
    if messages_use != "user_only":
        lines.append(f"0.assistant: {ASSISTANT}")
    expected_messages = [
        {"role": "system", "content": "synthetic_system"},
        {"role": "user", "content": "--- Topic 17 ---\n" + "\n".join(lines)},
    ]
    assert calls == [{"messages": expected_messages, "response_format": {"type": "json_object"}}]
    assert result == [{
        "input_prompt": expected_messages, "output_prompt": raw,
        "cleaned_result": [{"source_id": 0, "fact": RESPONSE_BODY, "entry_type": "factual"}],
        "usage": usage, "entry_type": "factual",
    }]
    diagnostics = assert_private_text_absent(capsys, caplog)
    assert "api_call_index=0 topic_count=1" in diagnostics


class BodyError(RuntimeError):
    status_code = 429

    def __str__(self):
        raise AssertionError("Exception bodies must not be formatted for diagnostics")


@pytest.mark.parametrize("failure_stage", ["generation", "parsing"])
def test_vendor_extraction_failures_log_safe_type_and_status_not_error_bodies(
    vendor, monkeypatch, capsys, caplog, failure_stage
) -> None:
    _, module, _ = vendor
    manager = object.__new__(module.OpenaiManager)
    error = BodyError(ERROR_BODY)

    def fail(*args, **kwargs):
        raise error

    manager.generate_response = fail if failure_stage == "generation" else lambda **_: ("{}", {})
    if failure_stage == "parsing":
        monkeypatch.setattr(module, "clean_response", fail)
    caplog.set_level(logging.DEBUG, logger=module.__name__)
    result = manager._extract_with_prompt(
        "synthetic_system", extraction_input(), "hybrid", [[17]], "factual"
    )
    assert result == [{
        "input_prompt": [], "output_prompt": "", "cleaned_result": [],
        "usage": None, "entry_type": "factual",
    }]
    diagnostics = assert_private_text_absent(capsys, caplog)
    assert "api_call_index=0 error=Exception: HTTP 429" in diagnostics


def test_vendor_parallel_failure_logs_only_safe_error_summary(
    vendor, monkeypatch, capsys, caplog
) -> None:
    _, module, _ = vendor
    manager = object.__new__(module.OpenaiManager)

    class FailingExecutor:
        def __init__(self, *, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, *args):
            raise BodyError(ERROR_BODY)

    monkeypatch.setattr(module.concurrent.futures, "ThreadPoolExecutor", FailingExecutor)
    caplog.set_level(logging.DEBUG, logger=module.__name__)
    assert manager._extract_with_prompt(
        "synthetic_system", extraction_input() * 2, "hybrid", None
    ) == [None, None]
    diagnostics = assert_private_text_absent(capsys, caplog)
    assert "api_call_count=2 error=Exception: HTTP 429" in diagnostics


def test_shared_native_config_disables_file_and_content_logging_without_model_init(
    vendor, monkeypatch, tmp_path: Path, capsys, caplog
) -> None:
    system, module, source_root = vendor
    configs = []
    backend = object()

    class FakeLightMemory:
        @staticmethod
        def from_config(config):
            configs.append(config)
            return backend

    native_module = ModuleType("lightmem.memory.lightmem")
    native_module.LightMemory = FakeLightMemory
    monkeypatch.setitem(sys.modules, native_module.__name__, native_module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(common, "_model_cache_dir", lambda: tmp_path / "synthetic_model_cache")
    monkeypatch.setattr(common, "local_model_path", lambda name: str(tmp_path / "synthetic_snapshots" / name.rsplit("/", 1)[-1]))
    for name in ("TOKENIZERS_PARALLELISM", "HF_HOME", "SENTENCE_TRANSFORMERS_HOME"):
        monkeypatch.setenv(name, "synthetic_unused_value")
    adapter = object.__new__(LightMemAdapter if system == "lightmem" else StructMemAdapter)
    adapter.read_only = False
    adapter.persona_id = "synthetic_persona"
    adapter.store_dir = tmp_path / "synthetic_native_store"
    adapter.base_url = "https://example.invalid/v1"
    adapter.llm_model = common.DEFAULT_LLM_MODEL
    adapter.embedding_model = common.DEFAULT_EMBEDDING_MODEL
    adapter.llmlingua_model = common.DEFAULT_LLMLINGUA_MODEL
    assert adapter._create_memory("synthetic_credential") is backend
    config = configs[0]
    assert config["memory_manager"]["configs"]["model"] == common.DEFAULT_LLM_MODEL
    assert config["memory_manager"]["configs"]["temperature"] == 0.0
    assert config["memory_manager"]["configs"]["max_tokens"] == 2048
    assert config["pre_compressor"]["configs"]["compress_config"]["rate"] == 0.8
    assert config["extraction_mode"] == ("flat" if system == "lightmem" else "event")
    assert config["text_embedder"]["configs"]["embedding_dims"] == 384
    assert config["text_embedder"]["configs"]["model"] == str(tmp_path / "synthetic_snapshots" / "all-MiniLM-L6-v2")
    assert config["pre_compressor"]["configs"]["llmlingua_config"]["model_name"] == str(tmp_path / "synthetic_snapshots" / "llmlingua-2-bert-base-multilingual-cased-meetingbank")
    assert config["logging"]["file_enabled"] is False
    assert "log_dir" not in config["logging"]
    assert "LightMemory" in config["logging"]["suppress_loggers"]
    assert not (adapter.store_dir / "logs").exists()

    # Apply the real, lightweight vendor logging utility to the generated
    # config. No LightMemory, tokenizer, retriever or model is initialized.
    utils = load_source(source_root / "configs" / "logging" / "utils.py",
                        f"synthetic_{system}_logging_utils", monkeypatch)
    settings = SimpleNamespace(
        **config["logging"], format="%(message)s", date_format=None,
        console_enabled=True, console_level="INFO", file_path=str(tmp_path / "forbidden.log"),
        file_level="DEBUG", file_mode="a", file_encoding="utf-8", logger_levels=None,
    )
    root = logging.getLogger()
    loggers = [root] + [logging.getLogger(name) for name in settings.suppress_loggers]
    saved = [(logger, logger.level, logger.propagate, list(logger.handlers)) for logger in loggers]
    try:
        utils.apply_logging_config(settings)
        root.addHandler(caplog.handler)
        caplog.clear()
        content_logger = logging.getLogger("LightMemory")
        for level in (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR):
            content_logger.log(level, DIALOGUE + ERROR_BODY)
        logging.getLogger("lightmem.factory.retriever.embeddingretriever.qdrant").error(ERROR_BODY)
        module.logger.info("Native memory extraction request: topic_count=%d", 1)
        diagnostics = assert_private_text_absent(capsys, caplog)
        assert "topic_count=1" in diagnostics
        assert not (tmp_path / "forbidden.log").exists()
    finally:
        for logger, level, propagate, handlers in saved:
            added = [handler for handler in logger.handlers if handler not in handlers]
            logger.handlers = handlers
            logger.setLevel(level)
            logger.propagate = propagate
            for handler in added:
                if handler is not caplog.handler:
                    handler.close()

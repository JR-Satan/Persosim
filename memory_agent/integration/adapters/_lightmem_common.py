from __future__ import annotations

import gc
import json
import importlib
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from integration.contracts import MemoryCandidate, TaskMemoryRecord, WriteReceipt
from integration.api_routing import _public_endpoint
from ._model_identity import local_model_path, model_revision


def _model_cache_dir() -> Path:
    """Shared Hugging Face / Sentence-Transformers cache for native systems.

    Resolved through ``personsim_eval.paths`` when available so A-Mem,
    LightMem, and StructMem reuse one download of all-MiniLM-L6-v2 and
    LLMLingua-2.  Falls back to ``<repo>/.model_cache`` for isolated imports.
    """
    try:
        from personsim_eval.paths import MODEL_CACHE_DIR
    except ImportError:  # pragma: no cover - adapter imported without src/
        return Path(__file__).resolve().parents[3] / ".model_cache"
    return MODEL_CACHE_DIR


DEFAULT_BASE_URL = "https://api.chatanywhere.tech/v1"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _atomic_json_write(path: Path, value: dict[str, Any]) -> None:
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stage.replace(path)
DEFAULT_LLMLINGUA_MODEL = (
    "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
)
_READ_ONLY_TEXT_EMBEDDERS: dict[tuple[str, str], Any] = {}


def _statistics_delta(current: Any, previous: Any) -> Any:
    if isinstance(current, dict):
        prior = previous if isinstance(previous, dict) else {}
        return {
            key: _statistics_delta(value, prior.get(key))
            for key, value in current.items()
        }
    if isinstance(current, (int, float)) and not isinstance(current, bool):
        baseline = (
            previous
            if isinstance(previous, (int, float)) and not isinstance(previous, bool)
            else 0
        )
        return current - baseline
    return current


def _add_statistics(cumulative: Any, delta: Any) -> Any:
    if isinstance(delta, dict):
        base = cumulative if isinstance(cumulative, dict) else {}
        return {
            key: _add_statistics(base.get(key), value)
            for key, value in delta.items()
        }
    if isinstance(delta, (int, float)) and not isinstance(delta, bool):
        baseline = (
            cumulative
            if isinstance(cumulative, (int, float)) and not isinstance(cumulative, bool)
            else 0
        )
        return baseline + delta
    return cumulative if delta is None and cumulative is not None else delta


def _safe_id(value: str) -> str:
    safe = "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")
    if not safe:
        raise ValueError("identifier must contain an alphanumeric character")
    return safe


def _strip_bam_tags(text: str) -> str:
    if text.startswith("[[BAM_TAGS:"):
        end = text.find("]]]")
        if end >= 0:
            return text[end + 3 :].lstrip()
    return text


def _tag_value(tags: Any, prefix: str) -> str:
    if not isinstance(tags, list):
        return ""
    values = [str(tag)[len(prefix) :] for tag in tags if str(tag).startswith(prefix)]
    if len(values) > 1:
        raise ValueError(f"memory payload contains multiple {prefix} tags")
    return values[0] if values else ""


class LightMemoryNativeAdapter:
    extraction_mode = "flat"
    memory_system = "lightmem"
    include_summary_store = False

    @property
    def _state_path(self) -> Path:
        return self.store_dir / "lightmem_state.json"

    @property
    def _token_statistics_path(self) -> Path:
        return self.store_dir / "token_statistics.json"

    def _memory_runtime(self) -> Any:
        if self._injected_backend:
            runtime = getattr(self, "_injected_runtime", None)
            if runtime is None:
                runtime = SimpleNamespace(GLOBAL_TOPIC_IDX=0)
                self._injected_runtime = runtime
            return runtime
        return importlib.import_module("lightmem.memory.lightmem")

    def _activate_runtime_state(self) -> Any:
        runtime = self._memory_runtime()
        topic_index = 0
        if self._state_path.exists():
            state = json.loads(self._state_path.read_text(encoding="utf-8"))
            if state.get("schema_version") != "personsim_lightmem_runtime_state_v1":
                raise ValueError("unsupported LightMem runtime state schema")
            topic_index = int(state.get("global_topic_idx", 0))
        runtime.GLOBAL_TOPIC_IDX = topic_index
        return runtime

    def _persist_runtime_state(self, runtime: Any) -> None:
        value = {
            "schema_version": "personsim_lightmem_runtime_state_v1",
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "global_topic_idx": int(getattr(runtime, "GLOBAL_TOPIC_IDX", 0)),
        }
        _atomic_json_write(self._state_path, value)

    def __init__(
        self,
        *,
        store_dir: Path,
        persona_id: str,
        run_id: str,
        setting: str,
        api_key: str,
        memory: Any | None = None,
        read_only: bool = False,
        base_url: str = DEFAULT_BASE_URL,
        llm_model: str = DEFAULT_LLM_MODEL,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        llmlingua_model: str = DEFAULT_LLMLINGUA_MODEL,
    ) -> None:
        for value, name in (
            (persona_id, "persona_id"),
            (run_id, "run_id"),
            (api_key, "api_key"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if setting not in {"lifelong", "scaling"}:
            raise ValueError("setting must be lifelong or scaling")
        _public_endpoint(base_url)
        self.store_dir = store_dir.resolve()
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.persona_id = persona_id
        self.run_id = run_id
        self.setting = setting
        self.read_only = read_only
        self.base_url = base_url
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.llmlingua_model = llmlingua_model
        self._injected_backend = memory is not None
        self._read_only_temp: tempfile.TemporaryDirectory[str] | None = None
        self._retrieval_store_dir = self.store_dir
        if self.read_only and not self._injected_backend:
            source_paths = [self.store_dir / "qdrant"]
            if self.include_summary_store:
                source_paths.append(self.store_dir / "qdrant_summary")
            missing = [path.name for path in source_paths if not path.is_dir()]
            if missing:
                raise FileNotFoundError(
                    f"frozen {self.memory_system} shard is missing: " + ", ".join(missing)
                )
            self._read_only_temp = tempfile.TemporaryDirectory(
                prefix=f"personsim_{self.memory_system}_{persona_id}_",
                ignore_cleanup_errors=True,
            )
            self._retrieval_store_dir = Path(self._read_only_temp.name)
            for source_path in source_paths:
                shutil.copytree(source_path, self._retrieval_store_dir / source_path.name)
        self._write_config()
        self.memory = memory or self._create_memory(api_key)
        self._cumulative_token_statistics = self._load_token_statistics()
        self._session_token_snapshot = self.memory.get_token_statistics()

    def _load_token_statistics(self) -> dict[str, Any]:
        if not self._token_statistics_path.is_file():
            return {}
        value = json.loads(self._token_statistics_path.read_text(encoding="utf-8"))
        expected = {
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
        }
        if value.get("schema_version") != "personsim_memory_token_statistics_v1":
            raise ValueError("unsupported token statistics schema")
        if any(value.get(key) != expected_value for key, expected_value in expected.items()):
            raise ValueError("token statistics belong to another memory shard")
        statistics = value.get("token_statistics")
        if not isinstance(statistics, dict):
            raise ValueError("token statistics payload must be an object")
        return statistics

    def _capture_token_statistics(self) -> tuple[dict[str, Any], dict[str, Any]]:
        current = self.memory.get_token_statistics()
        current = current if isinstance(current, dict) else {}
        delta = _statistics_delta(current, self._session_token_snapshot)
        self._cumulative_token_statistics = _add_statistics(
            self._cumulative_token_statistics,
            delta,
        )
        self._session_token_snapshot = current
        if not self.read_only:
            value = {
                "schema_version": "personsim_memory_token_statistics_v1",
                "memory_system": self.memory_system,
                "persona_id": self.persona_id,
                "run_id": self.run_id,
                "setting": self.setting,
                "token_statistics": self._cumulative_token_statistics,
            }
            _atomic_json_write(self._token_statistics_path, value)
        return self._cumulative_token_statistics, delta

    @property
    def system_root(self) -> Path:
        return Path(__file__).resolve().parents[2] / self.memory_system

    def _write_config(self) -> None:
        config = {
            "schema_version": "personsim_lightmemory_adapter_v2",
            "memory_system": self.memory_system,
            "extraction_mode": self.extraction_mode,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "read_only": self.read_only,
            "base_url_fingerprint": _public_endpoint(self.base_url),
            "llm_model": self.llm_model,
            "embedding_model": self.embedding_model,
            "embedding_model_revision": model_revision(self.embedding_model),
            "llmlingua_model": self.llmlingua_model,
            "llmlingua_model_revision": model_revision(self.llmlingua_model),
        }
        path = self.store_dir / "adapter_config.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            comparable = {key: existing.get(key) for key in config if key != "read_only"}
            expected = {key: value for key, value in config.items() if key != "read_only"}
            if comparable != expected:
                raise ValueError("existing LightMemory store identity differs from configuration")
            return
        if self.read_only and not self._injected_backend:
            raise FileNotFoundError(
                f"frozen {self.memory_system} shard is missing adapter_config.json"
            )
        _atomic_json_write(path, config)

    def _create_memory(self, api_key: str) -> Any:
        vendor_root = self.system_root / "vendor" / "LightMem"
        if not vendor_root.is_dir():
            raise FileNotFoundError(f"official LightMem source is missing: {vendor_root}")
        source_root = vendor_root / "src"
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        system_cache = _model_cache_dir()
        os.environ["HF_HOME"] = str(system_cache / "huggingface")
        # Sentence-Transformers resolves models through the Hugging Face hub
        # cache; one snapshot there (fetched by setup_runtime.py) serves every
        # native system, so point its cache folder at the same location.
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(system_cache / "huggingface" / "hub")
        # The embedding and LLMLingua-2 models are fetched once by
        # setup_runtime.py.  Without offline mode every store open issues hub
        # metadata requests, which stall (5 retries each) on restricted networks
        # and make runs depend on Hugging Face availability.  Matches A-Mem.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        collection = f"personsim_{self.memory_system}_{_safe_id(self.persona_id)}"
        if self.read_only:
            return self._create_retrieval_only_memory(collection)

        from lightmem.memory.lightmem import LightMemory

        config: dict[str, Any] = {
            "pre_compress": True,
            "pre_compressor": {
                "model_name": "llmlingua-2",
                "configs": {
                    "llmlingua_config": {
                        "model_name": local_model_path(self.llmlingua_model),
                        "device_map": "cpu",
                        "use_llmlingua2": True,
                    },
                    "compress_config": {
                        "instruction": "",
                        "rate": 0.8,
                        "target_token": -1,
                    },
                },
            },
            "topic_segment": True,
            "precomp_topic_shared": True,
            "topic_segmenter": {"model_name": "llmlingua-2"},
            "messages_use": "hybrid",
            "metadata_generate": True,
            "text_summary": True,
            "memory_manager": {
                "model_name": "openai",
                "configs": {
                    "model": self.llm_model,
                    "api_key": api_key,
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "openai_base_url": self.base_url,
                },
            },
            "extract_threshold": 0.1,
            "index_strategy": "embedding",
            "text_embedder": {
                "model_name": "huggingface",
                "configs": {
                    "model": local_model_path(self.embedding_model),
                    "embedding_dims": 384,
                    "model_kwargs": {"device": "cpu"},
                },
            },
            "retrieve_strategy": "embedding",
            "embedding_retriever": {
                "model_name": "qdrant",
                "configs": {
                    "collection_name": collection,
                    "embedding_model_dims": 384,
                    "path": str(self.store_dir / "qdrant"),
                    "on_disk": True,
                },
            },
            "update": "offline",
            "extraction_mode": self.extraction_mode,
            "logging": {
                "level": "INFO",
                "file_enabled": False,
                # LightMemory logs raw queries/results at INFO and extracted
                # facts in warnings. Keep those content loggers silent; the
                # memory manager emits only safe status/count diagnostics.
                "suppress_loggers": [
                    "LightMemory",
                    "lightmem.factory.retriever.embeddingretriever.qdrant",
                    "httpcore",
                    "openai",
                    "urllib3",
                    "httpx",
                ],
            },
        }
        if self.include_summary_store:
            config["summary_retriever"] = {
                "model_name": "qdrant",
                "configs": {
                    "collection_name": f"{collection}_summary",
                    "embedding_model_dims": 384,
                    "path": str(self.store_dir / "qdrant_summary"),
                    "on_disk": True,
                },
            }
        return LightMemory.from_config(config)

    def _create_retrieval_only_memory(self, collection: str) -> Any:
        from lightmem.configs.retriever.embeddingretriever.base import (
            EmbeddingRetrieverConfig,
        )
        from lightmem.configs.text_embedder.base import TextEmbedderConfig
        from lightmem.factory.retriever.embeddingretriever.factory import (
            EmbeddingRetrieverFactory,
        )
        from lightmem.factory.text_embedder.factory import TextEmbedderFactory

        cache_key = (str(self.system_root), local_model_path(self.embedding_model))
        text_embedder = _READ_ONLY_TEXT_EMBEDDERS.get(cache_key)
        if text_embedder is None:
            text_embedder = TextEmbedderFactory.from_config(
                TextEmbedderConfig(
                    model_name="huggingface",
                    configs={
                        "model": local_model_path(self.embedding_model),
                        "embedding_dims": 384,
                        "model_kwargs": {"device": "cpu"},
                    },
                )
            )
            _READ_ONLY_TEXT_EMBEDDERS[cache_key] = text_embedder

        def open_retriever(path: Path, name: str) -> Any:
            return EmbeddingRetrieverFactory.from_config(
                EmbeddingRetrieverConfig(
                    model_name="qdrant",
                    configs={
                        "collection_name": name,
                        "embedding_model_dims": 384,
                        "path": str(path),
                        "on_disk": True,
                    },
                )
            )

        value = SimpleNamespace(
            text_embedder=text_embedder,
            embedding_retriever=open_retriever(
                self._retrieval_store_dir / "qdrant",
                collection,
            ),
            get_token_statistics=lambda: {},
        )
        if self.include_summary_store:
            value.summary_retriever = open_retriever(
                self._retrieval_store_dir / "qdrant_summary",
                f"{collection}_summary",
            )
        return value

    @staticmethod
    def _point_ids(retriever: Any) -> set[str]:
        return {
            str(point["id"])
            for point in retriever.get_all(with_vectors=False, with_payload=True)
            if isinstance(point, dict) and point.get("id") is not None
        }

    @staticmethod
    def _messages(record: TaskMemoryRecord) -> list[dict[str, str]]:
        timestamp = datetime(2026, 1, 1, 9, 0, 0) + timedelta(
            days=record.task_index - 1
        )
        rendered = timestamp.strftime("%Y-%m-%d %H:%M:%S")
        return [
            {
                "role": turn["role"],
                "content": turn["content"],
                "time_stamp": rendered,
                "speaker_id": (
                    record.persona_id if turn["role"] == "user" else "personsim_agent"
                ),
                "speaker_name": (
                    "Personsim User" if turn["role"] == "user" else "Personsim Agent"
                ),
                "task_id": record.task_id,
            }
            for turn in record.source_turns
        ]

    def _validate_record(self, record: TaskMemoryRecord) -> None:
        if self.read_only:
            raise PermissionError(f"frozen {self.memory_system} shard is read-only")
        if record.memory_system != self.memory_system:
            raise ValueError("task record belongs to another memory system")
        if record.persona_id != self.persona_id:
            raise ValueError("task record belongs to another persona")
        if record.run_id != self.run_id or record.setting != self.setting:
            raise ValueError("task record run identity differs from adapter")

    def write_task(self, record: TaskMemoryRecord) -> WriteReceipt:
        if os.environ.get("PERSOSIM_LIGHTMEM_COVERAGE_FIX", "1") == "1":
            from ._lightmem_coverage import write_lightmem_with_coverage

            return write_lightmem_with_coverage(self, record)
        self._validate_record(record)
        runtime = self._activate_runtime_state()
        before = self._point_ids(self.memory.embedding_retriever)
        try:
            result = self.memory.add_memory(
                messages=self._messages(record),
                force_segment=True,
                force_extract=True,
                boundmem_tags=[
                    "personsim",
                    f"user:{self.persona_id}",
                    f"task:{record.task_id}",
                    f"success:{str(record.interaction_success).lower()}",
                ],
            )
        finally:
            self._persist_runtime_state(runtime)
        after = self._point_ids(self.memory.embedding_retriever)
        new_ids = tuple(sorted(after - before))
        _, delta = self._capture_token_statistics()
        summary = delta.get("summary") if isinstance(delta, dict) else {}
        summary = summary if isinstance(summary, dict) else {}
        return WriteReceipt(
            task_id=record.task_id,
            native_memory_ids=new_ids,
            native_memory_count=len(new_ids),
            llm_calls=int(result.get("api_call_nums", 0)) if isinstance(result, dict) else 0,
            embedding_calls=int(summary.get("total_embedding_calls", 0) or 0),
            token_usage={
                "total_tokens": int(summary.get("total_llm_tokens", 0) or 0),
            },
        )

    def _candidate_from_hit(
        self,
        hit: dict[str, Any],
        *,
        representation_type: str,
        text_field: str,
    ) -> MemoryCandidate:
        payload = hit.get("payload") or {}
        if not isinstance(payload, dict):
            raise ValueError("LightMemory search payload must be an object")
        source_user_id = _tag_value(payload.get("bam_tags"), "user:")
        if source_user_id and source_user_id != self.persona_id:
            raise ValueError("LightMemory search returned another persona")
        source_user_id = source_user_id or self.persona_id
        task_id = _tag_value(payload.get("bam_tags"), "task:")
        if not task_id:
            raise ValueError("LightMemory search result is missing task provenance")
        score_value = hit.get("score")
        score = float(score_value) if isinstance(score_value, (int, float)) else None
        text = _strip_bam_tags(str(payload.get(text_field) or ""))
        metadata = dict(payload)
        success = _tag_value(payload.get("bam_tags"), "success:")
        if success:
            metadata["interaction_success"] = success == "true"
        return MemoryCandidate(
            memory_system=self.memory_system,
            memory_id=str(hit.get("id") or ""),
            text=text,
            source_user_id=source_user_id,
            source_task_ids=(task_id,),
            representation_type=representation_type,
            raw_score=score,
            score_kind="similarity",
            ranking_score=score,
            metadata=metadata,
        )

    def _entry_candidates(self, query: str, limit: int) -> list[MemoryCandidate]:
        query_vector = self.memory.text_embedder.embed(query)
        hits = self.memory.embedding_retriever.search(
            query_vector=query_vector,
            limit=limit,
            filters=None,
            return_full=True,
        )
        return [
            self._candidate_from_hit(
                hit,
                representation_type=(
                    str((hit.get("payload") or {}).get("entry_type") or self.extraction_mode)
                ),
                text_field="memory",
            )
            for hit in hits
        ]

    def retrieve_self(self, query: str, limit: int) -> list[MemoryCandidate]:
        return self.retrieve(query, limit)

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("LightMemory retrieval query must be non-empty")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("LightMemory retrieval limit must be positive")
        return self._entry_candidates(query, limit)

    def periodic_update(self, task_index: int, period_id: str) -> dict[str, Any]:
        if self.read_only:
            raise PermissionError(f"frozen {self.memory_system} shard is read-only")
        queue_result = self.memory.construct_update_queue_all_entries()
        update_result = self.memory.offline_update_all_entries()
        cumulative, delta = self._capture_token_statistics()
        return {
            "performed": True,
            "operation": "offline_update",
            "task_index": task_index,
            "period_id": period_id,
            "queue_result": queue_result,
            "update_result": update_result,
            "token_statistics": cumulative,
            "operation_token_usage": delta,
        }

    def checkpoint(self) -> dict[str, Any]:
        cumulative, _ = self._capture_token_statistics()
        return {
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "native_memory_count": len(self._point_ids(self.memory.embedding_retriever)),
            "token_statistics": cumulative,
            "read_only": self.read_only,
        }

    def close(self) -> None:
        for name in ("embedding_retriever", "summary_retriever"):
            retriever = getattr(self.memory, name, None)
            client = getattr(retriever, "client", None)
            close = getattr(client, "close", None)
            if callable(close):
                close()
        if self._read_only_temp is not None:
            self.memory = None
            gc.collect()
            self._read_only_temp.cleanup()
            self._read_only_temp = None

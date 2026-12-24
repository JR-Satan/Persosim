from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from integration.contracts import MemoryCandidate, TaskMemoryRecord, WriteReceipt
from integration.api_routing import _public_endpoint


DEFAULT_BASE_URL = "https://api.chatanywhere.tech/v1"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


class Mem0Adapter:
    memory_system = "mem0"

    def __init__(
        self,
        *,
        store_dir: Path,
        persona_id: str,
        run_id: str,
        setting: str,
        api_key: str,
        client: Any | None = None,
        read_only: bool = False,
        base_url: str = DEFAULT_BASE_URL,
        llm_model: str = DEFAULT_LLM_MODEL,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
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
        self._injected_backend = client is not None
        self._read_only_temp: tempfile.TemporaryDirectory[str] | None = None
        self._runtime_store_dir = self.store_dir
        if self.read_only and not self._injected_backend:
            source_qdrant = self.store_dir / "qdrant"
            if not source_qdrant.is_dir():
                raise FileNotFoundError("frozen Mem0 shard is missing its Qdrant store")
            self._read_only_temp = tempfile.TemporaryDirectory(
                prefix=f"personsim_mem0_{persona_id}_",
                ignore_cleanup_errors=True,
            )
            self._runtime_store_dir = Path(self._read_only_temp.name)
            shutil.copytree(source_qdrant, self._runtime_store_dir / "qdrant")
            source_home = self.store_dir / "mem0_home"
            if source_home.is_dir():
                shutil.copytree(source_home, self._runtime_store_dir / "mem0_home")
            source_history = self.store_dir / "history.db"
            if source_history.is_file():
                shutil.copy2(source_history, self._runtime_store_dir / "history.db")
        self._write_config()
        self.client = client or self._create_client(api_key)

    def _write_config(self) -> None:
        config = {
            "schema_version": "personsim_mem0_adapter_v2",
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "read_only": self.read_only,
            "base_url_fingerprint": _public_endpoint(self.base_url),
            "llm_model": self.llm_model,
            "embedding_model": self.embedding_model,
        }
        path = self.store_dir / "adapter_config.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            comparable = {key: existing.get(key) for key in config if key != "read_only"}
            expected = {key: value for key, value in config.items() if key != "read_only"}
            if comparable != expected:
                raise ValueError("existing Mem0 adapter store identity differs from configuration")
            return
        if self.read_only and not self._injected_backend:
            raise FileNotFoundError("frozen Mem0 shard is missing adapter_config.json")
        path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _create_client(self, api_key: str) -> Any:
        os.environ["MEM0_TELEMETRY"] = "false"
        os.environ["MEM0_DIR"] = str(self._runtime_store_dir / "mem0_home")
        from mem0 import Memory

        config = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": self.llm_model,
                    "api_key": api_key,
                    "openai_base_url": self.base_url,
                    "temperature": 0.0,
                    "max_tokens": 1536,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": self.embedding_model,
                    "api_key": api_key,
                    "openai_base_url": self.base_url,
                    "embedding_dims": 1536,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "personsim_mem0",
                    "embedding_model_dims": 1536,
                    "path": str(self._runtime_store_dir / "qdrant"),
                    "on_disk": True,
                },
            },
            "history_db_path": str(self._runtime_store_dir / "history.db"),
            "version": "v1.1",
        }
        return Memory.from_config(config)

    @staticmethod
    def _items(response: Any) -> list[dict[str, Any]]:
        if isinstance(response, dict) and isinstance(response.get("results"), list):
            return [row for row in response["results"] if isinstance(row, dict)]
        return []

    def write_task(self, record: TaskMemoryRecord) -> WriteReceipt:
        if self.read_only:
            raise PermissionError("frozen Mem0 shard is read-only")
        if record.memory_system != self.memory_system:
            raise ValueError("task record belongs to another memory system")
        if record.persona_id != self.persona_id:
            raise ValueError("task record belongs to another persona")
        if record.run_id != self.run_id or record.setting != self.setting:
            raise ValueError("task record run identity differs from Mem0 adapter")
        messages = [dict(turn) for turn in record.source_turns]
        metadata={
            "source": "personsim_eval",
            "run_id": self.run_id,
            "setting": self.setting,
            "persona_id": self.persona_id,
            "task_id": record.task_id,
            "task_index": record.task_index,
            "period_id": record.period_id,
            "interaction_success": record.interaction_success,
        }
        response = self.client.add(
            messages,
            user_id=self.persona_id,
            metadata=metadata,
        )
        ids = tuple(
            str(row["id"])
            for row in self._items(response)
            if isinstance(row.get("id"), str) and row["id"].strip()
        )
        self.last_coverage_repair = {
            "mode": "none",
            "attempted": False,
            "fallback_used": False,
            "native_memory_count_after_repair": len(ids),
        }
        if not ids:
            # Mem0 can occasionally return an empty extraction result for a
            # substantive task.  Preserve the observable task explicitly rather
            # than reporting a successful zero-memory write.  infer=False is
            # Mem0's supported raw-message path; no evaluator/hidden data enter.
            response = self.client.add(
                messages,
                user_id=self.persona_id,
                metadata=metadata,
                infer=False,
            )
            ids = tuple(
                str(row["id"])
                for row in self._items(response)
                if isinstance(row.get("id"), str) and row["id"].strip()
            )
            self.last_coverage_repair = {
                "mode": "raw_fallback",
                "attempted": True,
                "fallback_used": True,
                "native_memory_count_after_repair": len(ids),
            }
        if not ids:
            raise RuntimeError(
                f"{record.task_id}: Mem0 coverage fallback produced no memories"
            )
        return WriteReceipt(
            task_id=record.task_id,
            native_memory_ids=ids,
            native_memory_count=len(ids),
        )

    def retrieve_self(self, query: str, limit: int) -> list[MemoryCandidate]:
        return self.retrieve(query, limit)

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Mem0 retrieval query must be non-empty")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("Mem0 retrieval limit must be positive")
        response = self.client.search(
            query=query,
            top_k=limit,
            filters={"user_id": self.persona_id},
        )
        candidates = []
        for row in self._items(response):
            metadata = row.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise ValueError("Mem0 search metadata must be an object")
            source_user_id = str(row.get("user_id") or metadata.get("persona_id") or "")
            if source_user_id != self.persona_id:
                raise ValueError("Mem0 search returned another persona")
            task_id = str(metadata.get("task_id") or "")
            if not task_id:
                raise ValueError("Mem0 search result is missing task provenance")
            score_value = row.get("score")
            score = float(score_value) if isinstance(score_value, (int, float)) else None
            candidates.append(
                MemoryCandidate(
                    memory_system=self.memory_system,
                    memory_id=str(row.get("id") or ""),
                    text=str(row.get("memory") or ""),
                    source_user_id=source_user_id,
                    source_task_ids=(task_id,),
                    representation_type="fact",
                    raw_score=score,
                    score_kind="similarity",
                    ranking_score=score,
                    metadata=dict(metadata),
                )
            )
        return candidates

    def periodic_update(self, task_index: int, period_id: str) -> dict[str, Any]:
        return {"performed": False, "reason": "mem0_has_no_periodic_update"}

    def checkpoint(self) -> dict[str, Any]:
        return {
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "store_dir": str(self.store_dir),
            "read_only": self.read_only,
        }

    def close(self) -> None:
        vector_store = getattr(self.client, "vector_store", None)
        qdrant = getattr(vector_store, "client", None)
        close = getattr(qdrant, "close", None)
        if callable(close):
            close()
        if self._read_only_temp is not None:
            self.client = None
            self._read_only_temp.cleanup()
            self._read_only_temp = None

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

from integration.contracts import MemoryCandidate, TaskMemoryRecord, WriteReceipt
from integration.api_routing import _public_endpoint
from ._model_identity import local_model_path, model_revision


def _ensure_chroma_sqlite() -> None:
    """Chroma needs SQLite >= 3.35; older distributions (e.g. RHEL 8 family)
    ship 3.26.  Substitute the bundled ``pysqlite3`` build when available.
    Must run before ``chromadb`` is first imported."""
    import sqlite3

    if tuple(int(part) for part in sqlite3.sqlite_version.split(".")[:2]) >= (3, 35):
        return
    try:
        import pysqlite3  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on the host
        raise RuntimeError(
            f"A-Mem's Chroma store needs SQLite >= 3.35 (found {sqlite3.sqlite_version}); "
            "install pysqlite3-binary in the a_mem environment"
        ) from exc
    sys.modules["sqlite3"] = pysqlite3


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
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EVO_THRESHOLD = 10
_READ_ONLY_EMBEDDERS: dict[str, Any] = {}

_PERSONA_RE = re.compile(r"\[persona_id=([^\]]+)\]")
_TASK_RE = re.compile(r"\[task_id=([^\]]+)\]")
_TASK_INDEX_RE = re.compile(r"\[task_index=(\d+)\]")
_SUCCESS_RE = re.compile(r"\[interaction_success=(true|false)\]")
_SOURCE_TURNS_PREFIX = "[personsim_source_turns_v1] "


def _note_dict(note: Any) -> dict[str, Any]:
    return {
        "content": note.content,
        "id": note.id,
        "keywords": list(note.keywords),
        "links": list(note.links),
        "retrieval_count": int(note.retrieval_count),
        "timestamp": note.timestamp,
        "last_accessed": note.last_accessed,
        "context": note.context,
        "evolution_history": list(note.evolution_history),
        "category": note.category,
        "tags": list(note.tags),
    }


def _note_metadata(note: Any) -> dict[str, Any]:
    return {
        "id": note.id,
        "content": note.content,
        "keywords": note.keywords,
        "links": note.links,
        "retrieval_count": note.retrieval_count,
        "timestamp": note.timestamp,
        "last_accessed": note.last_accessed,
        "context": note.context,
        "evolution_history": note.evolution_history,
        "category": note.category,
        "tags": note.tags,
    }


class AMemAdapter:
    memory_system = "a_mem"

    def __init__(
        self,
        *,
        store_dir: Path,
        persona_id: str,
        run_id: str,
        setting: str,
        api_key: str,
        system: Any | None = None,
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
        self._injected_backend = system is not None
        self.state_path = self.store_dir / "a_mem_state.json"
        self._read_only_temp: tempfile.TemporaryDirectory[str] | None = None
        self._chroma_dir = self.store_dir / "chroma"
        if read_only and system is None:
            source_chroma = self.store_dir / "chroma"
            if not source_chroma.is_dir():
                raise FileNotFoundError("frozen A-Mem shard is missing its Chroma store")
            self._read_only_temp = tempfile.TemporaryDirectory(
                prefix=f"personsim_a_mem_{persona_id}_",
                ignore_cleanup_errors=True,
            )
            self._chroma_dir = Path(self._read_only_temp.name) / "chroma"
            shutil.copytree(source_chroma, self._chroma_dir)
        self._write_config()
        self.system = system or self._create_system(api_key)
        self.system.evo_threshold = EVO_THRESHOLD
        if self.system.evo_threshold != EVO_THRESHOLD:
            raise RuntimeError("A-Mem evo_threshold must be 10")

    @property
    def vendor_root(self) -> Path:
        return Path(__file__).resolve().parents[2] / "a_mem" / "vendor" / "A-mem"

    def _write_config(self) -> None:
        config = {
            "schema_version": "personsim_a_mem_adapter_v2",
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "read_only": self.read_only,
            "base_url_fingerprint": _public_endpoint(self.base_url),
            "llm_model": self.llm_model,
            "embedding_model": self.embedding_model,
            "embedding_model_revision": model_revision(self.embedding_model),
            "evo_threshold": EVO_THRESHOLD,
        }
        path = self.store_dir / "adapter_config.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            comparable = {key: existing.get(key) for key in config if key != "read_only"}
            expected = {key: value for key, value in config.items() if key != "read_only"}
            if comparable != expected:
                raise ValueError("existing A-Mem store identity differs from configuration")
            return
        if self.read_only and not self._injected_backend:
            raise FileNotFoundError("frozen A-Mem shard is missing adapter_config.json")
        path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _create_system(self, api_key: str) -> Any:
        if not self.vendor_root.is_dir():
            raise FileNotFoundError(f"official A-Mem source is missing: {self.vendor_root}")
        if str(self.vendor_root) not in sys.path:
            sys.path.insert(0, str(self.vendor_root))
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["OPENAI_BASE_URL"] = self.base_url
        shared_cache = _model_cache_dir()
        os.environ["HF_HOME"] = str(shared_cache / "huggingface")
        # Sentence-Transformers resolves models through the Hugging Face hub
        # cache; one snapshot there (fetched by setup_runtime.py) serves every
        # native system, so point its cache folder at the same location.
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(shared_cache / "huggingface" / "hub")
        # The embedding model is downloaded during preflight. Formal resumes
        # must not depend on Hugging Face availability or perform metadata HEAD
        # requests before opening the persistent Chroma shard.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["ANONYMIZED_TELEMETRY"] = "False"
        os.environ["DO_NOT_TRACK"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        _ensure_chroma_sqlite()
        if self.read_only:
            return self._create_read_only_system()

        from agentic_memory.memory_system import AgenticMemorySystem, MemoryNote
        from agentic_memory.retrievers import PersistentChromaRetriever

        system = AgenticMemorySystem(
            model_name=local_model_path(self.embedding_model),
            llm_backend="openai",
            llm_model=self.llm_model,
            evo_threshold=EVO_THRESHOLD,
            api_key=api_key,
        )
        system.retriever = PersistentChromaRetriever(
            directory=str(self._chroma_dir),
            collection_name="personsim_memories",
            model_name=local_model_path(self.embedding_model),
            extend=True,
        )
        system.retriever.collection = system.retriever.client.get_collection(
            name="personsim_memories",
            embedding_function=system.retriever.embedding_function,
        )
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if int(state.get("evo_threshold", -1)) != EVO_THRESHOLD:
                raise ValueError("persisted A-Mem evo_threshold differs from 10")
            system.memories = {
                str(row["id"]): MemoryNote(**row)
                for row in state.get("memories") or []
            }
            system.evo_cnt = int(state.get("evo_cnt", 0))

        def persistent_consolidate(instance: Any) -> None:
            current = instance.retriever.collection.get()
            ids = list(current.get("ids") or [])
            if ids:
                instance.retriever.collection.delete(ids=ids)
            for memory in instance.memories.values():
                instance.retriever.add_document(
                    memory.content,
                    _note_metadata(memory),
                    memory.id,
                )

        system.consolidate_memories = types.MethodType(persistent_consolidate, system)
        return system

    def _create_read_only_system(self) -> Any:
        import chromadb
        from sentence_transformers import SentenceTransformer

        embedder = _READ_ONLY_EMBEDDERS.get(local_model_path(self.embedding_model))
        if embedder is None:
            embedder = SentenceTransformer(local_model_path(self.embedding_model), device="cpu")
            _READ_ONLY_EMBEDDERS[local_model_path(self.embedding_model)] = embedder
        client = chromadb.PersistentClient(path=str(self._chroma_dir))
        collection = client.get_collection(name="personsim_memories")
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if state.get("schema_version") != "personsim_a_mem_state_v1":
            raise ValueError("unsupported frozen A-Mem state schema")
        if int(state.get("evo_threshold", -1)) != EVO_THRESHOLD:
            raise ValueError("frozen A-Mem evo_threshold differs from 10")
        memories = {
            str(row["id"]): row
            for row in state.get("memories") or []
            if isinstance(row, dict) and row.get("id")
        }

        def search_agentic(query: str, k: int) -> list[dict[str, Any]]:
            count = int(collection.count())
            if count == 0:
                return []
            vector = embedder.encode(query, normalize_embeddings=False)
            if hasattr(vector, "tolist"):
                vector = vector.tolist()
            result = collection.query(
                query_embeddings=[list(vector)],
                n_results=min(k, count),
                include=["documents", "metadatas", "distances"],
            )
            rows = []
            ids = (result.get("ids") or [[]])[0]
            documents = (result.get("documents") or [[]])[0]
            metadatas = (result.get("metadatas") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            for index, memory_id in enumerate(ids):
                metadata = metadatas[index] if index < len(metadatas) else {}
                rows.append(
                    {
                        "id": str(memory_id),
                        "content": str(documents[index]),
                        "score": float(distances[index]),
                        "is_neighbor": False,
                        **(metadata if isinstance(metadata, dict) else {}),
                    }
                )
            return rows

        return types.SimpleNamespace(
            retriever=types.SimpleNamespace(client=client, collection=collection),
            memories=memories,
            evo_cnt=int(state.get("evo_cnt", 0)),
            evo_threshold=EVO_THRESHOLD,
            search_agentic=search_agentic,
        )

    def _persist_state(self) -> None:
        if self.read_only:
            return
        value = {
            "schema_version": "personsim_a_mem_state_v1",
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "evo_threshold": EVO_THRESHOLD,
            "evo_cnt": int(self.system.evo_cnt),
            "memories": [
                _note_dict(note)
                for note in sorted(self.system.memories.values(), key=lambda item: item.id)
            ],
        }
        stage = self.state_path.with_suffix(".json.tmp")
        stage.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        stage.replace(self.state_path)

    @staticmethod
    def _render_note(record: TaskMemoryRecord) -> str:
        lines = [
            (
                f"[persona_id={record.persona_id}]"
                f"[task_id={record.task_id}]"
                f"[task_index={record.task_index}]"
                f"[period_id={record.period_id}]"
                f"[interaction_success={str(record.interaction_success).lower()}]"
            )
        ]
        # JSON preserves the actual turn boundaries even when content itself
        # contains newlines or a line starting with "user:" / "assistant:".
        lines.append(_SOURCE_TURNS_PREFIX + json.dumps(
            list(record.source_turns), ensure_ascii=False, separators=(",", ":")
        ))
        return "\n".join(lines)

    def write_task(self, record: TaskMemoryRecord) -> WriteReceipt:
        if self.read_only:
            raise PermissionError("frozen A-Mem shard is read-only")
        if record.memory_system != self.memory_system:
            raise ValueError("task record belongs to another memory system")
        if record.persona_id != self.persona_id:
            raise ValueError("task record belongs to another persona")
        if record.run_id != self.run_id or record.setting != self.setting:
            raise ValueError("task record run identity differs from A-Mem adapter")
        content = self._render_note(record)
        analysis = self.system.analyze_content(content)
        memory_id = self.system.add_note(
            content,
            keywords=list(analysis.get("keywords") or []),
            context=str(analysis.get("context") or "Personsim task dialogue"),
            tags=list(analysis.get("tags") or []),
            category="Personsim dialogue",
        )
        # Evolution can mutate existing notes' graph metadata.  Re-index the
        # persistent collection immediately so a later retrieval sees the same
        # state that is checkpointed in a_mem_state.json.
        self.system.consolidate_memories()
        self._persist_state()
        return WriteReceipt(
            task_id=record.task_id,
            native_memory_ids=(str(memory_id),),
            native_memory_count=1,
            llm_calls=1,
        )

    @staticmethod
    def _identity(content: str) -> tuple[str, str, int | None, bool | None]:
        persona = _PERSONA_RE.search(content)
        tasks = tuple(dict.fromkeys(_TASK_RE.findall(content)))
        task_index = _TASK_INDEX_RE.search(content)
        interaction_success = _SUCCESS_RE.search(content)
        if persona is None or not tasks:
            raise ValueError("A-Mem result is missing persona/task provenance")
        if len(tasks) != 1:
            raise ValueError("A-Mem note unexpectedly contains multiple task identities")
        return (
            persona.group(1),
            tasks[0],
            int(task_index.group(1)) if task_index else None,
            interaction_success.group(1) == "true" if interaction_success else None,
        )

    @staticmethod
    def _visible_text(content: str) -> str:
        """Return source-grounded user facts without prior agent answer text.

        A-Mem persists the complete native dialogue for provenance and its own
        evolution.  Re-injecting prior assistant prose, however, lets a generic
        vector hit overwrite the current task.  The Tested Agent therefore sees
        only the earlier user's stated constraints, values, and boundaries.
        """
        _, _, body = content.partition("\n")
        if body.startswith(_SOURCE_TURNS_PREFIX):
            turns = json.loads(body[len(_SOURCE_TURNS_PREFIX):])
            if not isinstance(turns, list) or any(
                not isinstance(turn, dict) or set(turn) != {"role", "content"}
                or turn["role"] not in {"user", "assistant"}
                or not isinstance(turn["content"], str)
                for turn in turns
            ):
                raise ValueError("A-Mem source turns have invalid role/content boundaries")
            return "\n".join(
                f"User: {turn['content'].strip()}" for turn in turns
                if turn["role"] == "user" and turn["content"].strip()
            ).strip()
        # Archived notes used line role labels. Keep full user continuations
        # until the next explicit role, never treating unlabelled answer lines
        # as user facts. Frozen stores remain untouched.
        lines = content.splitlines()[1:]
        user_turns: list[str] = []
        current_role: str | None = None
        current_lines: list[str] = []

        def finish_turn() -> None:
            if current_role == "user":
                value = "\n".join(current_lines).strip()
                if value:
                    user_turns.append(f"User: {value}")

        for line in lines:
            match = re.match(r"^(user|assistant)\s*:\s?(.*)$", line, re.IGNORECASE)
            if match:
                finish_turn()
                current_role = match.group(1).lower()
                current_lines = [match.group(2)]
            elif current_role == "user":
                current_lines.append(line)
        finish_turn()
        return "\n".join(user_turns).strip()

    def retrieve_self(self, query: str, limit: int) -> list[MemoryCandidate]:
        return self.retrieve(query, limit)

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A-Mem retrieval query must be non-empty")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("A-Mem retrieval limit must be positive")
        rows = self.system.search_agentic(query, k=limit)
        candidates = []
        for row in rows:
            content = str(row.get("content") or "")
            persona_id, task_id, task_index, interaction_success = self._identity(content)
            if persona_id != self.persona_id:
                raise ValueError("A-Mem search returned another persona")
            distance_value = row.get("score")
            distance = (
                float(distance_value)
                if isinstance(distance_value, (int, float))
                else None
            )
            metadata = dict(row)
            if task_index is not None:
                metadata["task_index"] = task_index
            if interaction_success is not None:
                metadata["interaction_success"] = interaction_success
            candidates.append(
                MemoryCandidate(
                    memory_system=self.memory_system,
                    memory_id=str(row.get("id") or ""),
                    text=self._visible_text(content),
                    source_user_id=persona_id,
                    source_task_ids=(task_id,),
                    representation_type=(
                        "linked_note" if row.get("is_neighbor") is True else "note"
                    ),
                    raw_score=distance,
                    score_kind="distance",
                    ranking_score=-distance if distance is not None else None,
                    metadata=metadata,
                )
            )
        return candidates

    def periodic_update(self, task_index: int, period_id: str) -> dict[str, Any]:
        if self.read_only:
            raise PermissionError("frozen A-Mem shard is read-only")
        return {"performed": False, "reason": "a_mem_evolves_during_write"}

    def checkpoint(self) -> dict[str, Any]:
        self._persist_state()
        return {
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "native_memory_count": len(self.system.memories),
            "evo_cnt": int(self.system.evo_cnt),
            "evo_threshold": int(self.system.evo_threshold),
            "read_only": self.read_only,
        }

    def close(self) -> None:
        self._persist_state()
        retriever = getattr(self.system, "retriever", None)
        client = getattr(retriever, "client", None)
        # Several read-only shards may share Chroma's process-global client
        # cache.  A previously closed shard can remove its identifier before a
        # later adapter closes, in which case Chroma's private ``_system``
        # property raises KeyError.  Closing remains best-effort and must not
        # prevent cleanup of the temporary read-only copy.
        try:
            chroma_system = getattr(client, "_system", None)
            stop = getattr(chroma_system, "stop", None)
            if callable(stop):
                stop()
            clear_cache = getattr(client, "clear_system_cache", None)
            if callable(clear_cache):
                clear_cache()
        except KeyError:
            pass
        if self._read_only_temp is not None:
            self.system = None
            gc.collect()
            self._read_only_temp.cleanup()
            self._read_only_temp = None

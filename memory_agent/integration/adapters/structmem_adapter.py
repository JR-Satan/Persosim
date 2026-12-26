from __future__ import annotations

import importlib
import json
import re
from datetime import datetime, timedelta
from typing import Any

from integration.contracts import MemoryCandidate

from ._lightmem_common import (
    LightMemoryNativeAdapter,
    _atomic_json_write,
    _strip_bam_tags,
    _tag_value,
)


class StructMemAdapter(LightMemoryNativeAdapter):
    memory_system = "structmem"
    extraction_mode = "event"
    include_summary_store = True

    @property
    def _state_path(self):
        return self.store_dir / "structmem_state.json"

    def _summary_runtime(self) -> Any:
        return importlib.import_module("lightmem.memory.lightmem")

    def _read_runtime_state(self) -> dict[str, Any]:
        if not self._state_path.exists():
            return {"global_topic_idx": 0, "last_summary_time": None}
        value = json.loads(self._state_path.read_text(encoding="utf-8"))
        if value.get("schema_version") != "personsim_structmem_runtime_state_v1":
            raise ValueError("unsupported StructMem runtime state schema")
        return value

    def _activate_runtime_state(self) -> Any:
        runtime = self._summary_runtime()
        state = self._read_runtime_state()
        runtime.GLOBAL_TOPIC_IDX = int(state.get("global_topic_idx", 0))
        raw_time = state.get("last_summary_time")
        runtime.GLOBAL_LAST_SUMMARY_TIME = (
            float(raw_time) if isinstance(raw_time, (int, float)) else None
        )
        return runtime

    def _persist_runtime_state(self, runtime: Any) -> None:
        summary_time = getattr(runtime, "GLOBAL_LAST_SUMMARY_TIME", None)
        value = {
            "schema_version": "personsim_structmem_runtime_state_v1",
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "run_id": self.run_id,
            "setting": self.setting,
            "global_topic_idx": int(getattr(runtime, "GLOBAL_TOPIC_IDX", 0)),
            "last_summary_time": (
                float(summary_time)
                if isinstance(summary_time, (int, float))
                else None
            ),
        }
        _atomic_json_write(self._state_path, value)

    def _entry_provenance(self) -> dict[str, tuple[str, str, bool | None]]:
        provenance: dict[str, tuple[str, str, bool | None]] = {}
        for point in self.memory.embedding_retriever.get_all(
            with_vectors=False,
            with_payload=True,
        ):
            if not isinstance(point, dict) or point.get("id") is None:
                continue
            payload = point.get("payload") or {}
            tags = payload.get("bam_tags") if isinstance(payload, dict) else None
            user_id = _tag_value(tags, "user:")
            task_id = _tag_value(tags, "task:")
            success = _tag_value(tags, "success:")
            if user_id and task_id:
                provenance[str(point["id"])] = (
                    user_id,
                    task_id,
                    success == "true" if success else None,
                )
        return provenance

    def _summary_candidates(
        self,
        query_vector: list[float],
        limit: int,
    ) -> list[MemoryCandidate]:
        provenance = self._entry_provenance()
        hits = self.memory.summary_retriever.search(
            query_vector=query_vector,
            limit=limit,
            filters=None,
            return_full=True,
        )
        candidates = []
        for hit in hits:
            payload = hit.get("payload") or {}
            if not isinstance(payload, dict):
                raise ValueError("StructMem summary payload must be an object")
            entry_ids = []
            for key in ("covered_entry_ids", "seed_entry_ids"):
                values = payload.get(key)
                if values is None:
                    continue
                if not isinstance(values, list) or any(
                    not isinstance(value, (str, int)) or isinstance(value, bool)
                    or not str(value).strip() for value in values
                ):
                    raise ValueError(f"StructMem summary has invalid {key}")
                entry_ids.extend(str(value) for value in values)
            if any(entry_id not in provenance for entry_id in entry_ids):
                raise ValueError("StructMem summary contains unresolved entry provenance")
            resolved = [provenance[entry_id] for entry_id in entry_ids]
            users = {user_id for user_id, _, _ in resolved}
            if users and users != {self.persona_id}:
                raise ValueError("StructMem summary contains another persona")
            task_ids = tuple(sorted({task_id for _, task_id, _ in resolved}))
            if not task_ids:
                raise ValueError("StructMem summary is missing task provenance")
            score_value = hit.get("score")
            score = float(score_value) if isinstance(score_value, (int, float)) else None
            metadata = dict(payload)
            success_values = [success for _, _, success in resolved]
            if success_values and all(value is not None for value in success_values):
                metadata["interaction_success"] = all(success_values)
            candidates.append(
                MemoryCandidate(
                    memory_system=self.memory_system,
                    memory_id=str(hit.get("id") or ""),
                    text=_strip_bam_tags(str(payload.get("summary") or "")),
                    source_user_id=self.persona_id,
                    source_task_ids=task_ids,
                    representation_type="summary",
                    raw_score=score,
                    score_kind="similarity",
                    ranking_score=score,
                    metadata=metadata,
                )
            )
        return candidates

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("StructMem retrieval query must be non-empty")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("StructMem retrieval limit must be positive")
        query_vector = self.memory.text_embedder.embed(query)
        entries = self._entry_candidates(query, limit)
        summaries = self._summary_candidates(query_vector, limit)
        combined = entries + summaries
        combined.sort(
            key=lambda candidate: (
                -(candidate.ranking_score if candidate.ranking_score is not None else float("-inf")),
                0 if candidate.representation_type == "summary" else 1,
                candidate.source_task_ids,
                candidate.memory_id,
            )
        )
        return combined[:limit]

    def _repair_missing_timestamps(self) -> int:
        """Make legacy LightMem entries safe for StructMem supplementary lookup.

        Some extraction responses produce a MemoryEntry with null timestamps.
        StructMem later uses ``time_stamp`` in a Qdrant exact-match filter, which
        rejects null as MatchValue.  Repair only metadata, using the task tag's
        deterministic on-policy day; vectors and memory text are untouched.
        """
        repaired = 0
        for entry in self.memory.embedding_retriever.get_all(
            with_vectors=False, with_payload=True
        ):
            payload = dict(entry.get("payload") or {})
            raw_time = payload.get("time_stamp")
            raw_float = payload.get("float_time_stamp")
            if raw_time is not None and raw_float is not None:
                continue
            task_id = _tag_value(payload.get("bam_tags"), "task:")
            match = re.fullmatch(r"task_(\d+)", task_id)
            if match:
                timestamp = datetime(2026, 1, 1, 9, 0, 0) + timedelta(
                    days=int(match.group(1)) - 1
                )
            elif isinstance(raw_float, (int, float)):
                timestamp = datetime.fromtimestamp(raw_float)
            else:
                # Keep an unidentifiable legacy entry out of exact-time grouping
                # rather than inventing a different task's date.
                continue
            payload["time_stamp"] = timestamp.strftime("%Y-%m-%d %H:%M:%S")
            payload["float_time_stamp"] = timestamp.timestamp()
            payload["weekday"] = timestamp.strftime("%a")
            self.memory.embedding_retriever.update(
                vector_id=entry["id"], payload=payload
            )
            repaired += 1
        return repaired

    def periodic_update(self, task_index: int, period_id: str) -> dict[str, Any]:
        if self.read_only:
            raise PermissionError("frozen structmem shard is read-only")
        runtime = self._activate_runtime_state()
        timestamp_repairs = self._repair_missing_timestamps()
        try:
            result = self.memory.summarize(
                time_window=31 * 24 * 60 * 60,
                process_all=True,
                enable_cross_event=True,
                retrieval_scope="global",
                top_k_seeds=15,
            )
        finally:
            self._persist_runtime_state(runtime)
        cumulative, delta = self._capture_token_statistics()
        return {
            "performed": True,
            "operation": "consolidation",
            "task_index": task_index,
            "period_id": period_id,
            "result": result,
            "timestamp_repairs": timestamp_repairs,
            "token_statistics": cumulative,
            "operation_token_usage": delta,
        }

    def checkpoint(self) -> dict[str, Any]:
        value = super().checkpoint()
        value["native_summary_count"] = len(
            self.memory.summary_retriever.get_all(
                with_vectors=False,
                with_payload=True,
            )
        )
        return value

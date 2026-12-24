from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .contracts import OnlineMemoryAdapter, TaskMemoryRecord
from .ledger import TaskLedger


class DualWriteStore:
    """Keep simulator continuity fixed while writing the tested native memory."""

    def __init__(
        self,
        *,
        transcript_store: Any,
        native_adapter: OnlineMemoryAdapter,
        ledger: TaskLedger,
        run_id: str,
        setting: str,
        memory_system: str,
        persona_id: str,
        task_metadata: dict[str, dict[str, Any]],
        receipt_path: Path,
        maintenance_path: Path | None = None,
    ) -> None:
        if native_adapter.memory_system != memory_system:
            raise ValueError("native adapter memory system differs from bridge")
        if native_adapter.persona_id != persona_id:
            raise ValueError("native adapter persona differs from bridge")
        self.transcript_store = transcript_store
        self.native_adapter = native_adapter
        self.ledger = ledger
        self.run_id = run_id
        self.setting = setting
        self.memory_system = memory_system
        self.persona_id = persona_id
        self.task_metadata = task_metadata
        self.receipt_path = receipt_path.resolve()
        self.maintenance_path = (
            maintenance_path.resolve()
            if maintenance_path is not None
            else self.receipt_path.with_name("native_update_events.jsonl")
        )
        self._maintained_task_ids = self._load_maintained_task_ids()

    def _load_maintained_task_ids(self) -> set[str]:
        if not self.maintenance_path.is_file():
            return set()
        values = set()
        for line in self.maintenance_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("performed") is True:
                values.add(str(row.get("task_id") or ""))
        return values

    def _run_periodic_update(self, *, task_id: str, metadata: dict[str, Any]) -> None:
        if metadata.get("period_end") is not True or task_id in self._maintained_task_ids:
            return
        # Only recorded successful maintenance is deduplicated. A backend may
        # partially update before raising, so retries are not exactly-once.
        event = self.native_adapter.periodic_update(
            int(metadata["task_index"]),
            str(metadata["period_id"]),
        )
        row = {
            "schema_version": "personsim_native_maintenance_v1",
            "run_id": self.run_id,
            "setting": self.setting,
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            "task_id": task_id,
            "performed": True,
            "event": event,
        }
        self.maintenance_path.parent.mkdir(parents=True, exist_ok=True)
        with self.maintenance_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        self._maintained_task_ids.add(task_id)

    def write(
        self,
        records: list[dict[str, Any]],
        *,
        vectors: list[list[float] | None] | None = None,
    ) -> list[list[float]]:
        if not records:
            return self.transcript_store.write(records, vectors=vectors)
        identities: list[tuple[str, dict[str, Any]]] = []
        for value in records:
            task_key = value.get("task_key") or {}
            persona_id = str(task_key.get("persona_id") or "")
            task_id = str(task_key.get("task_id") or value.get("task_id") or "")
            if persona_id != self.persona_id:
                raise ValueError("runtime memory record belongs to another persona")
            metadata = self.task_metadata.get(task_id)
            if metadata is None:
                raise ValueError(f"task metadata is missing for {task_id}")
            identities.append((task_id, metadata))

        if len(records) != 1:
            if vectors is None:
                raise ValueError(
                    "native task bridge accepts multi-record writes only for resume"
                )
            incomplete = [
                task_id
                for task_id, _ in identities
                if task_id not in self.ledger.completed_task_ids
            ]
            if incomplete:
                raise ValueError(
                    "resume transcript contains tasks absent from native ledger: "
                    + ", ".join(incomplete)
                )
            embedded = self.transcript_store.write(records, vectors=vectors)
            for task_id, metadata in identities:
                self._run_periodic_update(task_id=task_id, metadata=metadata)
            return embedded

        value = records[0]
        task_id, metadata = identities[0]
        record = TaskMemoryRecord(
            run_id=self.run_id,
            setting=self.setting,
            memory_system=self.memory_system,
            persona_id=self.persona_id,
            task_id=task_id,
            task_index=int(value.get("task_index") or 0),
            period_id=str(metadata.get("period_id") or ""),
            source_turns=tuple(dict(turn) for turn in value.get("source_turns") or []),
            interaction_success=value.get("interaction_success") is True,
        )
        embedded = self.transcript_store.write(records, vectors=vectors)
        if task_id in self.ledger.completed_task_ids:
            # Crash recovery: the native write and ledger append succeeded but
            # the runtime transcript was not persisted.  The ledger is
            # authoritative; writing the transcript here completes the replay
            # without issuing a second native write.  A duplicate transcript
            # record is still detectable through the caller's resume logic.
            # Maintenance may have failed after the ledger was committed, even
            # when this replay has no saved transcript vectors.
            self._run_periodic_update(task_id=task_id, metadata=metadata)
            return embedded

        receipt = self.native_adapter.write_task(record)
        if receipt.task_id != task_id:
            raise ValueError("native write receipt task identity differs from its input")
        self.ledger.append(record)
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_row = {
            "schema_version": "personsim_native_write_receipt_v1",
            "run_id": self.run_id,
            "setting": self.setting,
            "memory_system": self.memory_system,
            "persona_id": self.persona_id,
            **asdict(receipt),
        }
        coverage = getattr(self.native_adapter, "last_coverage_repair", None)
        if coverage is not None:
            receipt_row["coverage_repair"] = dict(coverage)
        with self.receipt_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(receipt_row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        self._run_periodic_update(task_id=task_id, metadata=metadata)
        return embedded

    def retrieve(self, query: str, memory_count_limit: int) -> list[dict[str, Any]]:
        return self.transcript_store.retrieve(query, memory_count_limit)

    @property
    def last_retrieval_audit(self) -> dict[str, Any]:
        """Expose the transcript store's audit to the aggregate runner.

        NativeLifelineRunner inherits the aggregate runner's retrieval-failure
        handling, which reads this property.  Without the proxy, a
        recent-only transcript is indistinguishable from a valid context and
        the runner keeps raising the old two-record error on every retry.
        """
        return getattr(self.transcript_store, "last_retrieval_audit", {})

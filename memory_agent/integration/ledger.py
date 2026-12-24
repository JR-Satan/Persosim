from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .contracts import TaskMemoryRecord


class TaskLedger:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self._records: dict[str, TaskMemoryRecord] = {}
        if self.path.exists():
            for line_number, line in enumerate(
                self.path.read_text(encoding="utf-8").splitlines(),
                1,
            ):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    value["source_turns"] = tuple(value["source_turns"])
                    record = TaskMemoryRecord(**value)
                except Exception as exc:
                    raise ValueError(
                        f"invalid task ledger record at line {line_number}: {exc}"
                    ) from exc
                if record.task_id in self._records:
                    raise ValueError(f"duplicate task ledger record: {record.task_id}")
                self._records[record.task_id] = record

    @property
    def completed_task_ids(self) -> tuple[str, ...]:
        return tuple(
            record.task_id
            for record in sorted(
                self._records.values(),
                key=lambda item: (item.task_index, item.task_id),
            )
        )

    def get(self, task_id: str) -> TaskMemoryRecord:
        try:
            return self._records[task_id]
        except KeyError as exc:
            raise KeyError(f"task is absent from the memory ledger: {task_id}") from exc

    def append(self, record: TaskMemoryRecord) -> None:
        if record.task_id in self._records:
            raise ValueError(f"duplicate task ledger record: {record.task_id}")
        if self._records:
            last = max(self._records.values(), key=lambda item: item.task_index)
            if record.task_index <= last.task_index:
                raise ValueError("task ledger writes must be strictly chronological")
            if (
                record.run_id != last.run_id
                or record.setting != last.setting
                or record.memory_system != last.memory_system
                or record.persona_id != last.persona_id
            ):
                raise ValueError("task ledger identity changed within one store")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        self._records[record.task_id] = record


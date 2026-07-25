"""Dependency-free LightMem-style flat semantic memory adapter.

This is a reproducible public implementation, not a copy of the upstream
LightMem project.  It indexes one compressed task record per write and ranks
flat records semantically.  The shared runner applies the visible-token cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..memory import Embedder, MemoryCandidate, MemoryWrite, cosine, render_turns


@dataclass
class LightMemAdapter:
    persona_id: str
    embedder: Embedder
    system_name: str = "lightmem"
    _records: list[tuple[MemoryWrite, str, list[float]]] = field(default_factory=list)

    def write_task(self, write: MemoryWrite) -> None:
        if write.persona_id != self.persona_id:
            raise ValueError("LightMem adapter cannot write another persona")
        text = render_turns(write.turns)
        vectors = self.embedder.embed([text])
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("embedder returned an invalid LightMem write vector")
        # The public adapter's compression is deterministic: preserve the last
        # user/assistant exchange when a transcript is longer than two turns.
        turns = write.turns[-2:] if len(write.turns) > 2 else write.turns
        self._records.append((write, render_turns(turns), vectors[0]))

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        if limit < 1 or not self._records:
            return []
        vectors = self.embedder.embed([query])
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("embedder returned an invalid LightMem query vector")
        ranked = sorted(
            ((cosine(vectors[0], vector), index, write, text) for index, (write, text, vector) in enumerate(self._records)),
            key=lambda row: (row[0], row[1]), reverse=True,
        )[:limit]
        return [MemoryCandidate(
            memory_id=f"{write.task_id}:lightmem", source_task_id=write.task_id,
            source_user_id=self.persona_id, text=text, score=round(score, 6),
            retrieval_kind="flat_semantic",
        ) for score, _, write, text in ranked]

    def close(self) -> None:
        return None

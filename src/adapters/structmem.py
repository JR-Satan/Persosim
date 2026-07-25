"""Dependency-free StructMem-style topical summary adapter.

The implementation groups semantically related task transcripts into topics.
Retrieval returns a provenance-preserving deterministic topic summary rather
than copying any upstream StructMem source code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..memory import Embedder, MemoryCandidate, MemoryWrite, cosine, render_turns


@dataclass
class _Topic:
    topic_id: int
    writes: list[MemoryWrite]
    texts: list[str]
    centroid: list[float]


@dataclass
class StructMemAdapter:
    persona_id: str
    embedder: Embedder
    topic_similarity_threshold: float = 0.55
    system_name: str = "structmem"
    _topics: list[_Topic] = field(default_factory=list)

    def write_task(self, write: MemoryWrite) -> None:
        if write.persona_id != self.persona_id:
            raise ValueError("StructMem adapter cannot write another persona")
        text = render_turns(write.turns)
        vectors = self.embedder.embed([text])
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("embedder returned an invalid StructMem write vector")
        vector = vectors[0]
        matching = max(self._topics, key=lambda topic: cosine(vector, topic.centroid), default=None)
        if matching is None or cosine(vector, matching.centroid) < self.topic_similarity_threshold:
            self._topics.append(_Topic(len(self._topics) + 1, [write], [text], list(vector)))
            return
        count = len(matching.writes)
        matching.writes.append(write)
        matching.texts.append(text)
        matching.centroid = [(old * count + new) / (count + 1) for old, new in zip(matching.centroid, vector)]

    @staticmethod
    def _summary(topic: _Topic) -> str:
        # Bound native representation size before the common visible-budget cap.
        rows = [f"{write.task_id}: {text}" for write, text in zip(topic.writes[-3:], topic.texts[-3:])]
        return "Topic summary\n" + "\n".join(rows)

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        if limit < 1 or not self._topics:
            return []
        vectors = self.embedder.embed([query])
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("embedder returned an invalid StructMem query vector")
        ranked = sorted(
            ((cosine(vectors[0], topic.centroid), topic) for topic in self._topics),
            key=lambda row: (row[0], row[1].topic_id), reverse=True,
        )[:limit]
        return [MemoryCandidate(
            memory_id=f"topic:{topic.topic_id}", source_task_id=topic.writes[-1].task_id,
            source_user_id=self.persona_id, text=self._summary(topic), score=round(score, 6),
            retrieval_kind="topic_summary",
            source_task_ids=tuple(write.task_id for write in topic.writes),
        ) for score, topic in ranked]

    def close(self) -> None:
        return None

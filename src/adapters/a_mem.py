"""Dependency-free A-Mem-style associative memory adapter.

Each task becomes a note with lexical links to related prior notes.  Retrieval
combines semantic similarity, lexical overlap, and graph connectivity.  This
public adapter is intentionally self-contained and does not vendor A-Mem.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..memory import Embedder, MemoryCandidate, MemoryWrite, cosine, render_turns


def _terms(text: str) -> set[str]:
    return {value.lower() for value in re.findall(r"[A-Za-z0-9]{3,}", text)}


@dataclass
class _Note:
    write: MemoryWrite
    text: str
    vector: list[float]
    terms: set[str]
    links: set[str]
    retrieval_count: int = 0


@dataclass
class AMemAdapter:
    persona_id: str
    embedder: Embedder
    evolution_interval: int = 10
    system_name: str = "a_mem"
    _notes: list[_Note] = field(default_factory=list)

    def write_task(self, write: MemoryWrite) -> None:
        if write.persona_id != self.persona_id:
            raise ValueError("A-Mem adapter cannot write another persona")
        text = render_turns(write.turns)
        vectors = self.embedder.embed([text])
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("embedder returned an invalid A-Mem write vector")
        terms = _terms(text)
        links = {note.write.task_id for note in self._notes if terms & note.terms}
        note = _Note(write, text, vectors[0], terms, links)
        self._notes.append(note)
        if len(self._notes) % self.evolution_interval == 0:
            # Deterministic evolution: add the strongest semantic predecessor
            # to the graph; no hidden model call or additional context is used.
            predecessor = max(self._notes[:-1], key=lambda item: cosine(note.vector, item.vector), default=None)
            if predecessor is not None:
                note.links.add(predecessor.write.task_id)

    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]:
        if limit < 1 or not self._notes:
            return []
        vectors = self.embedder.embed([query])
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("embedder returned an invalid A-Mem query vector")
        query_terms = _terms(query)
        ranks = []
        for index, note in enumerate(self._notes):
            semantic = cosine(vectors[0], note.vector)
            lexical = len(query_terms & note.terms) / max(1, len(query_terms))
            graph = len(note.links) / max(1, len(self._notes) - 1)
            ranks.append((0.75 * semantic + 0.2 * lexical + 0.05 * graph, index, note))
        ranked = sorted(ranks, key=lambda row: (row[0], row[1]), reverse=True)[:limit]
        candidates = []
        for score, _, note in ranked:
            note.retrieval_count += 1
            candidates.append(MemoryCandidate(
                memory_id=f"{note.write.task_id}:a_mem", source_task_id=note.write.task_id,
                source_user_id=self.persona_id, text=note.text, score=round(score, 6),
                retrieval_kind="associative_graph",
            ))
        return candidates

    def close(self) -> None:
        return None

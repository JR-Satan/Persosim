from __future__ import annotations

from collections.abc import Iterable, Sequence

from .contracts import MemoryCandidate


def _candidate_sort_key(
    candidate: MemoryCandidate,
    persona_order: dict[str, int],
) -> tuple[float, int, tuple[str, ...], str]:
    if candidate.ranking_score is None:
        raise ValueError("peer candidate ranking_score is required")
    return (
        -float(candidate.ranking_score),
        persona_order[candidate.source_user_id],
        candidate.source_task_ids,
        candidate.memory_id,
    )


def select_distinct_user_top_k(
    candidates: Iterable[MemoryCandidate],
    *,
    target_user_id: str,
    candidate_user_ids: Sequence[str],
    k: int,
) -> list[MemoryCandidate]:
    if not isinstance(k, int) or k < 1:
        raise ValueError("peer K must be a positive integer")
    ordered_users = tuple(candidate_user_ids)
    if len(set(ordered_users)) != len(ordered_users):
        raise ValueError("candidate_user_ids must not contain duplicates")
    if target_user_id in ordered_users:
        raise ValueError("target user cannot enter the peer candidate inventory")
    if k > len(ordered_users):
        raise ValueError("peer K exceeds the distinct candidate-user inventory")

    persona_order = {user_id: index for index, user_id in enumerate(ordered_users)}
    eligible = [
        candidate
        for candidate in candidates
        if candidate.source_user_id in persona_order
        and candidate.source_user_id != target_user_id
    ]

    best_by_user: dict[str, MemoryCandidate] = {}
    for candidate in sorted(eligible, key=lambda item: _candidate_sort_key(item, persona_order)):
        best_by_user.setdefault(candidate.source_user_id, candidate)

    return sorted(
        best_by_user.values(),
        key=lambda item: _candidate_sort_key(item, persona_order),
    )[:k]

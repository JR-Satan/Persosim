from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import FrozenPeerShard, MemoryCandidate
from .population import select_distinct_user_top_k


class PopulationPoolManager:
    def __init__(
        self,
        *,
        memory_system: str,
        shards: Mapping[str, FrozenPeerShard],
        eligible_task_ids_by_user: Mapping[str, frozenset[str]],
        eligibility_filter_id: str,
    ) -> None:
        if not memory_system.strip():
            raise ValueError("memory_system is required")
        if not shards:
            raise ValueError("population pool requires at least one user shard")
        self.memory_system = memory_system
        self.shards = dict(shards)
        self.eligible_task_ids_by_user = {
            str(persona_id): frozenset(str(task_id) for task_id in task_ids)
            for persona_id, task_ids in eligible_task_ids_by_user.items()
        }
        self.eligibility_filter_id = eligibility_filter_id
        self.audit: list[dict[str, Any]] = []
        if not self.eligibility_filter_id.strip():
            raise ValueError("population pool eligibility_filter_id is required")
        for persona_id, shard in self.shards.items():
            if shard.persona_id != persona_id:
                raise ValueError("population shard identity differs from its inventory key")
            if shard.memory_system != memory_system:
                raise ValueError("population shard belongs to another memory system")
            if persona_id not in self.eligible_task_ids_by_user:
                raise ValueError("population shard is missing qualified task eligibility")

    def retrieve_peers(
        self,
        *,
        query: str,
        target_user_id: str,
        candidate_user_ids: Sequence[str],
        k: int,
        excluded_task_id: str | None = None,
        per_user_scan_limit: int = 1000,
    ) -> list[MemoryCandidate]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("peer retrieval query must be non-empty")
        ordered_users = tuple(candidate_user_ids)
        missing = [user_id for user_id in ordered_users if user_id not in self.shards]
        if missing:
            raise ValueError("population pool is missing candidate users: " + ", ".join(missing))

        if per_user_scan_limit < 1:
            raise ValueError("per_user_scan_limit must be positive")
        candidates: list[MemoryCandidate] = []
        queried = []
        candidate_counts: dict[str, int] = {}
        qualified_counts: dict[str, int] = {}
        for source_user_id in ordered_users:
            if source_user_id == target_user_id:
                continue
            queried.append(source_user_id)
            rows = self.shards[source_user_id].retrieve(
                query,
                limit=per_user_scan_limit,
            )
            for row in rows:
                if row.memory_system != self.memory_system:
                    raise ValueError("peer retrieval returned a candidate from another memory system")
                if row.source_user_id != source_user_id:
                    raise ValueError("peer retrieval returned a candidate from another source user")
            candidate_counts[source_user_id] = len(rows)
            eligible = [
                row
                for row in rows
                if excluded_task_id is None
                or excluded_task_id not in row.source_task_ids
            ]
            qualified = [
                row
                for row in eligible
                if all(
                    task_id in self.eligible_task_ids_by_user[source_user_id]
                    for task_id in row.source_task_ids
                )
            ]
            qualified_counts[source_user_id] = len(qualified)
            # Preserve all qualified native candidates until the common global
            # ranking/distinct-user operation.  Pre-truncating to one candidate
            # per user here would hide the actual eligibility and ranking audit.
            candidates.extend(qualified)

        selected = select_distinct_user_top_k(
            candidates,
            target_user_id=target_user_id,
            candidate_user_ids=tuple(
                user_id for user_id in ordered_users if user_id != target_user_id
            ),
            k=k,
        )
        if len(selected) != k:
            raise ValueError(
                "qualified peer inventory cannot satisfy the requested distinct-user K"
            )
        self.audit.append(
            {
                "target_user_id": target_user_id,
                "excluded_task_id": excluded_task_id,
                "queried_source_users": queried,
                "candidate_counts_by_source_user": candidate_counts,
                "qualified_candidate_counts_by_source_user": qualified_counts,
                "eligibility_filter_id": self.eligibility_filter_id,
                "candidate_provenance_policy": "all_source_task_ids_evaluator_pass_true_v1",
                "selected_memory_ids": [item.memory_id for item in selected],
                "selected_source_users": [item.source_user_id for item in selected],
                "selected_source_task_ids": [list(item.source_task_ids) for item in selected],
            }
        )
        return selected

    def close(self) -> None:
        first_error: BaseException | None = None
        for shard in self.shards.values():
            try:
                shard.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

"""Coverage-preserving LightMem writes without changing the vendor source.

Normal LightMem extraction is unchanged.  Only a zero-memory completed task
triggers one vendor-supported extraction-prompt retry, then an auditable raw
observable-user-context fallback.  The running production adapter delegates here
only after the active ablation cell has finished.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

from integration.contracts import TaskMemoryRecord, WriteReceipt


LIGHTMEM_COVERAGE_EXTRACTION_PROMPT = """You are a Personal Information Extractor for longitudinal task memory.
Extract all user-specific state and requirements from each conversation, including concrete facts, exact numbers, dates, times, budgets, decisions, preferences, task constraints, and privacy/disclosure boundaries. A privacy rule or a task-state decision is itself a durable memory even when no demographic fact is present. Never return an empty data list for a substantive task conversation. If there is no stable personal preference, emit one standalone entry summarizing the current task state or constraint. Preserve exact values without inventing or replacing them. Process source_id values exactly as supplied.
Return strict JSON: {"data": [{"source_id": <integer>, "fact": "<complete standalone fact>"}]}."""


def _result_llm_calls(result: Any) -> int:
    if not isinstance(result, dict):
        return 0
    value = result.get("api_call_nums", 0)
    return int(value) if isinstance(value, (int, float)) else 0


def _fallback_text(record: TaskMemoryRecord) -> str:
    user_text = [
        str(turn.get("content") or "").strip()
        for turn in record.source_turns
        if turn.get("role") == "user" and str(turn.get("content") or "").strip()
    ]
    if not user_text:
        user_text = [
            str(turn.get("content") or "").strip()
            for turn in record.source_turns
            if str(turn.get("content") or "").strip()
        ]
    if not user_text:
        raise ValueError("coverage fallback requires non-empty observable task content")
    return "Observable user task context:\n" + "\n".join(user_text)


def _tagged_memory(text: str, tags: list[str]) -> str:
    # Same wire format as lightmem.memory.utils.tag_text, without importing the
    # vendor package in unit tests that use a fake adapter.
    encoded = json.dumps(tags, ensure_ascii=False, separators=(",", ":"))
    return f"[[BAM_TAGS:{encoded}]]\n{text}"


def _insert_transcript_fallback(
    adapter: Any, record: TaskMemoryRecord, runtime: Any
) -> None:
    """Insert one observable-user memory through LightMem's native offline update."""
    text = _fallback_text(record)
    timestamp = datetime(2026, 1, 1, 9, 0, 0) + timedelta(
        days=record.task_index - 1
    )
    tags = [
        "personsim",
        f"user:{record.persona_id}",
        f"task:{record.task_id}",
        f"success:{str(record.interaction_success).lower()}",
    ]
    topic_id = int(getattr(runtime, "GLOBAL_TOPIC_IDX", 0))
    runtime.GLOBAL_TOPIC_IDX = topic_id + 1
    entry = SimpleNamespace(
        id=None,
        time_stamp=timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        float_time_stamp=timestamp.timestamp(),
        weekday=timestamp.strftime("%a"),
        category="coverage_fallback",
        subcategory="",
        memory_class="",
        memory=_tagged_memory(text, tags),
        original_memory=text,
        compressed_memory="",
        topic_id=topic_id,
        topic_summary="",
        speaker_id=record.persona_id,
        speaker_name="Personsim User",
        hit_time=0,
        update_queue=[],
        consolidated=False,
        bam_tags=tags,
    )
    # The vendor only requires the MemoryEntry attribute surface, not the exact
    # class.  A fresh UUID is generated below to keep the fallback id stable for
    # the insert call and visible in the receipt diff.
    import uuid

    entry.id = str(uuid.uuid4())
    adapter.memory.offline_update([entry])


def write_lightmem_with_coverage(
    adapter: Any, record: TaskMemoryRecord
) -> WriteReceipt:
    """Write one task and prevent silent zero-memory successful writes."""
    adapter._validate_record(record)
    runtime = adapter._activate_runtime_state()
    before = adapter._point_ids(adapter.memory.embedding_retriever)
    llm_calls = 0
    repair_mode = "none"
    try:
        result = adapter.memory.add_memory(
            messages=adapter._messages(record),
            force_segment=True,
            force_extract=True,
            boundmem_tags=[
                "personsim",
                f"user:{record.persona_id}",
                f"task:{record.task_id}",
                f"success:{str(record.interaction_success).lower()}",
            ],
        )
        llm_calls += _result_llm_calls(result)
        after = adapter._point_ids(adapter.memory.embedding_retriever)
        if not after - before:
            repair_mode = "prompt"
            result = adapter.memory.add_memory(
                messages=adapter._messages(record),
                force_segment=True,
                force_extract=True,
                boundmem_tags=[
                    "personsim",
                    f"user:{record.persona_id}",
                    f"task:{record.task_id}",
                    f"success:{str(record.interaction_success).lower()}",
                ],
                METADATA_GENERATE_PROMPT=LIGHTMEM_COVERAGE_EXTRACTION_PROMPT,
            )
            llm_calls += _result_llm_calls(result)
            after = adapter._point_ids(adapter.memory.embedding_retriever)
        if not after - before:
            repair_mode = "transcript_fallback"
            _insert_transcript_fallback(adapter, record, runtime)
    finally:
        adapter._persist_runtime_state(runtime)
    after = adapter._point_ids(adapter.memory.embedding_retriever)
    new_ids = tuple(sorted(after - before))
    if not new_ids:
        raise RuntimeError(
            f"{record.task_id}: LightMem coverage repair still produced zero memories"
        )
    _, delta = adapter._capture_token_statistics()
    summary = delta.get("summary") if isinstance(delta, dict) else {}
    summary = summary if isinstance(summary, dict) else {}
    adapter.last_coverage_repair = {
        "mode": repair_mode,
        "attempted": repair_mode != "none",
        "prompt_attempted": repair_mode in {"prompt", "transcript_fallback"},
        "fallback_used": repair_mode == "transcript_fallback",
        "native_memory_count_after_repair": len(new_ids),
    }
    return WriteReceipt(
        task_id=record.task_id,
        native_memory_ids=new_ids,
        native_memory_count=len(new_ids),
        llm_calls=llm_calls,
        embedding_calls=int(summary.get("total_embedding_calls", 0) or 0),
        token_usage={
            "total_tokens": int(summary.get("total_llm_tokens", 0) or 0),
        },
    )

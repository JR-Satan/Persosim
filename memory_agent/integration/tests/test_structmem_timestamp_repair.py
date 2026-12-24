from __future__ import annotations

from types import SimpleNamespace

from integration.adapters.structmem_adapter import StructMemAdapter


class FakeRetriever:
    def __init__(self, entries):
        self.entries = entries
        self.updates = []

    def get_all(self, **kwargs):
        return self.entries

    def update(self, *, vector_id, payload):
        self.updates.append((vector_id, payload))


def test_structmem_repairs_null_timestamp_from_task_provenance() -> None:
    retriever = FakeRetriever([
        {
            "id": "entry-1",
            "payload": {
                "time_stamp": None,
                "float_time_stamp": None,
                "bam_tags": ["personsim", "user:pbg_012", "task:task_033"],
            },
        }
    ])
    adapter = StructMemAdapter.__new__(StructMemAdapter)
    adapter.memory = SimpleNamespace(embedding_retriever=retriever)

    assert adapter._repair_missing_timestamps() == 1
    _, payload = retriever.updates[0]
    assert payload["time_stamp"] == "2026-02-02 09:00:00"
    assert payload["weekday"] == "Mon"
    assert isinstance(payload["float_time_stamp"], float)


def test_structmem_leaves_valid_timestamp_untouched() -> None:
    retriever = FakeRetriever([
        {"id": "entry-1", "payload": {"time_stamp": "2026-01-01 09:00:00", "float_time_stamp": 1.0}}
    ])
    adapter = StructMemAdapter.__new__(StructMemAdapter)
    adapter.memory = SimpleNamespace(embedding_retriever=retriever)
    assert adapter._repair_missing_timestamps() == 0
    assert retriever.updates == []

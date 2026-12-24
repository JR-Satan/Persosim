"""Pure helpers for generated test inputs; never read an original release."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from examples.generate_synthetic_data import MANIFEST_NAME, MANIFEST_SCHEMA


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verified_manifest(directory: Path) -> dict[str, Any]:
    manifest = read_json(directory / MANIFEST_NAME)
    assert manifest["schema_version"] == MANIFEST_SCHEMA
    assert manifest["synthetic"] is True
    assert manifest["provenance"]["original_records_read"] is False
    for name, specification in manifest["files"].items():
        payload = (directory / name).read_bytes()
        assert len(payload) == specification["bytes"]
        assert hashlib.sha256(payload).hexdigest() == specification["sha256"]
    return manifest


def assert_task_contract(runtime: dict[str, Any], evaluation: dict[str, Any]) -> None:
    """Semantic assertions supplement, rather than relax, the strict loader."""
    assert set(runtime) == {"lifelines"}
    assert set(evaluation) == {"lifelines"}
    for visible, authority in zip(runtime["lifelines"], evaluation["lifelines"]):
        assert visible["persona_id"] == authority["persona_id"]
        facts = {fact["fact_id"]: fact for fact in authority["state_authority"]["facts"]}
        for index, (task, eval_task) in enumerate(zip(visible["tasks"], authority["tasks"]), 1):
            expected_key = {"persona_id": visible["persona_id"], "task_id": f"task_{index:03d}"}
            assert task["task_key"] == eval_task["task_key"] == expected_key
            assert task["task_index"] == eval_task["task_index"] == index
            covered = [need for check in eval_task["checks"] for need in check["need_ids"]]
            assert len(covered) == len(set(covered))
            assert set(covered) == {need["need_id"] for need in eval_task["need_exact"]}
            for fact_id in eval_task["memory"]["writers"]:
                assert facts[fact_id]["writer_task_id"] == expected_key["task_id"]
            for reference in eval_task["memory"]["memory_references"]:
                fact = facts[reference["fact_id"]]
                assert int(fact["effective_from"][-3:]) <= index
                until = fact["valid_until"]
                expected = "superseded" if until and index >= int(until[-3:]) else "current"
                assert reference["status_at_task"] == expected
                assert reference["valid"] is True
            assert eval_task["metric_eligibility"] == {"status": "eligible", "blockers": []}

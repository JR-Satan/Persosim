from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


IGNORED_NAMES = frozenset(
    {
        ".lock",
        ".pytest_cache",
        "__pycache__",
        "cache",
        "logs",
    }
)


def _is_canonical(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    return not any(part in IGNORED_NAMES for part in relative.parts)


def canonical_inventory(root: Path) -> list[dict[str, Any]]:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"native store directory does not exist: {root}")
    inventory = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file() or not _is_canonical(path, root):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        inventory.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": f"sha256:{digest}",
            }
        )
    if not inventory:
        raise ValueError("native store contains no canonical files")
    return inventory


def inventory_sha256(inventory: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        inventory,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _ignore_transient(_: str, names: list[str]) -> set[str]:
    return {name for name in names if name in IGNORED_NAMES}


def freeze_store(
    *,
    source_dir: Path,
    frozen_dir: Path,
    memory_system: str,
    persona_id: str,
    source_run_id: str,
    completed_task_count: int,
) -> dict[str, Any]:
    source_dir = source_dir.resolve()
    frozen_dir = frozen_dir.resolve()
    for value, name in (
        (memory_system, "memory_system"),
        (persona_id, "persona_id"),
        (source_run_id, "source_run_id"),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if not isinstance(completed_task_count, int) or completed_task_count < 1:
        raise ValueError("completed_task_count must be a positive integer")
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source store does not exist: {source_dir}")
    if frozen_dir.exists():
        raise FileExistsError(f"frozen store already exists: {frozen_dir}")

    frozen_dir.parent.mkdir(parents=True, exist_ok=True)
    native_store = frozen_dir / "native_store"
    shutil.copytree(source_dir, native_store, ignore=_ignore_transient)
    inventory = canonical_inventory(native_store)
    manifest = {
        "schema_version": "personsim_native_population_shard_v1",
        "memory_system": memory_system,
        "persona_id": persona_id,
        "source_setting": "lifelong",
        "source_run_id": source_run_id,
        "completed_task_count": completed_task_count,
        "frozen": True,
        "native_store": "native_store",
        "canonical_store_sha256": inventory_sha256(inventory),
        "canonical_files": inventory,
    }
    (frozen_dir / "shard_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_frozen_store(manifest_path: Path) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "personsim_native_population_shard_v1":
        raise ValueError("unsupported frozen shard manifest schema")
    if manifest.get("frozen") is not True:
        raise ValueError("population shard is not marked frozen")
    native_store = manifest_path.parent / str(manifest.get("native_store") or "")
    inventory = canonical_inventory(native_store)
    digest = inventory_sha256(inventory)
    if digest != manifest.get("canonical_store_sha256"):
        raise ValueError("frozen native store hash differs from its manifest")
    if inventory != manifest.get("canonical_files"):
        raise ValueError("frozen native store inventory differs from its manifest")
    return manifest


def write_population_manifest(
    *,
    pool_root: Path,
    memory_system: str,
    source_run_id: str,
    expected_user_ids: list[str] | tuple[str, ...],
    vendor_version: str,
    adapter_version: str,
    llm_model: str,
    embedding_model: str,
) -> dict[str, Any]:
    pool_root = pool_root.resolve()
    ordered_users = tuple(expected_user_ids)
    if not ordered_users or len(set(ordered_users)) != len(ordered_users):
        raise ValueError("expected_user_ids must be a non-empty unique sequence")
    shards = []
    for persona_id in ordered_users:
        manifest_path = pool_root / "users" / persona_id / "shard_manifest.json"
        shard = verify_frozen_store(manifest_path)
        if shard.get("memory_system") != memory_system:
            raise ValueError("population shard belongs to another memory system")
        if shard.get("persona_id") != persona_id:
            raise ValueError("population shard persona differs from inventory")
        if shard.get("source_run_id") != source_run_id:
            raise ValueError("population shard belongs to another Lifelong run")
        shards.append(
            {
                "persona_id": persona_id,
                "manifest": manifest_path.relative_to(pool_root).as_posix(),
                "completed_task_count": shard["completed_task_count"],
                "canonical_store_sha256": shard["canonical_store_sha256"],
            }
        )
    manifest = {
        "schema_version": "personsim_native_population_pool_v1",
        "memory_system": memory_system,
        "source_setting": "lifelong",
        "source_run_id": source_run_id,
        "vendor_version": vendor_version,
        "adapter_version": adapter_version,
        "llm_model": llm_model,
        "embedding_model": embedding_model,
        "frozen": True,
        "user_count": len(shards),
        "persona_count": len(shards),
        "tasks_per_persona": (
            shards[0]["completed_task_count"]
            if len({row["completed_task_count"] for row in shards}) == 1
            else None
        ),
        "users": shards,
    }
    manifest_path = pool_root / "population_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"population manifest already exists: {manifest_path}")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_population_manifest(manifest_path: Path) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "personsim_native_population_pool_v1":
        raise ValueError("unsupported population manifest schema")
    if manifest.get("frozen") is not True:
        raise ValueError("population pool is not marked frozen")
    for field in (
        "memory_system",
        "source_run_id",
        "vendor_version",
        "adapter_version",
        "llm_model",
        "embedding_model",
    ):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"population manifest is missing {field}")
    users = manifest.get("users")
    if not isinstance(users, list) or manifest.get("user_count") != len(users):
        raise ValueError("population manifest user inventory is invalid")
    if manifest.get("persona_count") != len(users):
        raise ValueError("population manifest persona_count is invalid")
    seen = set()
    for row in users:
        persona_id = str(row.get("persona_id") or "")
        if not persona_id or persona_id in seen:
            raise ValueError("population manifest contains invalid user identities")
        seen.add(persona_id)
        shard_path = manifest_path.parent / str(row.get("manifest") or "")
        shard = verify_frozen_store(shard_path)
        if shard.get("memory_system") != manifest.get("memory_system"):
            raise ValueError("population shard belongs to another memory system")
        if shard.get("source_run_id") != manifest.get("source_run_id"):
            raise ValueError("population shard belongs to another Lifelong run")
        if shard.get("persona_id") != persona_id:
            raise ValueError("population shard persona differs from pool manifest")
        if shard.get("canonical_store_sha256") != row.get("canonical_store_sha256"):
            raise ValueError("population shard hash differs from pool manifest")
    return manifest

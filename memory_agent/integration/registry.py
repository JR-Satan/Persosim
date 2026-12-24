from __future__ import annotations

from pathlib import Path
from typing import Any

from .adapters.a_mem_adapter import AMemAdapter
from .adapters.lightmem_adapter import LightMemAdapter
from .adapters.mem0_adapter import Mem0Adapter
from .adapters.structmem_adapter import StructMemAdapter


ADAPTERS = {
    "mem0": Mem0Adapter,
    "a_mem": AMemAdapter,
    "structmem": StructMemAdapter,
    "lightmem": LightMemAdapter,
}

ADAPTER_VERSION = "personsim-native-adapters-v1.1"
SYSTEM_RELEASES = {
    "mem0": {
        "vendor_version": "mem0ai==2.0.12",
        "llm_model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
    },
    "a_mem": {
        "vendor_version": "ceffb860f0712bbae97b184d440df62bc910ca8d",
        "llm_model": "gpt-4o-mini",
        "embedding_model": "all-MiniLM-L6-v2",
    },
    "structmem": {
        "vendor_version": "13a45e942d1b03517d863f78b0ab730f4547d6a1",
        "llm_model": "gpt-4o-mini",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    },
    "lightmem": {
        "vendor_version": "13a45e942d1b03517d863f78b0ab730f4547d6a1",
        "llm_model": "gpt-4o-mini",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    },
}


def create_adapter(
    memory_system: str,
    *,
    store_dir: Path,
    persona_id: str,
    run_id: str,
    setting: str,
    api_key: str,
    read_only: bool = False,
    **kwargs: Any,
):
    try:
        adapter_type = ADAPTERS[memory_system]
    except KeyError as exc:
        raise ValueError(f"unsupported memory system: {memory_system}") from exc
    return adapter_type(
        store_dir=store_dir,
        persona_id=persona_id,
        run_id=run_id,
        setting=setting,
        api_key=api_key,
        read_only=read_only,
        **kwargs,
    )

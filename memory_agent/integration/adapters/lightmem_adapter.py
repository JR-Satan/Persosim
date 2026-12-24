from __future__ import annotations

from ._lightmem_common import LightMemoryNativeAdapter


class LightMemAdapter(LightMemoryNativeAdapter):
    memory_system = "lightmem"
    extraction_mode = "flat"
    include_summary_store = False

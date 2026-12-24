"""Put the repository's two import roots on sys.path for native scripts.

``memory_agent/`` provides the ``integration`` package and ``src/`` provides
``personsim_eval``.  An editable install makes this unnecessary; it remains as
a fallback for running ``python memory_agent/integration/scripts/<name>.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path


MEMORY_AGENT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = MEMORY_AGENT_ROOT.parent
for _path in (MEMORY_AGENT_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

"""Make ``personsim_eval`` importable when a script runs from a source checkout.

``setup_runtime.py`` installs the package in editable mode, so this is only a
fallback for running ``python scripts/<name>.py`` with a bare interpreter.
"""

from __future__ import annotations

import sys
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

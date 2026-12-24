"""Single source of truth for repository locations.

Every script and the native memory-system integration resolve their inputs,
outputs, configuration, and caches through this module instead of computing
``Path(__file__).parents[N]`` locally.  Each location can be overridden with an
environment variable so a run can point at another data release or a shared
output volume without editing code.
"""

from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


# Released benchmark inputs (20-user and 100-user lifelines, evaluator files,
# and persona instances).
DATA_DIR = _env_path("PERSOSIM_DATA_DIR", REPO_ROOT / "data")

# Private, git-ignored API configuration (see configs/llm/api.example.md).
CONFIG_DIR = REPO_ROOT / "configs"
LLM_CONFIG_DIR = _env_path("PERSOSIM_LLM_CONFIG_DIR", CONFIG_DIR / "llm")
API_CONFIG_PATH = LLM_CONFIG_DIR / "api.local.md"
SCALING_CONFIG_DIR = CONFIG_DIR / "scaling"

# All run artifacts.  Lifelong and Scaling campaigns write beneath this root.
OUTPUT_ROOT = _env_path("PERSOSIM_OUTPUT_ROOT", REPO_ROOT / "outputs")

# Native memory systems (Mem0, A-Mem, StructMem, LightMem) and their shared
# integration layer.  Each system keeps its own virtual environment because
# their pinned dependencies conflict.
MEMORY_AGENT_ROOT = REPO_ROOT / "memory_agent"
NATIVE_OUTPUT_ROOT = _env_path("PERSOSIM_NATIVE_OUTPUT_ROOT", OUTPUT_ROOT / "native")

# Resource caches are external by default. Explicit PersoSim settings win over
# tiktoken's two legacy variables, consistently in setup and exact counting.
CACHE_ROOT = _env_path("XDG_CACHE_HOME", Path.home() / ".cache") / "persosim"
TOKENIZER_CACHE_DIR = _env_path(
    "PERSOSIM_TOKENIZER_CACHE",
    _env_path("TIKTOKEN_CACHE_DIR", _env_path("DATA_GYM_CACHE_DIR", CACHE_ROOT / "tokenizer")),
)
MODEL_CACHE_DIR = _env_path("PERSOSIM_MODEL_CACHE", CACHE_ROOT / "models")

NATIVE_SYSTEMS = ("mem0", "a_mem", "structmem", "lightmem")


def native_venv_python(system: str) -> Path:
    """Interpreter for one native memory system's isolated environment."""
    if system not in NATIVE_SYSTEMS:
        raise ValueError(f"unknown native memory system: {system}")
    relative = Path("Scripts") / "python.exe" if os.name == "nt" else Path("bin") / "python"
    return MEMORY_AGENT_ROOT / system / ".venv" / relative


def configure_tokenizer_cache() -> Path:
    """Select the exact-counter cache without creating or downloading anything.

    Precedence is PERSOSIM_TOKENIZER_CACHE, TIKTOKEN_CACHE_DIR,
    DATA_GYM_CACHE_DIR, then the external home cache. Empty settings are ignored.
    """
    selected = _env_path(
        "PERSOSIM_TOKENIZER_CACHE",
        _env_path("TIKTOKEN_CACHE_DIR", _env_path("DATA_GYM_CACHE_DIR", CACHE_ROOT / "tokenizer")),
    )
    os.environ["TIKTOKEN_CACHE_DIR"] = str(selected)
    return selected

"""Exact o200k_base tokenization from a verified LOCAL public resource.

Runtime token counting never provisions resources or invokes tiktoken's remote
loader. Prepare the table separately (setup_runtime.py), then point the cache
environment variables at it. The constructor matches tiktoken's public
``o200k_base`` definition; see its MIT-licensed openai_public.py implementation
and the notice in licenses/tiktoken-LICENSE.txt.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Any

from .paths import configure_tokenizer_cache

TOKENIZER_RESOURCE_URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
TOKENIZER_RESOURCE_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
TOKENIZER_CACHE_KEY = "fb374d419588a4632f3f557e76b4b70aebbca790"

# llmlingua.PromptCompressor resolves gpt-3.5-turbo through tiktoken, which
# implicitly requires this second public table in StructMem/LightMem natives.
CL100K_TOKENIZER_RESOURCE_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
CL100K_TOKENIZER_RESOURCE_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
CL100K_TOKENIZER_CACHE_KEY = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
CL100K_TOKENIZER_RESOURCE_BYTES = 1681126

# Kept explicit rather than calling a factory that can download its table.
# Source: https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py
_PATTERN = "|".join([
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"\p{N}{1,3}",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"\s*[\r\n]+",
    r"\s+(?!\S)",
    r"\s+",
])
_SPECIAL_TOKENS = {"<|endoftext|>": 199999, "<|endofprompt|>": 200018}


def tokenizer_resource_path() -> Path:
    """Resolve the same external cache used by setup and native integrations."""
    return configure_tokenizer_cache() / TOKENIZER_CACHE_KEY


def cl100k_tokenizer_resource_path() -> Path:
    """Resolve the native compressor's public table without creating its cache."""
    return configure_tokenizer_cache() / CL100K_TOKENIZER_CACHE_KEY


@lru_cache(maxsize=8)
def _encoding_for_resource(resource_name: str) -> Any:
    resource = Path(resource_name)
    if not resource.is_file():
        raise FileNotFoundError(
            "The exact o200k_base tokenizer table is missing. Prepare it separately "
            "or set TIKTOKEN_CACHE_DIR to a prepared external cache; runtime does not download it."
        )
    raw = resource.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_RESOURCE_SHA256:
        raise ValueError("The local o200k_base tokenizer table failed its SHA-256 check.")
    try:
        import tiktoken
    except ImportError as error:
        raise RuntimeError("Install the tiktoken runtime dependency before token-budget checks.") from error
    ranks = {
        base64.b64decode(token, validate=True): int(rank)
        for line in raw.splitlines() if line
        for token, rank in [line.split()]
    }
    return tiktoken.Encoding(
        name="o200k_base", pat_str=_PATTERN,
        mergeable_ranks=ranks, special_tokens=dict(_SPECIAL_TOKENS),
    )


def get_exact_encoding() -> Any:
    """Return a cached exact encoding, or fail without approximation/networking."""
    return _encoding_for_resource(str(tokenizer_resource_path().resolve()))

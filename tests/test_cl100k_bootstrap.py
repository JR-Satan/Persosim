from __future__ import annotations

from pathlib import Path
import shutil
import sys

import pytest

from personsim_eval.exact_tokenizer import (
    CL100K_TOKENIZER_CACHE_KEY,
    TOKENIZER_CACHE_KEY,
    cl100k_tokenizer_resource_path,
    tokenizer_resource_path,
)
import setup_runtime as setup


def _forbid_downloads(monkeypatch) -> None:
    monkeypatch.setattr(
        setup.urllib.request, "urlopen",
        lambda *_args, **_kwargs: pytest.fail("local preparation/checks must not download"),
    )


def test_explicit_preparation_populates_cold_cache_with_both_public_tables(
    tmp_path: Path, monkeypatch,
) -> None:
    o200k_source = tokenizer_resource_path()
    cl100k_source = cl100k_tokenizer_resource_path()
    cache = tmp_path / "cold-tokenizer-cache"
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(cache))
    _forbid_downloads(monkeypatch)

    assert setup.main([
        "--prepare-tokenizer", "--skip-check",
        "--tokenizer-file", str(o200k_source),
        "--cl100k-tokenizer-file", str(cl100k_source),
    ]) == 0

    assert {path.name for path in cache.iterdir()} == {
        TOKENIZER_CACHE_KEY, CL100K_TOKENIZER_CACHE_KEY,
    }
    assert (cache / TOKENIZER_CACHE_KEY).read_bytes() == o200k_source.read_bytes()
    assert (cache / CL100K_TOKENIZER_CACHE_KEY).read_bytes() == cl100k_source.read_bytes()
    assert setup.verify_tokenizer() == cache
    assert setup.verify_cl100k_tokenizer() == cache


@pytest.mark.parametrize("invalid", ["o200k", "cl100k"])
def test_hash_mismatch_is_rejected_before_cold_cache_creation(
    invalid: str, tmp_path: Path, monkeypatch,
) -> None:
    o200k_source = tokenizer_resource_path()
    cl100k_source = cl100k_tokenizer_resource_path()
    bad_source = tmp_path / "invalid-public-table"
    bad_source.write_bytes(b"artificial invalid tokenizer stand-in")
    if invalid == "o200k":
        o200k_source = bad_source
    else:
        cl100k_source = bad_source
    cache = tmp_path / "must-not-be-created"
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(cache))
    _forbid_downloads(monkeypatch)

    with pytest.raises(ValueError, match="mismatch"):
        setup.prepare_tokenizer(o200k_source, cl100k_source)
    assert not cache.exists()


def test_core_verifier_needs_only_o200k_and_missing_cl100k_is_read_only(
    tmp_path: Path, monkeypatch,
) -> None:
    o200k_source = tokenizer_resource_path()
    cache = tmp_path / "core-only-cache"
    cache.mkdir()
    shutil.copyfile(o200k_source, cache / TOKENIZER_CACHE_KEY)
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(cache))
    _forbid_downloads(monkeypatch)
    before = {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in cache.iterdir()}

    assert setup.verify_tokenizer() == cache
    with pytest.raises(FileNotFoundError):
        setup.verify_cl100k_tokenizer()
    assert {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in cache.iterdir()} == before


@pytest.mark.parametrize("system,native_required", [
    ("mem0", False),
    ("a_mem", False),
    ("structmem", True),
    ("lightmem", True),
])
def test_check_only_requires_cl100k_only_for_compressor_natives(
    system: str, native_required: bool, synthetic_data_dir: Path,
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    o200k_source = tokenizer_resource_path()
    cache = tmp_path / "read-only-cache"
    cache.mkdir()
    shutil.copyfile(o200k_source, cache / TOKENIZER_CACHE_KEY)
    monkeypatch.setenv("PERSOSIM_TOKENIZER_CACHE", str(cache))
    monkeypatch.setattr(setup, "validate_native_python", lambda *_args: None)
    monkeypatch.setattr(setup, "install_core", lambda **_kwargs: Path(sys.executable))
    monkeypatch.setattr(setup, "install_native", lambda *_args, **_kwargs: Path(sys.executable))
    monkeypatch.setattr(setup, "verify_packages", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(setup, "verify_native_models", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(setup, "offline_check", lambda *_args, **_kwargs: None)
    for name in ("prepare_tokenizer", "prefetch_native_models", "_run", "_capture"):
        monkeypatch.setattr(
            setup, name,
            lambda *_args, **_kwargs: pytest.fail("missing cl100k must fail before preparation/loading"),
        )
    _forbid_downloads(monkeypatch)
    before = {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in cache.iterdir()}

    result = setup.main([
        "--check-only", "--inputs", str(synthetic_data_dir), "--native", system,
    ])

    assert result == (1 if native_required else 0)
    if native_required:
        assert "tokenizer resource" in capsys.readouterr().err
    assert {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in cache.iterdir()} == before


def test_native_interpreter_resolves_gpt35_to_cl100k_with_network_disabled() -> None:
    cache = cl100k_tokenizer_resource_path().parent
    before = {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in cache.iterdir()}

    assert setup.verify_cl100k_tokenizer(Path(sys.executable)) == cache

    assert {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in cache.iterdir()} == before

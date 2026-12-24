"""Fixed public model snapshots, shared by preparation and native consumers."""
from __future__ import annotations

import json
from pathlib import Path
import re

from .paths import MODEL_CACHE_DIR, REPO_ROOT

MODEL_SPEC_PATH = REPO_ROOT / "requirements" / "model-resources.json"
MODEL_ALIASES = {"all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2"}


def model_spec(model_name: str) -> dict:
    manifest = json.loads(MODEL_SPEC_PATH.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "persosim_public_models_v1":
        raise ValueError("Unsupported public-model specification")
    canonical = MODEL_ALIASES.get(model_name, model_name)
    models = manifest.get("models")
    spec = models.get(canonical) if isinstance(models, dict) else None
    if not isinstance(spec, dict) or re.fullmatch(r"[0-9a-f]{40}", str(spec.get("revision", ""))) is None:
        raise ValueError("The model has no fixed public revision in the source specification")
    for field in ("required_files", "weight_alternatives"):
        names = spec.get(field)
        if not isinstance(names, list) or not names or any(
            not isinstance(name, str) or not name or Path(name).is_absolute()
            or ".." in Path(name).parts or Path(name).as_posix() != name for name in names
        ):
            raise ValueError("The model has an invalid required-file specification")
    if spec.get("license") != "Apache-2.0":
        raise ValueError("The fixed public-model license does not match the reviewed specification")
    return {**spec, "model_name": canonical}


def pinned_model_path(model_name: str, cache_dir: Path | None = None) -> Path:
    """Resolve a specific local snapshot, never a mutable refs/main alias."""
    spec = model_spec(model_name)
    cache = Path(cache_dir or MODEL_CACHE_DIR).expanduser().resolve()
    path = cache / "huggingface" / "hub" / ("models--" + spec["model_name"].replace("/", "--"))
    path = path / "snapshots" / spec["revision"]
    if not path.is_dir():
        raise FileNotFoundError("The fixed local public-model snapshot is missing; prepare resources explicitly")
    if path.resolve() != path:
        raise ValueError("The public-model snapshot must occupy its fixed model and revision directory")
    return path

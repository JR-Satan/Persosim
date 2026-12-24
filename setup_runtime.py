"""Explicit preparation and read-only verification of a clean PersoSim checkout.

Examples (run from any working directory):
    python setup_runtime.py --install-core --skip-check
    python setup_runtime.py --prepare-tokenizer --tokenizer-file /external/o200k_base.tiktoken --cl100k-tokenizer-file /external/cl100k_base.tiktoken
    python setup_runtime.py --check-only --inputs /external/synthetic-inputs
    python setup_runtime.py --native all --install-native --native-python python3.11 --skip-check
    python setup_runtime.py --native all --prepare-models --skip-check

With no preparation flags, this is a read-only check. --check-only never runs
pip, downloads resources, creates caches, or runs artifact-producing tests.
Installation needs no benchmark data. Inputs and their manifest are verified
in place, never copied into source/data. Linux/Python 3.11 is the supported
native preparation profile; core supports Python 3.10 and later. Native venvs
remain separate because their pinned dependencies conflict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import venv


ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from personsim_eval.paths import (  # noqa: E402
    DATA_DIR, MEMORY_AGENT_ROOT, MODEL_CACHE_DIR, NATIVE_SYSTEMS,
    configure_tokenizer_cache,
)
from personsim_eval.exact_tokenizer import (  # noqa: E402
    CL100K_TOKENIZER_CACHE_KEY, CL100K_TOKENIZER_RESOURCE_BYTES,
    CL100K_TOKENIZER_RESOURCE_SHA256, CL100K_TOKENIZER_RESOURCE_URL,
    TOKENIZER_CACHE_KEY, TOKENIZER_RESOURCE_SHA256, TOKENIZER_RESOURCE_URL,
    cl100k_tokenizer_resource_path, tokenizer_resource_path,
)
from personsim_eval.safe_diagnostics import safe_error_message
from personsim_eval.model_resources import model_spec, pinned_model_path  # noqa: E402

CORE_VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements"
MEMORY_AGENT = MEMORY_AGENT_ROOT
TOKENIZER_CACHE = configure_tokenizer_cache()
MODEL_CACHE = MODEL_CACHE_DIR
TOKENIZER_URL = TOKENIZER_RESOURCE_URL
TOKENIZER_SPEC = {"bytes": 3613922, "sha256": TOKENIZER_RESOURCE_SHA256}
CL100K_TOKENIZER_URL = CL100K_TOKENIZER_RESOURCE_URL
CL100K_TOKENIZER_SPEC = {
    "bytes": CL100K_TOKENIZER_RESOURCE_BYTES,
    "sha256": CL100K_TOKENIZER_RESOURCE_SHA256,
}
CL100K_NATIVE_SYSTEMS = frozenset({"structmem", "lightmem"})
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
TORCH_VERSION = "2.5.1"
NATIVE_MODEL_MANIFEST = "persosim-native-model-resources.json"
NATIVE_MODEL_MANIFEST_SCHEMA = "persosim_native_model_inventory_v1"
NATIVE_HF_MODELS = {
    "a_mem": ("sentence-transformers/all-MiniLM-L6-v2",),
    "structmem": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    ),
    "lightmem": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    ),
}


def _log(message: str) -> None:
    print(f"[setup] {message}", flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path: Path, spec: dict) -> None:
    if not isinstance(spec, dict) or type(spec.get("bytes")) is not int or spec["bytes"] < 0:
        raise ValueError("manifest requires a non-negative byte count")
    if not isinstance(spec.get("sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]) is None:
        raise ValueError("manifest requires a lowercase SHA-256 digest")
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != spec["bytes"] or _sha256(path) != spec["sha256"]:
        raise ValueError("resource size or SHA-256 mismatch")


def _child(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("manifest file names must be relative and contained")
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root.resolve()) or candidate == root.resolve():
        raise ValueError("manifest file escapes its external resource directory")
    return candidate


def verify_inputs(
    source: Path | None = None, manifest_path: Path | None = None, *, full_release: bool = False,
) -> Path:
    """Read-only verification of bundled public or explicitly external inputs."""
    source = (source or DATA_DIR).expanduser().resolve()
    bundled_root = (ROOT / "data").resolve()
    bundled = source == bundled_root
    if bundled:
        bundled_manifest = bundled_root / "input-manifest.json"
        if manifest_path is not None and manifest_path.expanduser().resolve() != bundled_manifest:
            raise ValueError("bundled public inputs require their reviewed data/input-manifest.json")
        manifest_path = bundled_manifest
    elif source == ROOT or source.is_relative_to(ROOT):
        raise ValueError("custom inputs must be external; only the reviewed bundled data/ release is allowed in-source")
    if manifest_path is None:
        synthetic = source / "synthetic-manifest.json"
        manifest_path = synthetic if synthetic.is_file() else source / "input-manifest.json"
    manifest = json.loads(manifest_path.expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("input manifest requires a non-empty files mapping")
    required = {"20user_lifeline.json", "20user_eval.json", "persona_instances_5x20.jsonl"}
    if full_release:
        required.update({"100user_lifeline.json", "100user_eval.json"})
    if not required <= set(manifest["files"]):
        raise ValueError("input manifest does not contain the requested runtime/evaluator/persona release")
    if bundled and (
        manifest.get("license") != "MIT"
        or set(manifest["files"]) != required | {"100user_lifeline.json", "100user_eval.json"}
    ):
        raise ValueError("bundled public inputs require exactly the five reviewed MIT-licensed files")
    for name, spec in manifest["files"].items():
        _verify(_child(source, name), spec)
    _log(f"verified {len(manifest['files'])} {'bundled public' if bundled else 'external'} input files in place")
    return source


def verify_tokenizer() -> Path:
    """Check the exact adapter's resource, without mkdir or a hidden download."""
    target = tokenizer_resource_path()
    if target.name != TOKENIZER_CACHE_KEY:
        raise ValueError("tokenizer cache contract differs from the exact runtime")
    _verify(target, TOKENIZER_SPEC)
    _log("verified exact local o200k_base tokenizer resource")
    return target.parent


def verify_cl100k_tokenizer(python: str | Path | None = None) -> Path:
    """Verify llmlingua's table and, for selected natives, offline model lookup."""
    target = cl100k_tokenizer_resource_path()
    if target.name != CL100K_TOKENIZER_CACHE_KEY:
        raise ValueError("cl100k tokenizer cache contract differs from the native runtime")
    _verify(target, CL100K_TOKENIZER_SPEC)
    if python is not None:
        code = (
            "import os,socket,sys,urllib.request\n"
            "def offline(*args,**kwargs):\n"
            "    raise RuntimeError('network access is disabled during native tokenizer verification')\n"
            "socket.create_connection=offline\n"
            "socket.getaddrinfo=offline\n"
            "socket.socket.connect=offline\n"
            "socket.socket.connect_ex=offline\n"
            "urllib.request.urlopen=offline\n"
            "urllib.request.urlretrieve=offline\n"
            "import tiktoken\n"
            "encoding=tiktoken.encoding_for_model('gpt-3.5-turbo')\n"
            "if encoding.name!='cl100k_base':\n"
            "    raise RuntimeError('gpt-3.5-turbo did not resolve to cl100k_base')\n"
            "text='offline native tokenizer verification'\n"
            "if encoding.decode(encoding.encode(text))!=text:\n"
            "    raise RuntimeError('cl100k_base native encoding round trip failed')\n"
            "print('verified offline cl100k_base native model lookup')\n"
        )
        _capture([python, "-I", "-B", "-c", code], env=_env())
    _log("verified exact local cl100k_base tokenizer resource" +
         (" and offline native model lookup" if python is not None else ""))
    return target.parent


def _prepare_tokenizer_table(source: Path | None, *, target: Path, spec: dict,
                             url: str, public_name: str) -> None:
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="persosim-tokenizer.", dir=target.parent) as staging:
        pending = Path(staging) / target.name
        if source is not None:
            shutil.copyfile(source, pending)
        else:
            _log(f"explicitly downloading the public {public_name} table")
            with urllib.request.urlopen(url, timeout=60) as stream, pending.open("wb") as out:
                shutil.copyfileobj(stream, out)
        _verify(pending, spec)
        pending.replace(target)


def prepare_tokenizer(source: Path | None = None, cl100k_source: Path | None = None) -> Path:
    """Explicitly provision both public tables; never called by --check-only."""
    if source is not None:
        source = source.expanduser().resolve()
        _verify(source, TOKENIZER_SPEC)
    if cl100k_source is not None:
        cl100k_source = cl100k_source.expanduser().resolve()
        _verify(cl100k_source, CL100K_TOKENIZER_SPEC)
    _prepare_tokenizer_table(
        source, target=tokenizer_resource_path(), spec=TOKENIZER_SPEC,
        url=TOKENIZER_URL, public_name="o200k_base",
    )
    cache = verify_tokenizer()
    _prepare_tokenizer_table(
        cl100k_source, target=cl100k_tokenizer_resource_path(), spec=CL100K_TOKENIZER_SPEC,
        url=CL100K_TOKENIZER_URL, public_name="cl100k_base",
    )
    verify_cl100k_tokenizer()
    return cache


def _python(env_dir: Path) -> Path:
    return env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _env(data_dir: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "TIKTOKEN_CACHE_DIR": str(configure_tokenizer_cache()),
        "PERSOSIM_MODEL_CACHE": str(MODEL_CACHE),
        "HF_HOME": str(MODEL_CACHE / "huggingface"),
        "HF_HUB_CACHE": str(MODEL_CACHE / "huggingface" / "hub"),
        "SENTENCE_TRANSFORMERS_HOME": str(MODEL_CACHE / "huggingface" / "hub"),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "true",
    })
    if data_dir is not None:
        env["PERSOSIM_DATA_DIR"] = str(data_dir)
    return env


def _run(command: list[str | Path], *, env: dict[str, str] | None = None) -> None:
    subprocess.run([str(part) for part in command], cwd=ROOT, env=env, check=True,
                   capture_output=True, text=True)


def _capture(command: list[str | Path], *, env: dict[str, str] | None = None) -> str:
    return subprocess.run([str(part) for part in command], cwd=ROOT, env=env, check=True,
                          capture_output=True, text=True).stdout


def _version(python: str | Path) -> tuple[int, int]:
    code = "import json,sys; print(json.dumps(list(sys.version_info[:2])))"
    return tuple(json.loads(_capture([python, "-I", "-B", "-c", code])))


def validate_native_python(python: str | Path) -> None:
    if sys.platform != "linux":
        raise ValueError("the pinned native preparation profile requires Linux")
    if _version(python) != (3, 11):
        raise ValueError("the pinned native environments require Python 3.11; select --native-python python3.11")


def install_core(*, install: bool, env_dir: Path = CORE_VENV) -> Path:
    python = _python(env_dir)
    if python.is_file() and _version(python) < (3, 10):
        raise ValueError("core requires Python 3.10 or later")
    if install:
        if not python.is_file():
            _log("explicitly creating the core virtual environment")
            venv.EnvBuilder(with_pip=True).create(env_dir)
        _run([python, "-m", "pip", "install", "-q", "-r", REQUIREMENTS / "core-lock.txt", "-e", ROOT])
    if not python.is_file():
        raise FileNotFoundError("core environment missing; use --install-core or --core-venv")
    if _version(python) < (3, 10):
        raise ValueError("core requires Python 3.10 or later")
    return python


def _model_manifest(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or value.get("schema_version") != NATIVE_MODEL_MANIFEST_SCHEMA
            or not isinstance(value.get("models"), dict)):
        raise ValueError("native public-model inventory format is unsupported; prepare resources explicitly")
    return value


def _snapshot_inventory(name: str, snapshot: Path) -> dict[str, Path]:
    """Inventory a canonical snapshot; hub blob file links may stay inside the cache."""
    cache = MODEL_CACHE.expanduser().resolve()
    expected = pinned_model_path(name, cache)
    if snapshot != expected:
        raise ValueError("public-model download returned a different model or revision directory")
    files = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_symlink() and path.is_dir():
            raise ValueError("public-model snapshot directory links are unsupported")
        if path.is_dir():
            continue
        if not path.is_file() or not path.resolve().is_relative_to(cache):
            raise ValueError("public-model snapshot contains an invalid or escaping file")
        files[path.relative_to(cache).as_posix()] = path
    return files


def _verify_required_model_files(definition: dict, snapshot: Path) -> None:
    for required in definition["required_files"]:
        path = snapshot / required
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("native public-model required configuration/tokenizer file missing")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, (dict, list)) or not value:
            raise ValueError("native public-model configuration/tokenizer file is empty or invalid")
    if not any((snapshot / filename).is_file() and (snapshot / filename).stat().st_size
               for filename in definition["weight_alternatives"]):
        raise ValueError("native public-model weights missing")


def install_native(system: str, *, install: bool, base_python: str) -> Path:
    if system not in NATIVE_SYSTEMS:
        raise ValueError("unknown native memory system")
    env_dir = MEMORY_AGENT / system / ".venv"
    python = _python(env_dir)
    # Validate before venv creation, pip, tokenizer, or public-model preparation.
    if install:
        validate_native_python(base_python)
    elif not python.is_file():
        raise FileNotFoundError("native environment missing; explicitly prepare its separate venv")
    if python.is_file():
        validate_native_python(python)
    if not install:
        return python
    if not python.is_file():
        _run([base_python, "-m", "venv", env_dir])
    _run([python, "-m", "pip", "install", "-q", "--upgrade", "pip", "setuptools>=68", "wheel"])
    if system in {"a_mem", "structmem", "lightmem"}:
        _run([python, "-m", "pip", "install", "-q", "--index-url", TORCH_CPU_INDEX, f"torch=={TORCH_VERSION}"])
    if system == "a_mem":
        _run([python, "-m", "pip", "install", "-q", "-r", REQUIREMENTS / "a_mem-linux-lock.txt"])
        _run([python, "-m", "pip", "install", "-q", "--no-deps", "-e", MEMORY_AGENT / "a_mem" / "vendor" / "A-mem"])
    else:
        _run([python, "-m", "pip", "install", "-q", "-r", REQUIREMENTS / f"{system}.txt"])
    _run([python, "-m", "pip", "install", "-q", "-e", ROOT, "pytest>=8"])
    return python


def verify_packages(python: Path, *, system: str | None = None) -> None:
    expected: dict[str, str | None] = {"openai": None, "httpx": None, "tiktoken": None, "pytest": None}
    lock = (REQUIREMENTS / ("a_mem-linux-lock.txt" if system == "a_mem" else f"{system}.txt")
            if system else REQUIREMENTS / "core-lock.txt")
    for line in lock.read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)((?:(?:===|==|!=|~=|>=|<=|>|<)[^,\s;]+)(?:,(?:===|==|!=|~=|>=|<=|>|<)[^,\s;]+)*)", line)
        if match is None:
            raise ValueError("runtime requirement format is unsupported; use explicit package/version constraints")
        expected[match[1]] = match[2]
    if system in {"a_mem", "structmem", "lightmem"}:
        expected["torch"] = "==" + TORCH_VERSION
    code = (
        "import importlib.metadata as m,json,sys\nfrom packaging.specifiers import SpecifierSet\n"
        "issues=[]\n"
        "for name,want in json.loads(sys.argv[1]).items():\n"
        "    try: got=m.version(name)\n"
        "    except m.PackageNotFoundError: issues.append(name+':missing'); continue\n"
        "    if want and got not in SpecifierSet(want): issues.append(name+':version-mismatch')\n"
        "print(json.dumps(issues))\n"
    )
    issues = json.loads(_capture([python, "-I", "-B", "-c", code, json.dumps(expected)], env=_env()))
    if issues:
        raise ValueError("runtime package prerequisites missing or incompatible: " + ", ".join(issues))
    _log(f"verified {'core' if system is None else system} package prerequisites without importing models")


def prefetch_native_models(system: str, python: Path) -> None:
    """Explicit public-model download into the adapters' actual shared cache."""
    if system not in NATIVE_SYSTEMS:
        raise ValueError("unknown native memory system")
    models = NATIVE_HF_MODELS.get(system, ())
    if not models:
        return
    hub = MODEL_CACHE / "huggingface" / "hub"
    env = _env()
    env.update({"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"})
    specs = {name: model_spec(name) for name in models}
    code = (
        "import json,sys\nfrom huggingface_hub import snapshot_download\n"
        "specs=json.loads(sys.argv[2])\n"
        "print(json.dumps({name:snapshot_download(name,revision=spec['revision'],cache_dir=sys.argv[1],"
        "allow_patterns=['*.json','*.safetensors','*.bin','*.txt','*.model','README.md']) for name,spec in specs.items()}))\n"
    )
    snapshots = json.loads(_capture([python, "-I", "-B", "-c", code, hub, json.dumps(specs)], env=env))
    if not isinstance(snapshots, dict) or set(snapshots) != set(models):
        raise ValueError("public-model download returned a different model inventory")
    manifest_path = MODEL_CACHE / NATIVE_MODEL_MANIFEST
    manifest = {"schema_version": NATIVE_MODEL_MANIFEST_SCHEMA, "models": {}}
    if manifest_path.is_file():
        try:
            manifest = _model_manifest(manifest_path)
        except ValueError:
            # Explicit preparation can replace an obsolete/corrupt inventory.
            # Read-only verification rejects it without modifying anything.
            pass
    for name, snapshot_name in snapshots.items():
        if not isinstance(snapshot_name, str):
            raise ValueError("public-model download returned an invalid snapshot path")
        snapshot = Path(snapshot_name).resolve()
        inventory = _snapshot_inventory(name, snapshot)
        _verify_required_model_files(specs[name], snapshot)
        files = {relative: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                 for relative, path in inventory.items()}
        manifest["models"][name] = {"revision": specs[name]["revision"], "license": specs[name]["license"], "files": files}
    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="persosim-model-manifest.", dir=MODEL_CACHE) as staging:
        pending = Path(staging) / NATIVE_MODEL_MANIFEST
        pending.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        pending.replace(manifest_path)
    verify_native_models(system)


def verify_native_models(system: str, *, python: Path | None = None) -> None:
    """Verify fixed snapshot inventory/hashes; optionally exercise offline loading."""
    if system not in NATIVE_SYSTEMS:
        raise ValueError("unknown native memory system")
    models = NATIVE_HF_MODELS.get(system, ())
    if not models:
        return
    manifest = _model_manifest(MODEL_CACHE / NATIVE_MODEL_MANIFEST)
    snapshots = {}
    for name in models:
        definition = model_spec(name)
        spec = manifest.get("models", {}).get(name)
        if not isinstance(spec, dict) or not isinstance(spec.get("files"), dict) or not spec["files"]:
            raise ValueError("native public-model resources missing; use explicit --prepare-models")
        if spec.get("revision") != definition["revision"]:
            raise ValueError("native public-model revision mismatch")
        if spec.get("license") != definition["license"]:
            raise ValueError("native public-model license metadata mismatch")
        snapshot = pinned_model_path(name, MODEL_CACHE)
        inventory = _snapshot_inventory(name, snapshot)
        if set(spec["files"]) != set(inventory):
            raise ValueError("native public-model file inventory mismatch")
        for relative, file_spec in spec["files"].items():
            _verify(_child(MODEL_CACHE, relative), file_spec)
        _verify_required_model_files(definition, snapshot)
        snapshots[name] = str(snapshot)
    if python is not None:
        code = (
            "import json,sys\n"
            "for name,path in json.loads(sys.argv[1]).items():\n"
            "    if name.startswith('sentence-transformers/'):\n"
            "        from sentence_transformers import SentenceTransformer\n"
            "        model=SentenceTransformer(path,device='cpu',local_files_only=True)\n"
            "    else:\n"
            "        from transformers import AutoTokenizer,AutoModelForTokenClassification\n"
            "        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)\n"
            "        model=AutoModelForTokenClassification.from_pretrained(path,local_files_only=True)\n"
            "    del model\n"
            "print('fixed public models loaded locally')\n"
        )
        _capture([python, "-I", "-B", "-c", code, json.dumps(snapshots)], env=_env())
    _log(f"verified {system} fixed public-model cache in place")


def offline_check(python: Path, *, native: list[str], data_dir: Path, full_release: bool = False) -> None:
    """Read-only strict contract and full dependency-closure checks, no API config."""
    code = (
        "import json,sys\nfrom pathlib import Path\n"
        "sys.path.insert(0,sys.argv[1])\n"
        "from personsim_eval.aggregate_runtime import load_aggregate_runtime\n"
        "from personsim_eval.aggregate_runner import AggregateLifelineRunner,AggregateRunConfig\n"
        "from personsim_eval.exact_tokenizer import get_exact_encoding\n"
        "from personsim_eval.offline import OfflineChatClient,OfflineEmbeddingClient,offline_role_settings,offline_embedding_settings\n"
        "get_exact_encoding()\nrows=[]\n"
        "for dataset in sys.argv[3:]:\n"
        "    bundle=load_aggregate_runtime(Path(sys.argv[2]),dataset=dataset)\n"
        "    for user in bundle.persona_ids:\n"
        "        runner=AggregateLifelineRunner(AggregateRunConfig(data_dir=Path(sys.argv[2]),output_root=Path(sys.argv[2]),run_id='read_only_preflight',persona_id=user,dataset=dataset,task_ids=tuple(f'task_{i:03d}' for i in range(1,51))),client=OfflineChatClient(),role_settings=offline_role_settings(),embedding_client=OfflineEmbeddingClient(),embedding_settings=offline_embedding_settings())\n"
        "        assert runner.preflight()['model_call_count']==0\n"
        "    rows.append({'dataset':dataset,'users':len(bundle.persona_ids),'tasks':len(bundle.task_keys)})\n"
        "print(json.dumps(rows))\n"
    )
    datasets = ["20user", "100user"] if full_release else ["20user"]
    _capture([python, "-I", "-B", "-c", code, ROOT / "src", data_dir, *datasets], env=_env(data_dir))
    for system in native:
        verify_packages(_python(MEMORY_AGENT / system / ".venv"), system=system)
        verify_native_models(system)
    _log("strict inputs and all selected lifeline dependency closures verified; model calls: 0")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, help="Bundled or external input directory; verified in place, never copied")
    parser.add_argument("--input-manifest", type=Path, help="Explicit size/SHA-256 manifest (otherwise external synthetic/input-manifest.json)")
    parser.add_argument("--full-release", action="store_true", help="Explicitly require and validate the optional 100-user pair too")
    parser.add_argument("--core-venv", type=Path, default=CORE_VENV)
    parser.add_argument("--install-core", action="store_true", help="Explicit package/venv preparation; requires no data")
    parser.add_argument("--native", nargs="+", choices=(*NATIVE_SYSTEMS, "all"), default=[])
    parser.add_argument("--install-native", action="store_true", help="Explicitly create/install the selected separate native venvs")
    parser.add_argument("--native-python", default=sys.executable, help="Python 3.11 executable for native preparation")
    parser.add_argument("--prepare-tokenizer", action="store_true", help="Explicitly provision both public tokenizer tables")
    parser.add_argument("--tokenizer-file", type=Path, help="Local checksum-verified o200k_base table, used only with --prepare-tokenizer")
    parser.add_argument("--cl100k-tokenizer-file", type=Path, help="Local checksum-verified cl100k_base table, used only with --prepare-tokenizer")
    parser.add_argument("--prepare-models", action="store_true", help="Explicitly prefetch native public models into the adapters' cache")
    parser.add_argument("--no-model-prefetch", action="store_true", help="Compatibility flag; models are never prefetched implicitly")
    parser.add_argument("--check-only", action="store_true", help="Read-only checks: no pip, downloads, cache creation, or pytest")
    parser.add_argument("--skip-check", action="store_true", help="Preparation/manifest verification only; do not claim runtime readiness")
    parser.add_argument("--run-offline-tests", action="store_true", help="Explicit artifact-producing pytest run, separate from read-only checks")
    args = parser.parse_args(argv)
    native = list(NATIVE_SYSTEMS) if "all" in args.native else list(dict.fromkeys(args.native))
    preparations = args.install_core or args.install_native or args.prepare_tokenizer or args.prepare_models
    if args.check_only and (preparations or args.run_offline_tests or args.skip_check):
        parser.error("--check-only cannot be combined with preparation, tests, or --skip-check")
    if args.tokenizer_file is not None and not args.prepare_tokenizer:
        parser.error("--tokenizer-file requires explicit --prepare-tokenizer")
    if args.cl100k_tokenizer_file is not None and not args.prepare_tokenizer:
        parser.error("--cl100k-tokenizer-file requires explicit --prepare-tokenizer")
    if (args.install_native or args.prepare_models) and not native:
        parser.error("select --native systems for native preparation")
    if args.prepare_models and args.no_model_prefetch:
        parser.error("--prepare-models and --no-model-prefetch conflict")
    if sys.version_info < (3, 10):
        parser.error("Python 3.10 or later is required for core setup")
    checking = not args.skip_check and (args.check_only or (not preparations and not args.run_offline_tests))
    stage = "native Python compatibility"
    hints = {
        "native Python compatibility": "Use separate Linux/Python 3.11 native environments; pins are not upgraded.",
        "external inputs": "Generate external synthetic inputs or supply --inputs and a complete size/SHA-256 manifest.",
        "core packages": "Prepare packages explicitly with --install-core or select an existing --core-venv.",
        "tokenizer resource": "Use --prepare-tokenizer separately; core checks require o200k_base, while StructMem/LightMem also require cl100k_base; checks never create a cache or download a missing table.",
        "native packages": "Prepare the selected native environment explicitly with --install-native.",
        "native public models": "Use --native SYSTEM --prepare-models separately; checks never download missing models.",
        "strict offline validation": "Verify the external runtime/evaluator/persona contracts and exact tokenizer prerequisites.",
        "offline tests": "Prepare test prerequisites first; this optional run creates only external test artifacts.",
    }
    try:
        if args.install_native:
            validate_native_python(args.native_python)
        elif native:
            for system in native:
                validate_native_python(_python(MEMORY_AGENT / system / ".venv"))
        stage = "external inputs"
        data_dir = None
        if args.inputs is not None or args.input_manifest is not None or checking or args.run_offline_tests:
            data_dir = verify_inputs(args.inputs, args.input_manifest, full_release=args.full_release)
        stage = "core packages"
        python = None
        if args.install_core or checking or args.run_offline_tests:
            python = install_core(install=args.install_core, env_dir=args.core_venv.expanduser().resolve())
            verify_packages(python)
        stage = "tokenizer resource"
        if args.prepare_tokenizer:
            prepare_tokenizer(args.tokenizer_file, args.cl100k_tokenizer_file)
        elif checking or args.run_offline_tests:
            verify_tokenizer()
        stage = "native packages"
        for system in native:
            native_python = install_native(system, install=args.install_native, base_python=args.native_python)
            verify_packages(native_python, system=system)
            stage = "tokenizer resource"
            if system in CL100K_NATIVE_SYSTEMS and (checking or args.run_offline_tests):
                verify_cl100k_tokenizer(native_python)
            stage = "native public models"
            if args.prepare_models:
                prefetch_native_models(system, native_python)
            elif checking:
                verify_native_models(system, python=native_python)
            stage = "native packages"
        if checking:
            stage = "strict offline validation"
            assert python is not None and data_dir is not None
            offline_check(python, native=native, data_dir=data_dir, full_release=args.full_release)
            _log("read-only runtime checks passed; scripted rates are installation checks only")
        if args.run_offline_tests:
            stage = "offline tests"
            assert python is not None and data_dir is not None
            with tempfile.TemporaryDirectory(prefix="persosim-setup-tests.") as temporary:
                _run([python, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", Path(temporary) / "pytest"], env=_env(data_dir))
        if not checking:
            _log("requested preparation/verification finished; runtime readiness was not asserted")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"[setup] failed during {stage}: {safe_error_message(error)}. {hints[stage]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

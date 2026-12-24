"""Offline test bootstrap: new external synthetic inputs before test imports.

No released data, historical runs, provider credentials, packages, or resources
are fetched. Loopback wire tests require --allow-loopback; external networking
remains disabled even with that flag. Tokenizer tests use explicitly prepared,
checksum-verified resources and fail/skip visibly when unavailable.
"""

from __future__ import annotations

import ipaddress
import importlib
import os
from pathlib import Path
import socket
import sys
import tempfile

import pytest


ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for source in (ROOT / "memory_agent", ROOT / "src", ROOT):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

# This import is stdlib-only; personsim_eval/integration are not imported until
# pytest_configure has set their input and output locations.
from examples.generate_synthetic_data import generate_synthetic_data  # noqa: E402


_ENV_KEYS = ("PERSOSIM_DATA_DIR", "PERSOSIM_OUTPUT_ROOT", "PERSOSIM_NATIVE_OUTPUT_ROOT",
             "PERSOSIM_LLM_CONFIG_DIR", "TIKTOKEN_CACHE_DIR", "PERSOSIM_TOKENIZER_CACHE",
             "DATA_GYM_CACHE_DIR", "PERSOSIM_MODEL_CACHE", "HF_HUB_OFFLINE",
             "TRANSFORMERS_OFFLINE", "PYTHONDONTWRITEBYTECODE", "LITELLM_LOCAL_MODEL_COST_MAP")


def _credential_keys():
    # Retain explicitly prepared resource locations, but never inherit provider
    # credentials or proxy routing into the default offline test profile.
    for name in os.environ:
        upper = name.upper()
        if upper in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"} or any(
            word in upper for word in ("API", "AUTH", "ACCESS_TOKEN", "SECRET", "PASSWORD",
                                       "CREDENTIAL", "OPENAI", "ANTHROPIC", "CHATANYWHERE", "DASHSCOPE")
        ) or upper.endswith("_TOKEN"):
            yield name


def pytest_addoption(parser):
    group = parser.getgroup("persosim offline fixtures")
    group.addoption("--allow-loopback", action="store_true", default=False,
                    help="Opt in to local socket wire tests; external networks remain blocked")
    group.addoption("--historical-output-root", type=Path, default=None,
                    help="Explicit external historical outputs for opt-in checks; never inferred")


def _loopback(address) -> bool:
    if not isinstance(address, tuple) or not address:
        return False
    host = address[0]
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except (ValueError, TypeError):
        return False


def pytest_configure(config):
    config.addinivalue_line("markers", "loopback: local socket test, requires --allow-loopback")
    config.addinivalue_line("markers", "historical_outputs: opt-in checks of explicitly supplied external runs")
    keys = set(_ENV_KEYS) | set(_credential_keys())
    config._persosim_previous_env = {key: os.environ.get(key) for key in keys}
    for key in tuple(_credential_keys()):
        os.environ.pop(key, None)
    config._persosim_tmp = tempfile.TemporaryDirectory(prefix="persosim-synthetic-fixtures.")
    root = Path(config._persosim_tmp.name)
    inputs = root / "inputs"
    generate_synthetic_data(inputs)
    config._persosim_data_dir = inputs
    config._persosim_100_data_dir = None
    os.environ.update({
        "PERSOSIM_DATA_DIR": str(inputs),
        "PERSOSIM_OUTPUT_ROOT": str(root / "outputs"),
        "PERSOSIM_NATIVE_OUTPUT_ROOT": str(root / "native-outputs"),
        "PERSOSIM_LLM_CONFIG_DIR": str(root / "offline-config"),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "true",
    })
    # An embedding test harness may import the package's eager __init__ before
    # loading conftest. Refresh location aliases in those already-loaded clean
    # modules; ordinary pytest imports see the environment above from the start.
    path_module = sys.modules.get("personsim_eval.paths")
    if path_module is not None:
        importlib.reload(path_module)
        for name, module in tuple(sys.modules.items()):
            if module is not None and name.startswith(("personsim_eval.", "integration.")):
                for location in ("DATA_DIR", "OUTPUT_ROOT", "NATIVE_OUTPUT_ROOT", "LLM_CONFIG_DIR", "API_CONFIG_PATH"):
                    if hasattr(module, location):
                        setattr(module, location, getattr(path_module, location))
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_resolve = socket.getaddrinfo
    allow_loopback = config.getoption("--allow-loopback")

    def connect(self, address):
        if self.family == socket.AF_UNIX or (allow_loopback and _loopback(address)):
            return original_connect(self, address)
        raise RuntimeError("Networking is disabled; local wire tests require --allow-loopback")

    def connect_ex(self, address):
        if self.family == socket.AF_UNIX or (allow_loopback and _loopback(address)):
            return original_connect_ex(self, address)
        raise RuntimeError("Networking is disabled; local wire tests require --allow-loopback")

    def resolve(host, port, *args, **kwargs):
        if allow_loopback and _loopback((host, port)):
            return original_resolve(host, port, *args, **kwargs)
        raise RuntimeError("External DNS is disabled for offline tests")

    config._persosim_sockets = (original_connect, original_connect_ex, original_resolve)
    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = resolve


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.get_closest_marker("loopback") and not config.getoption("--allow-loopback"):
            item.add_marker(pytest.mark.skip(reason="local socket test requires explicit --allow-loopback"))
        if item.get_closest_marker("historical_outputs"):
            root = config.getoption("--historical-output-root")
            if root is None or not root.is_dir():
                item.add_marker(pytest.mark.skip(reason="historical outputs not supplied; use --historical-output-root"))


@pytest.fixture(scope="session")
def synthetic_data_dir(pytestconfig) -> Path:
    return pytestconfig._persosim_data_dir


@pytest.fixture(scope="session")
def synthetic_100_data_dir(pytestconfig) -> Path:
    """Generate the optional 100-user contract only when a test asks for it."""
    if pytestconfig._persosim_100_data_dir is None:
        path = Path(pytestconfig._persosim_tmp.name) / "inputs-100"
        generate_synthetic_data(path, users=100)
        pytestconfig._persosim_100_data_dir = path
    return pytestconfig._persosim_100_data_dir


@pytest.fixture(scope="session")
def historical_output_root(pytestconfig) -> Path:
    root = pytestconfig.getoption("--historical-output-root")
    if root is None or not root.is_dir():
        pytest.skip("historical outputs not supplied; use --historical-output-root")
    root = root.expanduser().resolve()
    if root == ROOT or ROOT in root.parents:
        pytest.fail("historical outputs must be outside the source checkout")
    return root


def pytest_unconfigure(config):
    sockets = getattr(config, "_persosim_sockets", None)
    if sockets:
        socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = sockets
    for key, previous in getattr(config, "_persosim_previous_env", {}).items():
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    temporary = getattr(config, "_persosim_tmp", None)
    if temporary:
        temporary.cleanup()

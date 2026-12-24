"""Keep the public field dictionary and commands tied to real source contracts."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import shlex

from examples.generate_synthetic_data import _lifeline, _persona
from personsim_eval import aggregate_runtime
from personsim_eval.phase1_campaign import PHASE1_MODELS


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    ROOT / "README.md", ROOT / "data/README.md", ROOT / "examples/synthetic/README.md",
    *[ROOT / "docs" / name for name in (
        "DATA_SCHEMA.md", "DATA_LICENSE.md", "REPRODUCIBILITY.md", "EVAL_RUNTIME.md", "THIRD_PARTY.md",
    )],
]


def test_worked_json_records_match_the_artificial_generator():
    text = (ROOT / "docs/DATA_SCHEMA.md").read_text()
    records = [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", text, re.S)]
    runtime, evaluator = _lifeline("cap_001")
    assert len(records) == 4
    assert records[0] == runtime["tasks"][0]
    assert records[1] == evaluator["tasks"][0]
    facts = {fact["fact_id"]: fact for fact in evaluator["state_authority"]["facts"]}
    assert records[2] == [facts["archive_cost_old"], facts["archive_cost_current"]]
    assert records[3] == _persona("cap_001")


def test_field_dictionary_covers_the_executable_enumerations():
    text = (ROOT / "docs/DATA_SCHEMA.md").read_text()
    for values in (
        aggregate_runtime._RUNTIME_TASK_KEYS, aggregate_runtime._OPERATIONS,
        aggregate_runtime._FIRST_REVEALS, aggregate_runtime._ANSWER_POLICIES,
        aggregate_runtime._FAILURE_FLAGS,
    ):
        assert all(f"`{value}`" in text for value in values)


def test_model_table_uses_exact_requested_model_ids():
    text = (ROOT / "docs/REPRODUCIBILITY.md").read_text()
    for slug, model in PHASE1_MODELS.items():
        assert f"| `{slug}` | `{model}` |" in text


def test_research_documentation_links_resolve_inside_source():
    for document in DOCUMENTS:
        for target in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            if target.startswith(("https://", "http://", "#")):
                continue
            assert (document.parent / target.split("#", 1)[0]).is_file(), (document.name, target)


def test_reproduction_shell_flags_match_the_retained_scripts():
    for document in DOCUMENTS:
        for block in re.findall(r"```sh\n(.*?)\n```", document.read_text(), re.S):
            for line in block.splitlines():
                if line.lstrip().startswith("#"):
                    continue
                tokens = shlex.split(line)
                scripts = [token for token in tokens if token.endswith(".py")]
                if not scripts:
                    continue
                assert len(scripts) == 1
                relative = scripts[0].removeprefix("$CHECKOUT/")
                script = ROOT / relative
                assert script.is_file(), (document.name, relative)
                tree = ast.parse(script.read_text())
                flags = {
                    arg.value for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                    for arg in node.args if isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str) and arg.value.startswith("--")
                }
                assert {token for token in tokens if token.startswith("--")} <= flags


def test_manual_scaling_sequence_finishes_with_aggregation():
    text = (ROOT / "docs/EVAL_RUNTIME.md").read_text()
    lines = [line for line in text.splitlines() if line.startswith('"$CORE_PY" -B scripts/')]
    scaling = [index for index, line in enumerate(lines) if "run_scaling_k_campaign.py" in line]
    assert len(scaling) == 2
    assert "--run-only" in lines[scaling[0]]
    assert "--run-only" not in lines[scaling[1]]
    assert "run_posthoc.py" in lines[scaling[1] - 1]


def test_local_vendor_metadata_references_the_preserved_license():
    expected = "ca4d4069156961c5160f3222133e22e856cefa72ea0047e8a019dd2fdfac0e9d"
    for system in ("lightmem", "structmem"):
        vendor = ROOT / "memory_agent" / system / "vendor/LightMem"
        assert hashlib.sha256((vendor / "LICENSE").read_bytes()).hexdigest() == expected
        metadata = (vendor / "pyproject.toml").read_text()
        assert 'license={file="LICENSE"}' in re.sub(r"\s+", "", metadata)
    for relative in ("README.md", "docs/THIRD_PARTY.md", "docs/CLEAN_VERSION.md"):
        text = (ROOT / relative).read_text()
        assert "local" in text.lower() and "metadata correction" in text.lower()

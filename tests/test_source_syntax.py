"""Parse all distributed Python source without importing native dependencies."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SourceSyntaxTests(unittest.TestCase):
    def test_distributed_python_source_is_syntactically_valid(self):
        failures = []
        checked = 0
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = sorted(
                name for name in dirs
                if name not in {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "outputs", "results"}
                and not name.startswith(".venv-") and not name.endswith(".egg-info")
            )
            for name in sorted(files):
                if not name.endswith(".py"):
                    continue
                path = Path(base) / name
                relative = path.relative_to(ROOT).as_posix()
                try:
                    ast.parse(path.read_text(encoding="utf-8"), filename=relative)
                    checked += 1
                except SyntaxError as error:
                    failures.append(f"{relative}:{error.lineno}: invalid Python syntax")
        self.assertGreater(checked, 0, "No distributed Python source was checked.")
        self.assertEqual(failures, [], "\n".join(failures))


if __name__ == "__main__":
    unittest.main()

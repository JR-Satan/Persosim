"""Vendor documentation must not reference resources omitted from the release."""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def _local_targets(text: str):
    patterns = (
        r'(?<!!)\[[^\]]*\]\(([^)]+)\)',
        r'!\[[^\]]*\]\(([^)]+)\)',
        r'\bsrc=["\']([^"\']+)["\']',
        r'\bsrcset=["\']([^"\']+)["\']',
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            raw = match.group(1).strip()
            values = [part.strip().split()[0] for part in raw.split(',')] if 'srcset' in pattern else [raw.split()[0].strip('<>')]
            for value in values:
                if not value or value.startswith(('http://', 'https://', 'data:', 'mailto:', '#')):
                    continue
                value = value.split('#', 1)[0]
                if value:
                    yield match.start(), value


def test_vendor_readmes_have_no_missing_local_resources():
    missing = []
    checked = 0
    for path in sorted(ROOT.glob('memory_agent/*/vendor/**/README.md')):
        text = path.read_text(encoding='utf-8')
        for offset, target in _local_targets(text):
            checked += 1
            if not (path.parent / target).resolve().exists():
                missing.append((path.relative_to(ROOT).as_posix(), text.count('\n', 0, offset) + 1, target))
    assert checked > 0
    assert missing == []


if __name__ == '__main__':
    test_vendor_readmes_have_no_missing_local_resources()

from pathlib import Path

import pytest

from setup_runtime import ROOT, verify_inputs


def test_bundled_five_inputs_verify_in_place():
    source = verify_inputs(ROOT / 'data', full_release=True)
    assert source == (ROOT / 'data').resolve()


def test_bundled_inputs_reject_external_manifest_override(tmp_path):
    manifest = tmp_path / 'input-manifest.json'
    manifest.write_text('{"files": {}}', encoding='utf-8')
    with pytest.raises(ValueError, match='reviewed data/input-manifest.json'):
        verify_inputs(ROOT / 'data', manifest)


def test_other_in_source_inputs_remain_forbidden():
    with pytest.raises(ValueError, match='custom inputs must be external'):
        verify_inputs(ROOT / 'configs')


if __name__ == '__main__':
    test_bundled_five_inputs_verify_in_place()

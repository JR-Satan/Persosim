"""LiteLLM must use its bundled cost map without a remote request."""
import os

import integration  # noqa: F401  # sets the reproducible default before litellm
from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    get_model_cost_map,
)


def test_local_model_cost_map_disables_remote_fetch(monkeypatch):
    assert os.environ['LITELLM_LOCAL_MODEL_COST_MAP'].lower() == 'true'

    def fail_if_remote(url):
        raise AssertionError('remote model cost map must not be requested')

    monkeypatch.setattr(GetModelCostMap, 'fetch_remote_model_cost_map', fail_if_remote)
    result = get_model_cost_map('https://example.invalid/model-cost-map.json')
    assert isinstance(result, dict) and result

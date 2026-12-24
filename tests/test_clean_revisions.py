"""Regression probes for formal configuration and ordinary resume drift."""
from dataclasses import replace
import copy
from pathlib import Path

import pytest

from personsim_eval.aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from personsim_eval.config import parse_markdown_api_config
from personsim_eval.offline import (
    OfflineChatClient, OfflineEmbeddingClient, offline_embedding_settings, offline_role_settings,
)
from scripts.run_scaling_k_campaign import _resolve_formal_routes


def test_formal_scaling_resolves_the_published_environment_template(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for name in ('OPENAI_BASE_URL', 'PERSONSIM_JUDGE_BASE_URL', 'PERSONSIM_EMBEDDING_BASE_URL'):
        monkeypatch.setenv(name, 'https://example.invalid/v1')
    monkeypatch.setenv('PERSONSIM_JUDGE_API_KEY', 'test-0')
    monkeypatch.setenv('PERSONSIM_EMBEDDING_API_KEY', 'test-6')
    for index in range(1, 6):
        monkeypatch.setenv(f'PERSONSIM_RELAY_KEY_{index:02d}', f'test-{index}')
    judge, pool, keys, embed_key, embed_url = _resolve_formal_routes(
        parse_markdown_api_config(root / 'configs/llm/api.example.md')
    )
    assert judge['api_key'] == 'test-0'
    assert keys == [f'test-{index}' for index in range(1, 6)]
    assert pool['base_url'] == embed_url == 'https://example.invalid/v1'
    assert embed_key == 'test-6'


def test_missing_named_route_does_not_borrow_an_unrelated_key(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-9')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://example.invalid/v1')
    with pytest.raises(RuntimeError, match='official DeepSeek'):
        _resolve_formal_routes({'deepseek': {'api_key_env': 'MISSING_JUDGE_KEY'}})


@pytest.fixture
def frozen_config(synthetic_data_dir, tmp_path):
    runner = AggregateLifelineRunner(
        AggregateRunConfig(data_dir=synthetic_data_dir, output_root=tmp_path,
                           run_id='artificial-resume', persona_id='cap_001', task_ids=('task_001',)),
        client=OfflineChatClient(), embedding_client=OfflineEmbeddingClient(),
        role_settings=offline_role_settings(), embedding_settings=offline_embedding_settings(),
    )
    return runner._run_config_record([('cap_001', 'task_001')])


@pytest.mark.parametrize('field,value', [('temperature', 0.7), ('max_output_tokens', 8192),
                                      ('max_retries', 9), ('timeout_seconds', 999)])
def test_default_resume_rejects_completion_drift(frozen_config, field, value):
    changed = copy.deepcopy(frozen_config)
    changed['completion_settings']['tested_agent'][field] = value
    with pytest.raises(ValueError, match='completion_settings.tested_agent'):
        AggregateLifelineRunner._validate_resume_config(existing=frozen_config, current=changed)


@pytest.mark.parametrize('field,value', [('memory_protocol_id', 'changed-policy'),
                                      ('memory_token_budget', 99), ('common_prompt_sha256', 'changed-prompt'),
                                      ('peer_memory_token_budget_per_source_user', 99)])
def test_default_resume_rejects_protocol_and_prompt_drift(frozen_config, field, value):
    changed = {**frozen_config, field: value}
    with pytest.raises(ValueError, match=field):
        AggregateLifelineRunner._validate_resume_config(existing=frozen_config, current=changed)


def test_unchanged_resume_and_ordered_extension_still_work(frozen_config):
    AggregateLifelineRunner._validate_resume_config(existing=frozen_config, current=copy.deepcopy(frozen_config))
    AggregateLifelineRunner._validate_resume_config(
        existing=frozen_config, current={**frozen_config, 'task_ids': ['task_001', 'task_002']},
    )

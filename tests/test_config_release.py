"""Credential resolution and quoted values with generated artificial inputs."""
from pathlib import Path

import pytest

from personsim_eval.config import (
    load_embedding_settings, load_role_settings, parse_markdown_api_config,
    resolve_api_credentials,
)


@pytest.mark.parametrize("quoted", ['"alpha#beta"', "'alpha#beta'", r'"alpha\"#beta"', r"'alpha\'#beta'"])
def test_hash_inside_quotes_is_preserved(tmp_path, quoted):
    config = tmp_path / "example.md"
    config.write_text('[generation]\nvalue = ' + quoted + ' # comment\n')
    parsed = parse_markdown_api_config(config)
    assert parsed['generation']['value'].endswith('#beta')
    assert 'comment' not in parsed['generation']['value']


def test_unquoted_comment_and_empty_string(tmp_path):
    config = tmp_path / 'example.md'
    config.write_text('[generation]\nvalue = alpha # comment\nempty = ""\n')
    assert parse_markdown_api_config(config)['generation'] == {'value': 'alpha', 'empty': ''}


def test_invalid_quote_does_not_echo_value(tmp_path):
    marker = 'private-' + 'x' * 23
    config = tmp_path / 'example.md'
    config.write_text('[generation]\nvalue = "' + marker + '\n')
    with pytest.raises(ValueError) as failure:
        parse_markdown_api_config(config)
    assert marker not in str(failure.value)


def test_explicit_filename_and_named_bindings(tmp_path, monkeypatch):
    marker = 'artificial-' + 'x' * 24
    monkeypatch.setenv('EXAMPLE_KEY', marker)
    monkeypatch.setenv('EXAMPLE_URL', 'https://example.invalid/v1')
    custom = tmp_path / 'custom.md'
    custom.write_text('[generation]\napi_key_env = "EXAMPLE_KEY"\nbase_url_env = "EXAMPLE_URL"\n'
                      '[embedding]\nmodel = "synthetic-embedding"\n')
    (tmp_path / 'api.local.md').write_text('[generation]\nmodel = "wrong-file"\n')
    roles = load_role_settings(tmp_path, config_path=custom)
    embedding = load_embedding_settings(tmp_path, config_path=custom)
    assert all(role.api_key == marker for role in roles.values())
    assert all(role.model != 'wrong-file' for role in roles.values())
    assert embedding.api_key == marker
    assert embedding.model == 'synthetic-embedding'
    parsed = parse_markdown_api_config(custom)
    assert load_role_settings(tmp_path, parsed_config=parsed) == roles


def test_credential_precedence_and_environment_only(monkeypatch):
    monkeypatch.setenv('EXAMPLE_KEY', 'test-2')
    monkeypatch.setenv('OPENAI_API_KEY', 'test-3')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://fallback.invalid/v1')
    assert resolve_api_credentials({'api_key_env': 'EXAMPLE_KEY', 'api_key': 'test-1'})[0] == 'test-2'
    assert resolve_api_credentials({'api_key_env': 'EXAMPLE_KEY'}, {'api_key': 'test-0'})[0] == 'test-0'
    assert resolve_api_credentials({}) == ('test-3', 'https://fallback.invalid/v1')
    assert resolve_api_credentials({}, api_key_envs=(), base_url_envs=()) == (None, None)

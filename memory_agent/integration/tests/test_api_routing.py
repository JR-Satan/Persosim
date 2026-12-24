from __future__ import annotations

from pathlib import Path

import pytest

from integration.api_routing import _public_endpoint, load_api_routing


def _write_config(path: Path) -> None:
    path.write_text(
        """
[generation]
api_key = test-0
base_url = https://relay.invalid/v1
model = gpt-4o-mini

[deepseek]
api_key = test-1
base_url = https://api.deepseek.invalid/v1

[chatanywhere_pool]
base_url = https://relay.invalid/v1
key_01 = test-1
key_02 = test-2
key_03 = test-3
key_04 = test-4
key_05 = test-5
""".strip()
        + "\n",
        encoding="utf-8",
    )


def test_routing_keeps_evaluator_official_and_all_other_calls_on_relay(
    tmp_path: Path,
) -> None:
    config = tmp_path / "api.local.md"
    _write_config(config)

    routing = load_api_routing(config, relay_slot=3)

    assert routing.relay_api_key == "test-3"
    assert routing.role_settings["tested_agent"].api_key == "test-3"
    assert routing.role_settings["user_simulator"].api_key == "test-3"
    assert routing.role_settings["evaluator"].api_key == "test-1"
    assert routing.role_settings["evaluator"].model == "dashscope.deepseek-v4.1-flash-1017"
    assert routing.role_settings["tested_agent"].max_retries == 4
    assert routing.role_settings["evaluator"].max_retries == 4
    assert routing.embedding_settings.api_key == "test-3"
    assert routing.embedding_settings.max_retries == 4
    assert routing.memory_api_key == "test-3"
    assert routing.memory_base_url == "https://relay.invalid/v1"
    audit = routing.audit_record()
    assert audit["relay_key_slot"] == 3
    assert audit["roles"]["evaluator"]["base_url"] == (
        _public_endpoint("https://api.deepseek.invalid/v1")
    )
    assert "secret" not in str(audit)


def test_routing_supports_independent_simulator_and_memory_gateways(
    tmp_path: Path,
) -> None:
    config = tmp_path / "api.local.md"
    _write_config(config)
    config.write_text(
        config.read_text(encoding="utf-8")
        + """
[user_simulator]
base_url = https://simulator.invalid/v1
api_key = test-6

[memory_agent]
base_url = https://memory.invalid/v1
api_key = test-7

[embedding]
base_url = https://embedding.invalid/v1
api_key = test-8
""",
        encoding="utf-8",
    )

    routing = load_api_routing(config, relay_slot=2)

    assert routing.role_settings["tested_agent"].base_url == "https://relay.invalid/v1"
    assert routing.role_settings["user_simulator"].base_url == "https://simulator.invalid/v1"
    assert routing.role_settings["user_simulator"].api_key == "test-6"
    assert routing.memory_base_url == "https://memory.invalid/v1"
    assert routing.memory_api_key == "test-7"
    assert routing.embedding_settings.base_url == "https://embedding.invalid/v1"
    assert routing.embedding_settings.api_key == "test-8"
    assert routing.audit_record()["memory_base_url"] == _public_endpoint("https://memory.invalid/v1")
    assert "secret" not in str(routing.audit_record())


def test_routing_allows_distinct_agent_and_simulator_models(tmp_path: Path) -> None:
    config = tmp_path / "api.local.md"
    _write_config(config)

    routing = load_api_routing(
        config,
        relay_slot=1,
        agent_model="deepseek-v4-flash",
        user_simulator_model="gpt-4o-mini",
        evaluator_model="deepseek-v4-pro",
    )

    assert routing.role_settings["tested_agent"].model == "deepseek-v4-flash"
    assert routing.role_settings["user_simulator"].model == "gpt-4o-mini"
    assert routing.role_settings["evaluator"].model == "deepseek-v4-pro"


def test_routing_requires_exactly_a_valid_pool_slot(tmp_path: Path) -> None:
    config = tmp_path / "api.local.md"
    _write_config(config)

    with pytest.raises(ValueError, match="between 1 and 5"):
        load_api_routing(config, relay_slot=0)

    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "key_05 = test-5\n", ""
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="key_05"):
        load_api_routing(config, relay_slot=5)


def test_audit_hides_private_routes_and_detects_drift(tmp_path: Path) -> None:
    import json
    from dataclasses import replace
    config = tmp_path / "custom.md"
    _write_config(config)
    routing = load_api_routing(config, relay_slot=1)
    private_route = "https://" + "private-route.invalid" + "/" + "opaque-path"
    private_route += "?" + "token=" + "opaque-value"
    routed = replace(routing, memory_base_url=private_route)
    audit = routed.audit_record()
    serialized = json.dumps(audit) + repr(routed)
    assert private_route not in serialized
    assert "opaque-path" not in serialized
    assert "opaque-value" not in serialized
    assert audit['schema_version'] == 'personsim_memory_api_routing_v2'
    assert audit != replace(routed, memory_base_url=private_route + "-changed").audit_record()
    assert audit == routed.audit_record()


@pytest.mark.parametrize("url", [
    "https://example.invalid/v1", "http://127.0.0.1:9000/v1", "http://[::1]:9000/v1",
])
def test_audit_supports_ipv6_ports_and_loopback(url):
    assert _public_endpoint(url).startswith('route-sha256:')


def test_url_authentication_is_rejected_without_echo():
    marker = 'artificial-' + 'x' * 24
    url = 'https://user:' + marker + '@example.invalid/v1'
    with pytest.raises(ValueError) as failure:
        _public_endpoint(url)
    assert marker not in str(failure.value)


def test_native_routes_resolve_environment_bindings(tmp_path, monkeypatch):
    config = tmp_path / 'custom.md'
    _write_config(config)
    text = config.read_text().replace('key_01 = test-1', 'key_01_env = EXAMPLE_RELAY_KEY')
    text = text.replace('api_key = test-1', 'api_key_env = EXAMPLE_JUDGE_KEY')
    config.write_text(text)
    monkeypatch.setenv('EXAMPLE_RELAY_KEY', 'test-9')
    monkeypatch.setenv('EXAMPLE_JUDGE_KEY', 'test-8')
    routing = load_api_routing(config, relay_slot=1)
    assert routing.relay_api_key == 'test-9'
    assert routing.evaluator_api_key == 'test-8'

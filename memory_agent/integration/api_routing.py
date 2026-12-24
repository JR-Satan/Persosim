from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from urllib.parse import urlparse

from personsim_eval.config import (
    load_embedding_settings,
    load_role_settings,
    parse_markdown_api_config,
    resolve_api_credentials,
)


RELAY_KEY_NAMES = tuple(f"key_{index:02d}" for index in range(1, 6))
DEFAULT_AGENT_MODEL = "dashscope.deepseek-v4.1-flash-1017"
DEFAULT_USER_SIMULATOR_MODEL = "dashscope.deepseek-v4.1-flash-1017"
DEFAULT_EVALUATOR_MODEL = "dashscope.deepseek-v4.1-flash-1017"
DEFAULT_SECONDARY_EVALUATOR_MODEL = "dashscope.kimi-k3.1-pro"
DEFAULT_TRANSPORT_RETRIES = 4


def _require(values: dict[str, str], key: str, section: str) -> str:
    value = str(values.get(key) or "").strip()
    if not value:
        raise ValueError(f"[{section}] requires {key}")
    return value


def _public_endpoint(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("API base_url must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("API base_url must not contain URL authentication")
    try:
        valid_host = parsed.hostname
        parsed.port
    except ValueError:
        raise ValueError("API base_url has an invalid authority") from None
    if not valid_host:
        raise ValueError("API base_url requires a host")
    # Fingerprint the full transport route, including private query/path, so
    # resume drift checks remain strict without publishing its components.
    return "route-sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _route(values: dict[str, str]) -> tuple[str | None, str | None]:
    return resolve_api_credentials(values, api_key_envs=(), base_url_envs=())


@dataclass(frozen=True)
class ResolvedAPIRouting:
    relay_slot: int
    relay_api_key: str = field(repr=False)
    relay_base_url: str = field(repr=False)
    memory_api_key: str = field(repr=False)
    memory_base_url: str = field(repr=False)
    evaluator_api_key: str = field(repr=False)
    evaluator_base_url: str = field(repr=False)
    agent_model: str
    user_simulator_model: str
    evaluator_model: str
    role_settings: dict[str, object] = field(repr=False)
    embedding_settings: object = field(repr=False)

    def audit_record(self) -> dict[str, object]:
        return {
            "schema_version": "personsim_memory_api_routing_v2",
            "relay_key_slot": self.relay_slot,
            "relay_base_url": _public_endpoint(self.relay_base_url),
            "memory_base_url": _public_endpoint(self.memory_base_url),
            "evaluator_base_url": _public_endpoint(self.evaluator_base_url),
            "roles": {
                role: {
                    "model": settings.model,
                    "base_url": _public_endpoint(str(settings.base_url)),
                }
                for role, settings in sorted(self.role_settings.items())
            },
            "embedding": {
                "model": self.embedding_settings.model,
                "base_url": _public_endpoint(str(self.embedding_settings.base_url)),
            },
        }


def load_api_routing(
    config_path: Path,
    *,
    relay_slot: int,
    agent_model: str = DEFAULT_AGENT_MODEL,
    user_simulator_model: str = DEFAULT_USER_SIMULATOR_MODEL,
    evaluator_model: str = DEFAULT_EVALUATOR_MODEL,
) -> ResolvedAPIRouting:
    if relay_slot < 1 or relay_slot > len(RELAY_KEY_NAMES):
        raise ValueError("relay_slot must be between 1 and 5")
    config_path = config_path.resolve()
    parsed = parse_markdown_api_config(config_path)
    pool = parsed.get("chatanywhere_pool", {})
    deepseek = parsed.get("deepseek", {})
    relay_key_name = RELAY_KEY_NAMES[relay_slot - 1]
    relay_key, relay_url = _route({
        "api_key": pool.get(relay_key_name, ""),
        "api_key_env": pool.get(relay_key_name + "_env", ""),
        "base_url": pool.get("base_url", ""),
        "base_url_env": pool.get("base_url_env", ""),
    })
    evaluator_key, evaluator_url = _route(deepseek)
    relay_api_key = _require({relay_key_name: relay_key}, relay_key_name, "chatanywhere_pool")
    relay_base_url = _require({"base_url": relay_url}, "base_url", "chatanywhere_pool")
    evaluator_api_key = _require({"api_key": evaluator_key}, "api_key", "deepseek")
    evaluator_base_url = _require({"base_url": evaluator_url}, "base_url", "deepseek")
    _public_endpoint(relay_base_url)
    _public_endpoint(evaluator_base_url)

    # The simulator can use a different relay than the tested agent: gpt-4o-mini
    # is disabled on some gateways, so an explicit [user_simulator] section with
    # its own base_url/api_key takes precedence over the shared pool.
    simulator_section = parsed.get("user_simulator", {})
    simulator_key, simulator_url = _route(simulator_section)
    simulator_api_key = simulator_key or relay_api_key
    simulator_base_url = simulator_url or relay_base_url
    # Native memory systems retain their release-pinned gpt-4o-mini update
    # model.  Its route is independent of both the tested agent and simulator:
    # either of those may use a gateway where gpt-4o-mini is unavailable.
    memory_section = parsed.get("memory_agent", {})
    memory_key, memory_url = _route(memory_section)
    memory_api_key = memory_key or relay_api_key
    memory_base_url = memory_url or relay_base_url
    _public_endpoint(memory_base_url)
    _public_endpoint(simulator_base_url)
    role_settings = load_role_settings(
        config_path.parent,
        parsed_config=parsed,
        overrides={
            "tested_agent": {
                "model": agent_model,
                "api_key": relay_api_key,
                "base_url": relay_base_url,
                "max_retries": DEFAULT_TRANSPORT_RETRIES,
                # DS-Flash can spend the whole 4096-token completion budget on
                # hidden reasoning and return finish_reason=length with empty
                # content.  Keep the tested model unchanged, but provide enough
                # completion budget for a user-facing answer.
                "max_output_tokens": 8192,
                "use_fallback_api": False,
            },
            "user_simulator": {
                "model": user_simulator_model,
                "api_key": simulator_api_key,
                "base_url": simulator_base_url,
                "max_retries": DEFAULT_TRANSPORT_RETRIES,
                "use_fallback_api": False,
            },
            "evaluator": {
                "model": evaluator_model,
                "api_key": evaluator_api_key,
                "base_url": evaluator_base_url,
                "max_retries": DEFAULT_TRANSPORT_RETRIES,
                "use_fallback_api": False,
            },
        },
    )
    embedding_section = parsed.get("embedding", {})
    embedding_key, embedding_url = _route(embedding_section)
    _public_endpoint(embedding_url or relay_base_url)
    embedding_settings = load_embedding_settings(
        config_path.parent,
        parsed_config=parsed,
        overrides={
            "api_key": embedding_key or relay_api_key,
            "base_url": embedding_url or relay_base_url,
            "max_retries": DEFAULT_TRANSPORT_RETRIES,
        },
    )
    return ResolvedAPIRouting(
        relay_slot=relay_slot,
        relay_api_key=relay_api_key,
        relay_base_url=relay_base_url,
        memory_api_key=memory_api_key,
        memory_base_url=memory_base_url,
        evaluator_api_key=evaluator_api_key,
        evaluator_base_url=evaluator_base_url,
        agent_model=agent_model,
        user_simulator_model=user_simulator_model,
        evaluator_model=evaluator_model,
        role_settings=role_settings,
        embedding_settings=embedding_settings,
    )

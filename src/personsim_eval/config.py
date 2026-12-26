from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Any

from .models import EmbeddingSettings, RoleSettings


DEFAULT_TEMPERATURES = {
    "tested_agent": 0.0,
    "user_simulator": 0.0,
    "evaluator": 0.0,
}

DEFAULT_MAX_OUTPUT_TOKENS = {
    # Sized to comfortably hold reasoning tokens + the actual deliverable, so a
    # reasoning model does not exhaust the budget mid-output and trigger the
    # truncation -> retry loop (VALIDATION_ATTEMPT_LIMIT). The visible output is
    # small; the headroom is for hidden reasoning.
    "tested_agent": 4096,
    "user_simulator": 2048,
    "evaluator": 4096,
}

ROLES = ("tested_agent", "user_simulator", "evaluator")

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def parse_markdown_api_config(path: Path) -> dict[str, dict[str, str]]:
    """Parse a local Markdown/TOML-like API file without logging secret values."""
    sections: dict[str, dict[str, str]] = {"global": {}}
    current = "global"
    section_re = re.compile(r"^\s*\[([A-Za-z0-9_\-.:/]+)\]\s*$")
    markdown_section_re = re.compile(r"^\s*#{2,6}\s+([A-Za-z0-9_\-.:/]+)\s*$")
    assign_re = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$")

    if not path.exists():
        return sections

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        markdown_section_match = markdown_section_re.match(line)
        if markdown_section_match:
            current = markdown_section_match.group(1)
            sections.setdefault(current, {})
            continue
        if line.startswith("#"):
            continue
        section_match = section_re.match(line)
        if section_match:
            current = section_match.group(1)
            sections.setdefault(current, {})
            continue
        assign_match = assign_re.match(line)
        if not assign_match:
            continue
        key, value = assign_match.group(1), assign_match.group(2)
        value = _parse_config_value(value, key)
        sections.setdefault(current, {})[key] = value
    return sections


def _parse_config_value(value: str, key: str) -> str:
    """Strip comments outside quotes; quoted values use Python string escapes."""
    quote = None
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
        elif quote and char == "\\":
            escaped = True
        elif quote and char == quote:
            quote = None
        elif not quote and char in {"'", '"'}:
            quote = char
        elif not quote and char == "#":
            value = value[:index]
            break
    value = value.strip()
    if value.startswith(("'", '"')):
        try:
            decoded = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            raise ValueError(f"Invalid quoted configuration value for {key}") from None
        if not isinstance(decoded, str):
            raise ValueError(f"Configuration value for {key} must be a string")
        return decoded
    return value


def resolve_api_credentials(
    values: dict[str, Any],
    overrides: dict[str, Any] | None = None,
    *,
    api_key_envs: tuple[str, ...] = ("OPENAI_API_KEY",),
    base_url_envs: tuple[str, ...] = ("OPENAI_BASE_URL",),
) -> tuple[str | None, str | None]:
    """Resolve explicit overrides, named environment bindings, then defaults."""
    overrides = overrides or {}
    def resolve(field: str, fallbacks: tuple[str, ...]) -> str | None:
        binding = overrides.get(field + "_env") or values.get(field + "_env")
        candidates = [overrides.get(field), os.environ.get(str(binding)) if binding else None,
                      values.get(field), *(os.environ.get(name) for name in fallbacks)]
        return next((str(item) for item in candidates if item), None)
    return resolve("api_key", api_key_envs), resolve("base_url", base_url_envs)


def _selected_config(
    config_dir: Path,
    config_path: Path | None,
    parsed_config: dict[str, dict[str, str]] | None,
) -> dict[str, dict[str, str]]:
    if parsed_config is not None:
        return parsed_config
    if config_path is not None:
        return parse_markdown_api_config(config_path)
    return _load_api_config(config_dir)


def _merge_config_sections(
    base: dict[str, dict[str, str]],
    override: dict[str, dict[str, str]],
) -> dict[str, dict[str, str]]:
    merged = {section: dict(values) for section, values in base.items()}
    for section, values in override.items():
        merged.setdefault(section, {}).update(values)
    return merged


def _load_api_config(config_dir: Path) -> dict[str, dict[str, str]]:
    parsed: dict[str, dict[str, str]] = {"global": {}}
    for path in (config_dir / "api.local.md", config_dir / "local_api.md"):
        if path.exists():
            parsed = _merge_config_sections(parsed, parse_markdown_api_config(path))
    return parsed


def _model_section_names(model: str) -> list[str]:
    safe_model = re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_")
    return [
        f"model.{model}",
        f"model:{model}",
        f"model_{safe_model}",
    ]


def _provider_section_names(model: str) -> list[str]:
    lowered = model.lower()
    if lowered.startswith("deepseek"):
        return ["deepseek"]
    if lowered.startswith("qwen"):
        return ["qwen"]
    return []


def _use_fallback_api(overrides: dict[str, Any]) -> bool:
    value = overrides.get("use_fallback_api")
    if value is None:
        value = os.environ.get("PERSONSIM_LLM_USE_FALLBACK")
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_role_settings(
    config_dir: Path,
    overrides: dict[str, Any] | None = None,
    *,
    config_path: Path | None = None,
    parsed_config: dict[str, dict[str, str]] | None = None,
) -> dict[str, RoleSettings]:
    overrides = overrides or {}
    parsed = _selected_config(config_dir, config_path, parsed_config)
    global_values = parsed.get("global", {})
    settings: dict[str, RoleSettings] = {}

    for role in ROLES:
        base_role_values = {
            **global_values,
            **parsed.get("generation", {}),
            **parsed.get(role, {}),
            **parsed.get(role.replace("_", "-"), {}),
        }
        role_overrides = overrides.get(role, {})
        model = role_overrides.get("model") or base_role_values.get("model") or "deepseek-v4-flash"
        model_values: dict[str, str] = {}
        for section_name in _provider_section_names(str(model)):
            model_values.update(parsed.get(section_name, {}))
        for section_name in _model_section_names(str(model)):
            model_values.update(parsed.get(section_name, {}))
        role_values = {
            **base_role_values,
            **model_values,
        }
        # Explicit role credentials take precedence over shared/provider routes.
        explicit_credentials: set[str] = set()
        for section_name in (role, role.replace("_", "-")):
            section = parsed.get(section_name, {})
            for field in ("api_key", "base_url"):
                keys = (field, field + "_env")
                if any(key in section for key in keys):
                    explicit_credentials.add(field)
                    for key in keys:
                        role_values.pop(key, None)
                        if key in section:
                            role_values[key] = section[key]
        if _use_fallback_api(role_overrides):
            fallback_key = role_values.get("fallback_api_key")
            fallback_base_url = role_values.get("fallback_base_url")
            if fallback_key:
                role_values["api_key"] = fallback_key
            if fallback_base_url:
                role_values["base_url"] = fallback_base_url
        model = role_overrides.get("model") or role_values.get("model") or model
        temperature = float(
            role_overrides.get(
                "temperature",
                role_values.get("temperature", DEFAULT_TEMPERATURES[role]),
            )
        )
        max_output_tokens = int(
            role_overrides.get(
                "max_output_tokens",
                role_values.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS[role]),
            )
        )
        timeout_seconds = int(
            role_overrides.get("timeout_seconds", role_values.get("timeout_seconds", 90))
        )
        max_retries = int(role_overrides.get("max_retries", role_values.get("max_retries", 1)))
        response_format_json = role_overrides.get(
            "response_format_json", role_values.get("response_format_json", "false")
        )
        if isinstance(response_format_json, str):
            response_format_json = response_format_json.strip().lower() in {"1", "true", "yes", "on"}
        api_key, base_url = resolve_api_credentials(
            role_values, role_overrides,
            api_key_envs=() if "api_key" in explicit_credentials else ("OPENAI_API_KEY",),
            base_url_envs=() if "base_url" in explicit_credentials else ("OPENAI_BASE_URL",),
        )

        settings[role] = RoleSettings(
            role=role,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            api_key=api_key,
            base_url=base_url,
            response_format_json=bool(response_format_json),
        )
    return settings


def load_embedding_settings(
    config_dir: Path,
    overrides: dict[str, Any] | None = None,
    *,
    config_path: Path | None = None,
    parsed_config: dict[str, dict[str, str]] | None = None,
) -> EmbeddingSettings:
    overrides = overrides or {}
    parsed = _selected_config(config_dir, config_path, parsed_config)
    # A dedicated embedding section overrides shared generation credentials.
    generation_values = parsed.get("generation", {})
    embedding_values = parsed.get("embedding", {})
    values = {
        **parsed.get("global", {}),
        **generation_values,
        **embedding_values,
    }
    explicit_credentials: set[str] = set()
    for field in ("api_key", "base_url"):
        keys = (field, field + "_env")
        if any(key in embedding_values for key in keys):
            explicit_credentials.add(field)
            for key in keys:
                values.pop(key, None)
                if key in embedding_values:
                    values[key] = embedding_values[key]
    model = str(
        overrides.get("model")
        or embedding_values.get("model")
        or DEFAULT_EMBEDDING_MODEL
    )
    dimensions_value = overrides.get(
        "dimensions", embedding_values.get("dimensions")
    )
    dimensions = int(dimensions_value) if dimensions_value not in {None, ""} else None
    api_key, base_url = resolve_api_credentials(
        values, overrides,
        api_key_envs=() if "api_key" in explicit_credentials else ("PERSONSIM_EMBEDDING_API_KEY",),
        base_url_envs=() if "base_url" in explicit_credentials else ("PERSONSIM_EMBEDDING_BASE_URL",),
    )
    return EmbeddingSettings(
        model=model,
        dimensions=dimensions,
        timeout_seconds=int(overrides.get("timeout_seconds", values.get("timeout_seconds", 90))),
        max_retries=int(overrides.get("max_retries", values.get("max_retries", 1))),
        api_key=api_key,
        base_url=base_url,
    )

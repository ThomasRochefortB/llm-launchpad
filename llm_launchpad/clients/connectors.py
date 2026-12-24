"""Universal developer-tool connectors targeting the permanent local gateway."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shlex
from typing import Any

from ..core.json_store import (
    load_jsonc_object_with_backup,
    write_json_with_backup,
    write_text_with_backup,
)
from ..core.paths import user_home
from ..gateway.config import GatewayConfig
from ..gateway.store import GatewayRoute

SUPPORTED_CLIENTS: tuple[str, ...] = (
    "claude-code",
    "opencode",
    "codex",
    "aider",
    "cursor",
    "cline",
    "env",
)


@dataclass(frozen=True)
class ConnectResult:
    """Output of configuring or printing instructions for one developer tool."""

    client: str
    applied: bool
    config_path: Path | None
    instructions: str


def _default_alias(routes: list[GatewayRoute], explicit_model: str | None) -> str:
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    active = [route for route in routes if route.active]
    if active:
        return active[0].alias
    return "default"


def render_shell_env(
    config: GatewayConfig,
    *,
    model: str | None = None,
    fish: bool = False,
) -> str:
    """Render shell exports so OpenAI and Anthropic SDKs use the local gateway."""
    pairs: list[tuple[str, str]] = [
        ("OPENAI_BASE_URL", config.openai_base_url),
        ("OPENAI_API_KEY", config.api_key),
        ("ANTHROPIC_BASE_URL", config.anthropic_base_url),
        ("ANTHROPIC_AUTH_TOKEN", config.api_key),
        ("LAUNCHPAD_API_KEY", config.api_key),
    ]
    if model and model.strip():
        pairs.append(("ANTHROPIC_MODEL", model.strip()))
        pairs.append(("OPENAI_MODEL", model.strip()))
    if fish:
        return "\n".join(f"set -gx {k} {shlex.quote(v)}" for k, v in pairs)
    return "\n".join(f"export {k}={shlex.quote(v)}" for k, v in pairs)


def _connect_claude_code(
    config: GatewayConfig,
    routes: list[GatewayRoute],
    *,
    model: str | None = None,
    apply: bool = False,
    home: Path | None = None,
) -> ConnectResult:
    alias = _default_alias(routes, model)
    base_home = home or user_home()
    settings_path = base_home / ".claude" / "settings.json"
    env_block = {
        "ANTHROPIC_BASE_URL": config.anthropic_base_url,
        "ANTHROPIC_AUTH_TOKEN": config.api_key,
        "ANTHROPIC_MODEL": alias,
    }
    if apply:
        existing = load_jsonc_object_with_backup(settings_path, label="Claude Code settings")
        env_section = existing.get("env")
        if not isinstance(env_section, dict):
            env_section = {}
        env_section.update(env_block)
        existing["env"] = env_section
        write_json_with_backup(settings_path, existing, indent=2, mode=0o600)
    snippet = (
        f"ANTHROPIC_BASE_URL={shlex.quote(config.anthropic_base_url)} "
        f"ANTHROPIC_AUTH_TOKEN={shlex.quote(config.api_key)} "
        f"claude --model {shlex.quote(alias)}"
    )
    if apply:
        instructions = f"Updated {settings_path} to route Claude Code through {config.anthropic_base_url} (model={alias})."
    else:
        instructions = (
            f"Run Claude Code against Launchpad:\n  {snippet}\n\n"
            f"Or persist to {settings_path} with:\n  launchpad connect claude-code --model {alias} --apply"
        )
    return ConnectResult(
        client="claude-code",
        applied=apply,
        config_path=settings_path if apply else None,
        instructions=instructions,
    )


def _connect_opencode(
    config: GatewayConfig,
    routes: list[GatewayRoute],
    *,
    model: str | None = None,
    apply: bool = False,
    home: Path | None = None,
) -> ConnectResult:
    del model
    base_home = home or user_home()
    json_path = base_home / ".config" / "opencode" / "opencode.json"
    jsonc_path = base_home / ".config" / "opencode" / "opencode.jsonc"
    config_path = json_path if json_path.exists() or not jsonc_path.exists() else jsonc_path
    active = [route for route in routes if route.active]
    models_map: dict[str, Any] = {}
    for route in active:
        entry: dict[str, Any] = {
            "name": route.display_name or route.alias,
            "tool_call": route.verified_tools,
            "reasoning": route.reasoning_enabled,
        }
        if route.context_limit:
            entry["limit"] = {
                "context": route.context_limit,
                "output": route.output_limit or min(32_768, max(1, route.context_limit // 4)),
            }
        if route.verified_vision:
            entry["modalities"] = {"input": ["text", "image"], "output": ["text"]}
        models_map[route.alias] = entry
    if not models_map:
        models_map["default"] = {"name": "Launchpad Default"}

    provider_block = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "LLM Launchpad (local gateway)",
        "options": {
            "baseURL": config.openai_base_url,
            "apiKey": config.api_key,
        },
        "models": models_map,
    }
    if apply:
        existing: dict[str, Any] = load_jsonc_object_with_backup(config_path, label="OpenCode config")
        if not existing:
            existing = {"$schema": "https://opencode.ai/config.json"}
        providers = existing.get("provider")
        if not isinstance(providers, dict):
            providers = {}
        providers["llm-launchpad"] = provider_block
        existing["provider"] = providers
        write_json_with_backup(config_path, existing, indent=2, mode=0o600)
        instructions = (
            f"Updated {config_path} with permanent gateway provider 'llm-launchpad' "
            f"({len(models_map)} model{'s' if len(models_map) != 1 else ''})."
        )
    else:
        instructions = (
            f"Add this provider to {config_path} (or pass --apply):\n"
            + json.dumps({"provider": {"llm-launchpad": provider_block}}, indent=2)
        )
    return ConnectResult(
        client="opencode",
        applied=apply,
        config_path=config_path if apply else None,
        instructions=instructions,
    )


def _connect_codex(
    config: GatewayConfig,
    routes: list[GatewayRoute],
    *,
    model: str | None = None,
    apply: bool = False,
    home: Path | None = None,
) -> ConnectResult:
    alias = _default_alias(routes, model)
    base_home = home or user_home()
    config_path = base_home / ".codex" / "config.toml"
    marker_begin = "# >>> llm-launchpad gateway >>>"
    marker_end = "# <<< llm-launchpad gateway <<<"
    block = (
        f"{marker_begin}\n"
        "[model_providers.launchpad]\n"
        'name = "LLM Launchpad"\n'
        f'base_url = "{config.openai_base_url}"\n'
        'env_key = "LAUNCHPAD_API_KEY"\n'
        'wire_api = "responses"\n'
        f"{marker_end}\n"
    )
    if apply:
        current = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
        if marker_begin in current and marker_end in current:
            begin_idx = current.index(marker_begin)
            end_idx = current.index(marker_end, begin_idx)
            head = current[:begin_idx]
            tail = current[end_idx + len(marker_end) :].lstrip("\n")
            updated = head.rstrip("\n") + ("\n\n" if head.strip() else "") + block + ("\n" + tail if tail else "")
        elif marker_begin in current or marker_end in current:
            raise ValueError(
                f"Malformed llm-launchpad marker block in {config_path}; fix or remove the partial marker before applying."
            )
        else:
            updated = current.rstrip("\n") + ("\n\n" if current.strip() else "") + block
        write_text_with_backup(config_path, updated, mode=0o600)
        instructions = (
            f"Updated {config_path}. Launch Codex with:\n"
            f"  LAUNCHPAD_API_KEY={shlex.quote(config.api_key)} codex -c model_provider=launchpad -m {shlex.quote(alias)}"
        )
    else:
        instructions = (
            f"Add to {config_path} (or pass --apply):\n\n{block}\n"
            f"Then run:\n"
            f"  LAUNCHPAD_API_KEY={shlex.quote(config.api_key)} codex -c model_provider=launchpad -m {shlex.quote(alias)}"
        )
    return ConnectResult(
        client="codex",
        applied=apply,
        config_path=config_path if apply else None,
        instructions=instructions,
    )


def _connect_aider(
    config: GatewayConfig,
    routes: list[GatewayRoute],
    *,
    model: str | None = None,
    apply: bool = False,
    home: Path | None = None,
) -> ConnectResult:
    alias = _default_alias(routes, model)
    base_home = home or user_home()
    config_path = base_home / ".aider.conf.yml"
    marker_begin = "# >>> llm-launchpad gateway >>>"
    marker_end = "# <<< llm-launchpad gateway <<<"
    block = (
        f"{marker_begin}\n"
        f"openai-api-base: {config.openai_base_url}\n"
        f"openai-api-key: {config.api_key}\n"
        f"model: openai/{alias}\n"
        f"{marker_end}\n"
    )
    if apply:
        current = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
        if marker_begin in current and marker_end in current:
            begin_idx = current.index(marker_begin)
            end_idx = current.index(marker_end, begin_idx)
            head = current[:begin_idx]
            tail = current[end_idx + len(marker_end) :].lstrip("\n")
            updated = head.rstrip("\n") + ("\n\n" if head.strip() else "") + block + ("\n" + tail if tail else "")
        elif marker_begin in current or marker_end in current:
            raise ValueError(
                f"Malformed llm-launchpad marker block in {config_path}; fix or remove the partial marker before applying."
            )
        else:
            updated = current.rstrip("\n") + ("\n\n" if current.strip() else "") + block
        write_text_with_backup(config_path, updated, mode=0o600)
        instructions = (
            f"Updated {config_path} to route Aider through {config.openai_base_url} (model=openai/{alias}).\n"
            f"Run: aider"
        )
    else:
        instructions = (
            "Run Aider against Launchpad:\n"
            f"  OPENAI_API_BASE={shlex.quote(config.openai_base_url)} "
            f"OPENAI_API_KEY={shlex.quote(config.api_key)} "
            f"aider --model openai/{shlex.quote(alias)}\n\n"
            f"Or persist to {config_path} with:\n  launchpad connect aider --model {alias} --apply"
        )
    return ConnectResult(
        client="aider",
        applied=apply,
        config_path=config_path if apply else None,
        instructions=instructions,
    )


def _connect_generic_openai(
    client: str,
    config: GatewayConfig,
    routes: list[GatewayRoute],
    *,
    model: str | None = None,
    apply: bool = False,
    home: Path | None = None,
) -> ConnectResult:
    del apply, home
    alias = _default_alias(routes, model)
    instructions = (
        f"Configure {client} with OpenAI-compatible settings (permanent across deploys):\n"
        f"  Base URL: {config.openai_base_url}\n"
        f"  API Key:  {config.api_key}\n"
        f"  Model:    {alias}"
    )
    return ConnectResult(client=client, applied=False, config_path=None, instructions=instructions)


def connect_client(
    client: str,
    config: GatewayConfig,
    routes: list[GatewayRoute],
    *,
    model: str | None = None,
    apply: bool = False,
    home: Path | None = None,
) -> ConnectResult:
    """Configure or print connection instructions for a named developer client."""
    normalized = client.strip().lower()
    if normalized == "claude-code":
        return _connect_claude_code(config, routes, model=model, apply=apply, home=home)
    if normalized == "opencode":
        return _connect_opencode(config, routes, model=model, apply=apply, home=home)
    if normalized == "codex":
        return _connect_codex(config, routes, model=model, apply=apply, home=home)
    if normalized == "aider":
        return _connect_aider(config, routes, model=model, apply=apply, home=home)
    if normalized in {"cursor", "cline"}:
        return _connect_generic_openai(normalized, config, routes, model=model, apply=apply, home=home)
    if normalized == "env":
        return ConnectResult(
            client="env",
            applied=False,
            config_path=None,
            instructions=render_shell_env(config, model=model),
        )
    supported = ", ".join(SUPPORTED_CLIENTS)
    raise ValueError(f"Unknown client {client!r}. Supported clients: {supported}")

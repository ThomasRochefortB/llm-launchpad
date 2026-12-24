"""Unified declarative DeploySpec and launchpad.toml manifest loader."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import tomllib
from typing import Any

from ..core.naming import slugify_instance_name
from ..core.paths import global_manifest_path
from ..protocol.enums import VisionMode

DEFAULT_CONTEXT_TOKENS = 65_536
DEFAULT_CONCURRENCY = 4
DEFAULT_IDLE_SHUTDOWN_SECONDS = 3600
GLOBAL_MANIFEST_PATH = global_manifest_path()
LOCAL_MANIFEST_NAME = "launchpad.toml"


def parse_duration_seconds(raw: str | int | None, *, default: int = DEFAULT_IDLE_SHUTDOWN_SECONDS) -> int:
    """Parse ``45m``, ``2h``, ``3600``, or ``off`` into whole seconds."""
    if raw is None:
        return default
    if isinstance(raw, int):
        return max(0, raw)
    text = str(raw).strip().lower()
    if not text:
        return default
    if text in {"off", "none", "0", "false", "disabled"}:
        return 0
    if text.isdigit():
        return int(text)
    suffix = text[-1]
    body = text[:-1].strip()
    try:
        value = float(body)
    except ValueError as exc:
        raise ValueError(f"Invalid duration {raw!r}; expected e.g. '45m', '2h', '1800', or 'off'.") from exc
    if value < 0:
        raise ValueError("Duration must be non-negative.")
    multipliers = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if suffix not in multipliers:
        raise ValueError(f"Unknown duration unit in {raw!r}; use s, m, h, or d.")
    return int(round(value * multipliers[suffix]))


@dataclass(frozen=True)
class SshHostConfig:
    """Named BYO-SSH GPU host declared in launchpad.toml."""

    name: str
    target: str  # e.g. "user@gpu-box" or ssh config alias
    port: int = 22
    identity_file: str | None = None
    cache_dir: str = "/var/cache/llm-launchpad"
    docker_bin: str = "docker"
    remote_port: int = 8000
    gpu_ids: str | None = None


@dataclass(frozen=True)
class ExternalUpstreamConfig:
    """Existing OpenAI-compatible upstream (Ollama, LAN server, OpenRouter, etc.)."""

    name: str
    base_url: str
    model: str
    api_key: str = ""
    api_key_env: str | None = None
    display_name: str = ""
    context_limit: int | None = None
    verified_tools: bool = True
    verified_vision: bool = False
    reasoning_enabled: bool = False


@dataclass(frozen=True)
class AliasConfig:
    """Logical gateway alias declared in launchpad.toml (e.g. coder -> target)."""

    name: str
    target: str
    fallback_aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeploySpec:
    """Single immutable specification of what model and constraints a developer wants served."""

    repo_id: str
    alias: str = ""
    engine: str = "auto"  # "auto" | "llamacpp" | "vllm"
    quant: str | None = None
    revision: str | None = None
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    concurrency: int = DEFAULT_CONCURRENCY
    vision: VisionMode = VisionMode.AUTO
    tool_call_parser: str | None = None
    reasoning_parser: str | None = None
    providers: tuple[str, ...] = ("any",)
    gpu_type: str | None = None
    gpu_count: int | None = None
    max_hourly_usd: float | None = None
    max_spend_usd: float | None = None
    idle_shutdown_seconds: int = DEFAULT_IDLE_SHUTDOWN_SECONDS
    runtime_image: str | None = None
    strict_arch: bool = False
    server_args: str | None = None
    trust_remote_code: bool = False
    verify_tools: bool = True
    fallback_aliases: tuple[str, ...] = ()
    gpu_ids: str | None = None
    spot: bool = False
    prime_volume: str | None = None

    def resolved_alias(self) -> str:
        if self.alias.strip():
            return slugify_instance_name(self.alias.strip())
        tail = self.repo_id.strip().rsplit("/", 1)[-1]
        for suffix in ("-GGUF", "-gguf", "-Instruct", "-instruct", "-FP8", "-fp8"):
            if tail.endswith(suffix) and len(tail) > len(suffix) + 2:
                tail = tail[: -len(suffix)]
        return slugify_instance_name(tail) or "model"


@dataclass(frozen=True)
class LaunchpadManifest:
    """Merged defaults, BYO-SSH hosts, external upstreams, aliases, and model profiles."""

    default_providers: tuple[str, ...] = ("any",)
    default_idle_shutdown_seconds: int = DEFAULT_IDLE_SHUTDOWN_SECONDS
    default_max_spend_usd: float | None = None
    default_max_hourly_usd: float | None = None
    default_context_tokens: int = DEFAULT_CONTEXT_TOKENS
    default_concurrency: int = DEFAULT_CONCURRENCY
    ssh_hosts: dict[str, SshHostConfig] = field(default_factory=dict)
    upstreams: dict[str, ExternalUpstreamConfig] = field(default_factory=dict)
    aliases: dict[str, AliasConfig] = field(default_factory=dict)
    models: dict[str, DeploySpec] = field(default_factory=dict)
    source_paths: tuple[Path, ...] = ()


def _parse_providers(raw: Any, fallback: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None:
        return fallback
    if isinstance(raw, str):
        cleaned = [part.strip() for part in raw.split(",") if part.strip()]
        return tuple(cleaned) if cleaned else fallback
    if isinstance(raw, list):
        cleaned = [str(item).strip() for item in raw if str(item).strip()]
        return tuple(cleaned) if cleaned else fallback
    return fallback


def _merge_manifest_dict(base: LaunchpadManifest, data: dict[str, Any], path: Path) -> LaunchpadManifest:
    raw_defaults = data.get("defaults")
    defaults: dict[str, Any] = raw_defaults if isinstance(raw_defaults, dict) else {}
    default_providers = _parse_providers(defaults.get("provider") or defaults.get("providers"), base.default_providers)
    default_idle = parse_duration_seconds(
        defaults.get("idle_shutdown"),
        default=base.default_idle_shutdown_seconds,
    )
    raw_spend = defaults.get("max_spend_usd")
    default_spend = float(raw_spend) if isinstance(raw_spend, (int, float)) else base.default_max_spend_usd
    raw_hourly = defaults.get("max_hourly_usd")
    default_hourly = float(raw_hourly) if isinstance(raw_hourly, (int, float)) else base.default_max_hourly_usd
    raw_ctx = defaults.get("context")
    default_ctx = int(raw_ctx) if isinstance(raw_ctx, int) and raw_ctx > 0 else base.default_context_tokens
    raw_conc = defaults.get("concurrency")
    default_conc = int(raw_conc) if isinstance(raw_conc, int) and raw_conc > 0 else base.default_concurrency

    ssh_hosts = dict(base.ssh_hosts)
    raw_providers = data.get("providers")
    providers_section: dict[str, Any] = raw_providers if isinstance(raw_providers, dict) else {}
    raw_ssh = providers_section.get("ssh")
    ssh_section: dict[str, Any] = raw_ssh if isinstance(raw_ssh, dict) else {}
    for host_name, host_cfg in ssh_section.items():
        if not isinstance(host_cfg, dict):
            continue
        target = str(host_cfg.get("host") or host_cfg.get("target") or host_name).strip()
        if not target:
            continue
        ssh_hosts[host_name] = SshHostConfig(
            name=host_name,
            target=target,
            port=int(host_cfg.get("port") or 22),
            identity_file=str(host_cfg["identity_file"]).strip() if host_cfg.get("identity_file") else None,
            cache_dir=str(host_cfg.get("cache_dir") or "/var/cache/llm-launchpad").strip(),
            docker_bin=str(host_cfg.get("docker_bin") or "docker").strip(),
            remote_port=int(host_cfg.get("remote_port") or 8000),
            gpu_ids=str(host_cfg["gpu_ids"]).strip() if host_cfg.get("gpu_ids") else None,
        )

    upstreams = dict(base.upstreams)
    raw_upstreams = data.get("upstreams")
    upstreams_section: dict[str, Any] = raw_upstreams if isinstance(raw_upstreams, dict) else {}
    for up_name, up_cfg in upstreams_section.items():
        if not isinstance(up_cfg, dict):
            continue
        base_url = str(up_cfg.get("base_url") or up_cfg.get("url") or "").strip()
        model = str(up_cfg.get("model") or up_name).strip()
        if not base_url:
            continue
        raw_ctx_up = up_cfg.get("context")
        upstreams[up_name] = ExternalUpstreamConfig(
            name=up_name,
            base_url=base_url,
            model=model,
            api_key=str(up_cfg.get("api_key") or "").strip(),
            api_key_env=str(up_cfg["api_key_env"]).strip() if up_cfg.get("api_key_env") else None,
            display_name=str(up_cfg.get("display_name") or model).strip(),
            context_limit=int(raw_ctx_up) if isinstance(raw_ctx_up, int) and raw_ctx_up > 0 else None,
            verified_tools=bool(up_cfg.get("tools", True)),
            verified_vision=bool(up_cfg.get("vision", False)),
            reasoning_enabled=bool(up_cfg.get("reasoning", False)),
        )

    aliases = dict(base.aliases)
    raw_aliases = data.get("aliases")
    aliases_section: dict[str, Any] = raw_aliases if isinstance(raw_aliases, dict) else {}
    for alias_name, alias_val in aliases_section.items():
        if isinstance(alias_val, str) and alias_val.strip():
            aliases[alias_name] = AliasConfig(name=alias_name, target=alias_val.strip())
        elif isinstance(alias_val, dict):
            target = str(alias_val.get("target") or "").strip()
            if not target:
                continue
            fallbacks = _parse_providers(alias_val.get("fallback") or alias_val.get("fallbacks"), ())
            aliases[alias_name] = AliasConfig(name=alias_name, target=target, fallback_aliases=fallbacks)

    models = dict(base.models)
    raw_models = data.get("models")
    models_section: dict[str, Any] = raw_models if isinstance(raw_models, dict) else {}
    for alias, entry in models_section.items():
        if not isinstance(entry, dict):
            continue
        repo = str(entry.get("repo") or entry.get("repo_id") or entry.get("model") or "").strip()
        if not repo:
            continue
        vision_raw = str(entry.get("vision") or "auto").strip().lower()
        vision_mode = VisionMode(vision_raw) if vision_raw in {"auto", "on", "off"} else VisionMode.AUTO
        models[alias] = DeploySpec(
            repo_id=repo,
            alias=alias,
            engine=str(entry.get("engine") or "auto").strip().lower(),
            quant=str(entry["quant"]).strip() if entry.get("quant") else None,
            revision=str(entry["revision"]).strip() if entry.get("revision") else None,
            context_tokens=int(entry.get("context") or default_ctx),
            concurrency=int(entry.get("concurrency") or default_conc),
            vision=vision_mode,
            tool_call_parser=str(entry["tool_call_parser"]).strip() if entry.get("tool_call_parser") else None,
            reasoning_parser=str(entry["reasoning_parser"]).strip() if entry.get("reasoning_parser") else None,
            providers=_parse_providers(entry.get("provider") or entry.get("providers"), default_providers),
            gpu_type=str(entry["gpu"]).strip() if entry.get("gpu") else None,
            gpu_count=int(entry["gpu_count"]) if isinstance(entry.get("gpu_count"), int) else None,
            spot=entry.get("spot") is True,
            prime_volume=entry.get("prime_volume"),
            max_hourly_usd=float(entry["max_hourly_usd"]) if isinstance(entry.get("max_hourly_usd"), (int, float)) else default_hourly,
            max_spend_usd=float(entry["max_spend_usd"]) if isinstance(entry.get("max_spend_usd"), (int, float)) else default_spend,
            idle_shutdown_seconds=parse_duration_seconds(entry.get("idle_shutdown"), default=default_idle),
            runtime_image=str(entry["runtime_image"]).strip() if entry.get("runtime_image") else None,
            strict_arch=bool(entry.get("strict_arch", False)),
            server_args=str(entry["server_args"]).strip() if entry.get("server_args") else None,
            trust_remote_code=bool(entry.get("trust_remote_code", False)),
            fallback_aliases=_parse_providers(entry.get("fallback") or entry.get("fallbacks"), ()),
            gpu_ids=str(entry["gpu_ids"]).strip() if entry.get("gpu_ids") else None,
        )

    return LaunchpadManifest(
        default_providers=default_providers,
        default_idle_shutdown_seconds=default_idle,
        default_max_spend_usd=default_spend,
        default_max_hourly_usd=default_hourly,
        default_context_tokens=default_ctx,
        default_concurrency=default_conc,
        ssh_hosts=ssh_hosts,
        upstreams=upstreams,
        aliases=aliases,
        models=models,
        source_paths=(*base.source_paths, path),
    )


def load_launchpad_manifest(
    *,
    cwd: Path | None = None,
    global_path: Path | None = None,
    explicit_path: Path | None = None,
    trust_local: bool = False,
) -> LaunchpadManifest:
    """Load global settings and only explicitly selected, trusted project files.

    Project files can name environment secrets and upstream hosts. The process
    working directory alone never grants permission to load a project.
    """
    manifest = LaunchpadManifest()
    candidates: list[Path] = []
    gpath = global_path if global_path is not None else GLOBAL_MANIFEST_PATH
    if gpath.exists():
        candidates.append(gpath)
    if trust_local and explicit_path is None:
        lpath = (cwd or Path.cwd()) / LOCAL_MANIFEST_NAME
        if lpath.exists() and lpath != gpath:
            candidates.append(lpath)
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(f"Manifest not found: {explicit_path}")
        if explicit_path not in candidates:
            candidates.append(explicit_path)

    for path in candidates:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            manifest = _merge_manifest_dict(manifest, raw, path)
    return manifest


def resolve_spec_target(
    target: str,
    manifest: LaunchpadManifest,
    **overrides: Any,
) -> DeploySpec:
    """Resolve a profile name, built-in preset, or arbitrary HF repo into a DeploySpec."""
    from ..presets import PRESETS

    cleaned = target.strip()
    if cleaned in manifest.models:
        base = manifest.models[cleaned]
    elif cleaned in PRESETS:
        preset = PRESETS[cleaned]
        base = DeploySpec(
            repo_id=str(preset["repo_id"]),
            alias=cleaned,
            engine="llamacpp",
            quant=preset.get("quant"),
            revision=preset.get("revision"),
            context_tokens=manifest.default_context_tokens,
            concurrency=manifest.default_concurrency,
            providers=manifest.default_providers,
            max_hourly_usd=manifest.default_max_hourly_usd,
            max_spend_usd=manifest.default_max_spend_usd,
            idle_shutdown_seconds=manifest.default_idle_shutdown_seconds,
        )
    else:
        base = DeploySpec(
            repo_id=cleaned,
            context_tokens=manifest.default_context_tokens,
            concurrency=manifest.default_concurrency,
            providers=manifest.default_providers,
            max_hourly_usd=manifest.default_max_hourly_usd,
            max_spend_usd=manifest.default_max_spend_usd,
            idle_shutdown_seconds=manifest.default_idle_shutdown_seconds,
        )

    valid_overrides = {key: value for key, value in overrides.items() if value is not None}
    spec = replace(base, **valid_overrides)
    if (spec.spot or spec.prime_volume) and spec.providers != ("prime",):
        raise ValueError("Spot capacity and sandbox volumes require --provider prime.")
    return spec

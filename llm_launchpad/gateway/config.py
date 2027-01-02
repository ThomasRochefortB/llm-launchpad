"""Persistent local configuration for the Launchpad token gateway daemon."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from ipaddress import ip_address
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any

from ..core.config import SETTINGS_DIR
from ..core.json_store import write_json_atomic

DEFAULT_GATEWAY_HOST = "127.0.0.1"
DEFAULT_GATEWAY_PORT = 4100
DEFAULT_CLIENT_MAX_SIZE = 64 * 1024 * 1024
GATEWAY_CONFIG_PATH = SETTINGS_DIR / "gateway.json"
GATEWAY_DB_PATH = SETTINGS_DIR / "gateway.db"


class GatewayConfigError(RuntimeError):
    """Raised when the persisted gateway config exists but cannot be trusted."""


def validate_bind_host(host: str, *, allow_remote: bool = False) -> None:
    """Require explicit consent for a network-accessible plaintext gateway."""
    if host == "localhost":
        return
    try:
        addr = ip_address(host)
    except ValueError:
        raise ValueError("Gateway host must be localhost or an IP address.") from None
    if "%" in host:
        raise ValueError("Gateway host cannot contain a zone identifier.")
    if not addr.is_loopback and not allow_remote:
        raise ValueError("Non-loopback HTTP requires --allow-remote. Use a trusted network or an SSH tunnel.")


@dataclass(frozen=True)
class GatewayConfig:
    """Stable loopback address and static local bearer token for the gateway."""

    host: str = DEFAULT_GATEWAY_HOST
    port: int = DEFAULT_GATEWAY_PORT
    api_key: str = ""
    pid: int | None = None
    started_at: float | None = None
    client_max_size: int = DEFAULT_CLIENT_MAX_SIZE

    @property
    def base_url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    @property
    def openai_base_url(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def anthropic_base_url(self) -> str:
        return self.base_url

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GatewayConfig:
        host = str(payload.get("host") or DEFAULT_GATEWAY_HOST).strip() or DEFAULT_GATEWAY_HOST
        raw_port = payload.get("port")
        try:
            port = int(raw_port) if raw_port is not None else DEFAULT_GATEWAY_PORT
        except (TypeError, ValueError):
            port = DEFAULT_GATEWAY_PORT
        if not 1 <= port <= 65535:
            port = DEFAULT_GATEWAY_PORT
        api_key = str(payload.get("api_key") or "").strip()
        raw_pid = payload.get("pid")
        pid = int(raw_pid) if isinstance(raw_pid, int) and raw_pid > 0 else None
        raw_started = payload.get("started_at")
        started_at = float(raw_started) if isinstance(raw_started, (int, float)) else None
        raw_max_size = payload.get("client_max_size")
        try:
            client_max_size = (
                int(raw_max_size) if raw_max_size is not None else DEFAULT_CLIENT_MAX_SIZE
            )
        except (TypeError, ValueError):
            client_max_size = DEFAULT_CLIENT_MAX_SIZE
        if client_max_size <= 0:
            client_max_size = DEFAULT_CLIENT_MAX_SIZE
        return cls(
            host=host,
            port=port,
            api_key=api_key,
            pid=pid,
            started_at=started_at,
            client_max_size=client_max_size,
        )


def _config_path(path: Path | None) -> Path:
    return GATEWAY_CONFIG_PATH if path is None else path


def load_gateway_config(path: Path | None = None) -> GatewayConfig | None:
    """Read the persisted gateway config, returning None only when the file is absent.

    A present but corrupt config raises :class:`GatewayConfigError` instead of
    being treated as absent: otherwise callers would silently mint a new bearer
    token and disconnect every already-configured client.
    """
    target = _config_path(path)
    if not target.exists():
        return None
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise GatewayConfigError(
            f"Gateway config {target} is unreadable or corrupt ({exc}). Refusing to replace it because "
            "that would rotate the local API key."
        ) from exc
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise GatewayConfigError(
            f"Gateway config {target} is corrupt and not valid JSON ({exc}). Refusing to "
            "overwrite it because that would rotate the local API key; repair or remove the file manually."
        ) from exc
    if not isinstance(raw, dict):
        raise GatewayConfigError(
            f"Gateway config {target} is corrupt: expected a JSON object. Refusing to overwrite it "
            "because that would rotate the local API key."
        )
    config = GatewayConfig.from_dict(raw)
    if not config.api_key:
        raise GatewayConfigError(
            f"Gateway config {target} is corrupt: missing api_key. Refusing to generate a replacement "
            "automatically because that would invalidate configured clients; restore the key or remove the file."
        )
    return config


def save_gateway_config(config: GatewayConfig, path: Path | None = None) -> Path:
    """Persist gateway config with owner-only permissions (contains local bearer key)."""
    target = _config_path(path)
    write_json_atomic(target, config.to_dict(), indent=2)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def ensure_gateway_config(
    *,
    host: str | None = None,
    port: int | None = None,
    path: Path | None = None,
) -> GatewayConfig:
    """Load or initialize the local gateway config with a stable random bearer token."""
    existing = load_gateway_config(path)
    if existing is not None and not existing.api_key:
        target = _config_path(path)
        raise GatewayConfigError(
            f"Gateway config {target} has no api_key. Refusing to generate a replacement "
            "automatically because that would invalidate configured clients; restore the key or remove the file."
        )
    resolved_host = (host or (existing.host if existing else DEFAULT_GATEWAY_HOST)).strip() or DEFAULT_GATEWAY_HOST
    resolved_port = port if port is not None else (existing.port if existing else DEFAULT_GATEWAY_PORT)
    api_key = existing.api_key if existing is not None else f"llp-{secrets.token_urlsafe(24)}"
    updated = GatewayConfig(
        host=resolved_host,
        port=resolved_port,
        api_key=api_key,
        pid=existing.pid if existing else None,
        started_at=existing.started_at if existing else None,
        client_max_size=existing.client_max_size if existing else DEFAULT_CLIENT_MAX_SIZE,
    )
    if existing != updated:
        save_gateway_config(updated, path)
    return updated


def record_gateway_process(
    config: GatewayConfig,
    *,
    pid: int | None,
    path: Path | None = None,
) -> GatewayConfig:
    """Update the persisted PID and start timestamp for the running daemon."""
    updated = GatewayConfig(
        host=config.host,
        port=config.port,
        api_key=config.api_key,
        pid=pid,
        started_at=time.time() if pid is not None else None,
        client_max_size=config.client_max_size,
    )
    save_gateway_config(updated, path)
    return updated

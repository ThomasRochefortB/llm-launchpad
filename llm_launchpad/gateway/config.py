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
GATEWAY_CONFIG_PATH = SETTINGS_DIR / "gateway.json"
GATEWAY_DB_PATH = SETTINGS_DIR / "gateway.db"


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
        return cls(
            host=host,
            port=port,
            api_key=api_key,
            pid=pid,
            started_at=started_at,
        )


def _config_path(path: Path | None) -> Path:
    return GATEWAY_CONFIG_PATH if path is None else path


def load_gateway_config(path: Path | None = None) -> GatewayConfig | None:
    """Read the persisted gateway config, returning None if absent or corrupt."""
    target = _config_path(path)
    if not target.exists():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return GatewayConfig.from_dict(raw)
    except Exception:
        return None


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
    resolved_host = (host or (existing.host if existing else DEFAULT_GATEWAY_HOST)).strip() or DEFAULT_GATEWAY_HOST
    resolved_port = port if port is not None else (existing.port if existing else DEFAULT_GATEWAY_PORT)
    api_key = (existing.api_key if existing and existing.api_key else "") or f"llp-{secrets.token_urlsafe(24)}"
    updated = GatewayConfig(
        host=resolved_host,
        port=resolved_port,
        api_key=api_key,
        pid=existing.pid if existing else None,
        started_at=existing.started_at if existing else None,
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
    )
    save_gateway_config(updated, path)
    return updated

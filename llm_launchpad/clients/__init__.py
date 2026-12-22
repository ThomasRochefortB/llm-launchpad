"""Client connectors for coding agents and developer tools."""

from .connectors import (
    SUPPORTED_CLIENTS,
    ConnectResult,
    connect_client,
    render_shell_env,
)

__all__ = [
    "SUPPORTED_CLIENTS",
    "ConnectResult",
    "connect_client",
    "render_shell_env",
]

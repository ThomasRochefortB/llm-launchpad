"""Detached local daemon lifecycle and systemd/launchd service generators."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from aiohttp import web
import requests

from ..core.config import SETTINGS_DIR
from .config import (
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_PORT,
    GatewayConfig,
    ensure_gateway_config,
    load_gateway_config,
    record_gateway_process,
    validate_bind_host,
)
from .server import GatewayServer
from .store import GatewayStore

GATEWAY_LOG_PATH = SETTINGS_DIR / "logs" / "gateway.log"


def probe_gateway_health(config: GatewayConfig, *, timeout: float = 1.5) -> dict[str, Any] | None:
    """Return health JSON if the gateway is responding on its configured port."""
    try:
        response = requests.get(f"{config.base_url}/_launchpad/health", timeout=timeout, allow_redirects=False)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, dict) and data.get("status") == "ok":
                return data
    except Exception:
        return None
    return None


def fetch_gateway_status(config: GatewayConfig, *, timeout: float = 2.0) -> dict[str, Any] | None:
    """Fetch full route & telemetry status from a running local gateway."""
    try:
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        response = requests.get(f"{config.base_url}/_launchpad/status", headers=headers, timeout=timeout, allow_redirects=False)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, dict):
                return data
    except Exception:
        return None
    return None


def is_pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_gateway_daemon(
    *,
    host: str | None = None,
    port: int | None = None,
    config_path: Path | None = None,
    db_path: Path | None = None,
    wait_seconds: float = 5.0,
    allow_remote: bool = False,
) -> GatewayConfig:
    """Start the local gateway in a detached session if not already healthy."""
    if host is not None:
        validate_bind_host(host, allow_remote=allow_remote)
    cfg = ensure_gateway_config(host=host, port=port, path=config_path)
    validate_bind_host(cfg.host, allow_remote=allow_remote)
    if probe_gateway_health(cfg) is not None:
        return cfg

    GATEWAY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "llm_launchpad.gateway.daemon",
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
    ]
    if allow_remote:
        cmd.append("--allow-remote")
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    if db_path is not None:
        cmd.extend(["--db", str(db_path)])

    with GATEWAY_LOG_PATH.open("a", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=log_handle,
            close_fds=True,
            start_new_session=True,
        )

    deadline = time.monotonic() + max(0.5, wait_seconds)
    while time.monotonic() < deadline:
        if probe_gateway_health(cfg, timeout=0.5) is not None:
            return load_gateway_config(config_path) or record_gateway_process(cfg, pid=proc.pid, path=config_path)
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError(
        f"Local gateway failed to start on {cfg.base_url}. Check {GATEWAY_LOG_PATH}."
    )


def stop_gateway_daemon(*, config_path: Path | None = None, wait_seconds: float = 5.0) -> bool:
    """Stop a running detached gateway daemon cleanly via SIGTERM."""
    cfg = load_gateway_config(config_path)
    if cfg is None or cfg.pid is None:
        return False
    if not is_pid_alive(cfg.pid):
        record_gateway_process(cfg, pid=None, path=config_path)
        return False
    try:
        os.kill(cfg.pid, signal.SIGTERM)
    except OSError:
        record_gateway_process(cfg, pid=None, path=config_path)
        return False
    deadline = time.monotonic() + max(0.5, wait_seconds)
    while time.monotonic() < deadline:
        if not is_pid_alive(cfg.pid):
            break
        time.sleep(0.1)
    record_gateway_process(cfg, pid=None, path=config_path)
    return True


def render_systemd_service(config: GatewayConfig) -> str:
    """Render a user-level systemd unit for running the gateway permanently."""
    validate_bind_host(config.host)
    return (
        "[Unit]\n"
        "Description=LLM-Launchpad Local OpenAI & Anthropic Token Gateway\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        f"ExecStart={sys.executable} -m llm_launchpad.gateway.daemon --host {config.host} --port {config.port}\n"
        "Restart=on-failure\n"
        "RestartSec=2\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render_launchd_plist(config: GatewayConfig) -> str:
    """Render a macOS LaunchAgent plist for running the gateway permanently."""
    validate_bind_host(config.host)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n<dict>\n'
        "  <key>Label</key><string>dev.llm-launchpad.gateway</string>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        f"    <string>{sys.executable}</string>\n"
        "    <string>-m</string>\n"
        "    <string>llm_launchpad.gateway.daemon</string>\n"
        "    <string>--host</string>\n"
        f"    <string>{config.host}</string>\n"
        "    <string>--port</string>\n"
        f"    <string>{config.port}</string>\n"
        "  </array>\n"
        "  <key>RunAtLoad</key><true/>\n"
        "  <key>KeepAlive</key><true/>\n"
        "</dict>\n</plist>\n"
    )


async def run_gateway_foreground(
    *,
    host: str = DEFAULT_GATEWAY_HOST,
    port: int = DEFAULT_GATEWAY_PORT,
    config_path: Path | None = None,
    db_path: Path | None = None,
    allow_remote: bool = False,
) -> None:
    """Run the local gateway in the current process until SIGINT/SIGTERM."""
    validate_bind_host(host, allow_remote=allow_remote)
    cfg = ensure_gateway_config(host=host, port=port, path=config_path)
    cfg = record_gateway_process(cfg, pid=os.getpid(), path=config_path)
    store = GatewayStore(path=db_path)
    store.sync_from_connection_store()
    try:
        from ..engines.spec import load_launchpad_manifest

        store.sync_from_manifest(load_launchpad_manifest())
    except Exception:
        pass
    server = GatewayServer(cfg, store)
    app = server.build_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, cfg.host, cfg.port)
    await site.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass
    try:
        await stop_event.wait()
    finally:
        await runner.cleanup()
        record_gateway_process(cfg, pid=None, path=config_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the llm-launchpad local token gateway.")
    parser.add_argument("--host", default=DEFAULT_GATEWAY_HOST)
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=None)
    args = parser.parse_args(argv)
    asyncio.run(
        run_gateway_foreground(
            host=args.host,
            allow_remote=args.allow_remote,
            port=args.port,
            config_path=args.config,
            db_path=args.db,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Detached local daemon lifecycle and systemd/launchd service generators."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any

from aiohttp import web
import requests

from ..core.config import SETTINGS_DIR
from ..core.diagnostics import log_debug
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
_GATEWAY_DAEMON_COMMAND_MARKER = "llm_launchpad.gateway.daemon"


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


def _is_zombie_process(pid: int) -> bool:
    """Detect an exited process whose parent has not reaped it yet."""
    try:
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.is_file():
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            tail = raw.rsplit(")", 1)[-1].strip()
            return bool(tail) and tail[0] in {"Z", "X"}
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and result.stdout.strip().startswith(("Z", "X"))


def is_pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # The process exists but belongs to another user.
        return True
    except OSError:
        return False
    return not _is_zombie_process(pid)


def _read_process_command(pid: int) -> str | None:
    """Return the command line for ``pid`` when it can be inspected."""
    try:
        proc_cmdline = Path(f"/proc/{pid}/cmdline")
        if proc_cmdline.is_file():
            raw = proc_cmdline.read_bytes()
            if raw:
                return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    command = result.stdout.strip()
    return command or None


def _command_is_gateway(command: str) -> bool:
    """Match both the detached daemon module and foreground CLI proxy entrypoints."""
    if _GATEWAY_DAEMON_COMMAND_MARKER in command:
        return True
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    if not tokens:
        return False
    if not ("proxy" in tokens and "start" in tokens and ("--foreground" in tokens or "-f" in tokens)):
        return False
    first_name = Path(tokens[0]).name.lower()
    if first_name in {"launchpad", "llm-launchpad", "llm_launchpad"}:
        return True
    for token in tokens:
        name = Path(token).name.lower()
        if (
            token == "llm_launchpad.cli.main"
            or token.endswith("llm_launchpad/cli/main.py")
            or name in {"launchpad", "llm-launchpad"}
        ):
            return True
    return False


def _classify_gateway_pid(pid: int) -> str:
    """Return match, mismatch, unknown, or dead for a recorded gateway PID."""
    if not is_pid_alive(pid):
        return "dead"
    command = _read_process_command(pid)
    if not command:
        return "unknown"
    return "match" if _command_is_gateway(command) else "mismatch"


def is_gateway_daemon_pid(pid: int | None) -> bool:
    """Verify a recorded PID still belongs to a Launchpad gateway process."""
    if pid is None or pid <= 0:
        return False
    return _classify_gateway_pid(pid) == "match"


def _wait_for_pid_exit(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + max(0.05, timeout)
    while time.monotonic() < deadline:
        if not is_pid_alive(pid):
            return True
        time.sleep(0.05)
    return not is_pid_alive(pid)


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
            loaded = load_gateway_config(config_path)
            if loaded is not None and loaded.pid is not None:
                return loaded
            return record_gateway_process(loaded or cfg, pid=proc.pid, path=config_path)
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError(
        f"Local gateway failed to start on {cfg.base_url}. Check {GATEWAY_LOG_PATH}."
    )


def stop_gateway_daemon(*, config_path: Path | None = None, wait_seconds: float = 5.0) -> bool:
    """Stop a running detached gateway daemon cleanly, escalating to SIGKILL if needed.

    Returns True only after the recorded process has actually exited and the PID
    record has been cleared. An unrelated process that recycled the PID is never
    signalled.
    """
    cfg = load_gateway_config(config_path)
    if cfg is None or cfg.pid is None:
        return False
    pid = cfg.pid
    if not is_pid_alive(pid):
        record_gateway_process(cfg, pid=None, path=config_path)
        return False
    if not is_gateway_daemon_pid(pid):
        command = _read_process_command(pid)
        if not command:
            if not is_pid_alive(pid):
                record_gateway_process(cfg, pid=None, path=config_path)
                return False
            log_debug(
                f"Could not verify the command line for live gateway PID {pid}; keeping PID record"
            )
            return False
        if not _command_is_gateway(command):
            log_debug(
                f"Refusing to stop PID {pid}: command line does not match a Launchpad gateway daemon"
            )
            record_gateway_process(cfg, pid=None, path=config_path)
            return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        record_gateway_process(cfg, pid=None, path=config_path)
        return False
    except OSError as exc:
        log_debug(f"Failed to send SIGTERM to gateway daemon PID {pid}: {exc}")
        return False
    grace = max(0.5, wait_seconds)
    if not _wait_for_pid_exit(pid, grace):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            log_debug(f"Failed to send SIGKILL to gateway daemon PID {pid}: {exc}")
            return False
        if not _wait_for_pid_exit(pid, grace):
            log_debug(f"Gateway daemon PID {pid} is still alive after SIGKILL; keeping PID record")
            return False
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
    runner: web.AppRunner | None = None
    try:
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
        await stop_event.wait()
    finally:
        if runner is not None:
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

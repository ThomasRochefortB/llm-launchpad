"""Shared OpenSSH + Docker container driver for BYO-SSH, Prime, and Vast hosts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shlex
import socket
import subprocess

import requests

from ..core.vast_runtime import GpuDevice, GPU_INVENTORY_COMMAND, parse_gpu_inventory


class SshDriverError(RuntimeError):
    """Raised when an SSH or remote Docker command fails."""


def authenticated_endpoint_ready(base_url: str, key: str) -> bool:
    """Require both authenticated model discovery and rejection of anonymous chat."""
    if not key:
        return False
    try:
        with requests.Session() as session:
            session.trust_env = False
            models = session.get(
                f"{base_url}/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=3, allow_redirects=False,
            )
            if models.status_code != 200:
                return False
            anonymous = session.post(f"{base_url}/v1/chat/completions", json={}, timeout=3, allow_redirects=False)
    except requests.RequestException:
        return False
    if anonymous.status_code not in (401, 403):
        raise RuntimeError("Runtime did not reject anonymous inference. Check the runtime's API key support.")
    return True


@dataclass(frozen=True)
class SshTarget:
    """Connection parameters for any SSH-accessible GPU machine."""

    target: str  # e.g. "ubuntu@10.0.0.5" or an alias in ~/.ssh/config
    port: int = 22
    identity_file: str | None = None
    control_dir: Path | None = None
    docker_bin: str = "docker"


def pick_free_loopback_port() -> int:
    """Allocate an unused local TCP port on 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def is_loopback_port_open(port: int, *, timeout: float = 0.4) -> bool:
    """Return True when something is accepting TCP connections on 127.0.0.1:port."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


class SshContainerDriver:
    """Manage GPU discovery, env-file secrets, Docker containers, and tunnels over SSH."""

    def __init__(self, target: SshTarget) -> None:
        self.target = target

    @property
    def control_socket(self) -> Path | None:
        if self.target.control_dir is None:
            return None
        return self.target.control_dir / "control.sock"

    def base_ssh_args(self) -> list[str]:
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
        if self.target.port and self.target.port != 22:
            args.extend(["-p", str(self.target.port)])
        if self.target.identity_file:
            args.extend(["-i", str(Path(self.target.identity_file).expanduser()), "-o", "IdentitiesOnly=yes"])
        return args

    def run(self, remote_cmd: str, *, input_text: str | None = None, timeout: int = 60) -> str:
        cmd = [*self.base_ssh_args(), self.target.target, remote_cmd]
        try:
            proc = subprocess.run(
                cmd,
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SshDriverError(f"SSH command to {self.target.target} failed: {exc}") from None
        if proc.returncode != 0:
            streams = [
                stream.strip()
                for stream in (proc.stderr, proc.stdout)
                if isinstance(stream, str) and stream.strip()
            ]
            lines = [
                line.strip()
                for line in "\n".join(streams).splitlines()
                if line.strip()
            ]
            missing_lines = [
                line
                for line in lines
                if "no such container" in line.casefold() or "no such object" in line.casefold()
            ]
            if missing_lines:
                summary = missing_lines[-1][:240]
            else:
                summary = lines[-1][:240] if lines else f"exit code {proc.returncode}"
            raise SshDriverError(f"SSH command on {self.target.target} failed: {summary}")
        return proc.stdout

    def probe_gpus(self) -> tuple[GpuDevice, ...]:
        """Inventory remote NVIDIA GPUs via nvidia-smi."""
        output = self.run(GPU_INVENTORY_COMMAND, timeout=20)
        return parse_gpu_inventory(output)

    def start_container(
        self,
        *,
        container_name: str,
        image: str,
        environment: dict[str, str],
        volumes: list[tuple[str, str]],
        remote_bind_port: int,
        container_port: int = 8000,
        entrypoint: str | None = None,
        command: list[str] | None = None,
        gpu_ids: str | None = None,
    ) -> str:
        """Replace any prior container of the same name and launch the GPU serving runtime."""
        for key, value in environment.items():
            if not key.isidentifier() or not key.isascii() or "\n" in value or "\r" in value:
                raise ValueError("Invalid container environment entry.")
        body = "".join(f"{value}\n" for value in environment.values())
        docker = shlex.quote(self.target.docker_bin)
        name_q = shlex.quote(container_name)
        gpu_spec = f"device={gpu_ids.strip()}" if gpu_ids and gpu_ids.strip() else "all"
        args = [
            self.target.docker_bin,
            "run",
            "-d",
            "--rm",
            "--gpus",
            gpu_spec,
            "--ipc=host",
            "--name",
            container_name,
            "-p",
            f"127.0.0.1:{remote_bind_port}:{container_port}",
        ]
        # SSH stdin can be a socket, which Docker cannot reopen via /dev/stdin.
        # Read each value literally and fail before replacement on a short read.
        reads = ""
        for key in environment:
            reads += f"IFS= read -r {key} && export {key} || exit 1; "
            args.extend(["--env", key])
        for host_path, container_path in volumes:
            args.extend(["-v", f"{host_path}:{container_path}"])
        if entrypoint:
            args.extend(["--entrypoint", entrypoint])
        args.append(image)
        if command:
            args.extend(command)
        launch_cmd = reads + f"{docker} rm -f {name_q} </dev/null >/dev/null 2>&1 || true; " + shlex.join(args)
        return self.run(launch_cmd, input_text=body, timeout=180).strip()

    def stop_container(self, container_name: str) -> None:
        docker = shlex.quote(self.target.docker_bin)
        name_q = shlex.quote(container_name)
        try:
            self.run(f"{docker} rm -f {name_q} 2>&1", timeout=30)
        except SshDriverError as exc:
            # A container that already exited under --rm reports "No such
            # container"; that confirms absence. Propagate every other failure
            # so callers keep the deployment record for a retry.
            message = str(exc).casefold()
            if "no such container" in message or "no such object" in message:
                return
            raise

    def container_logs(self, container_name: str, *, tail: int = 80) -> str:
        docker = shlex.quote(self.target.docker_bin)
        name_q = shlex.quote(container_name)
        return self.run(f"{docker} logs --tail {int(tail)} {name_q} 2>&1 || true", timeout=30)

    def open_tunnel(self, *, local_port: int, remote_port: int) -> None:
        """Open a persistent detached loopback SSH forward via control socket."""
        sock = self.control_socket
        if sock is None:
            raise SshDriverError("control_dir is required to open a persistent SSH tunnel.")
        sock.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.close_tunnel()
        cmd = [
            *self.base_ssh_args(),
            "-f",
            "-N",
            "-M",
            "-S",
            str(sock),
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            self.target.target,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SshDriverError(f"Failed to open SSH tunnel to {self.target.target}: {exc}") from None
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()[:240]
            raise SshDriverError(f"SSH tunnel forward failed: {err or proc.returncode}")

    def close_tunnel(self) -> None:
        sock = self.control_socket
        if sock is None or not sock.exists():
            return
        try:
            result = subprocess.run(
                [*self.base_ssh_args(), "-S", str(sock), "-O", "exit", self.target.target],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SshDriverError(f"Failed to close SSH tunnel to {self.target.target}: {exc}") from None
        returncode = result.returncode if isinstance(result.returncode, int) else 0
        if returncode != 0:
            raw_detail = result.stderr or result.stdout or ""
            detail = raw_detail.strip() if isinstance(raw_detail, str) else ""
            lowered = detail.casefold()
            already_closed = any(
                marker in lowered
                for marker in (
                    "no such file",
                    "connection refused",
                    "master is dead",
                    "control socket connect",
                )
            )
            if not already_closed:
                summary = detail[:240] if detail else f"exit code {returncode}"
                raise SshDriverError(f"Failed to close SSH tunnel to {self.target.target}: {summary}")
        sock.unlink(missing_ok=True)

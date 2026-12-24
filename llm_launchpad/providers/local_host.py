"""Zero-account local GPU & Apple Silicon provider (local-first, burst to cloud).

Runs llama.cpp (native ``llama-server`` or local Docker) or vLLM (local Docker
with NVIDIA GPUs) directly on the developer's workstation without needing any
cloud account or SSH setup, registering behind the same local gateway.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import platform
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

import requests

from ..core.hf_download import hf_download_env
from ..core.json_store import write_json_atomic
from ..core.llamacpp_planner import (
    compile_server_args,
    serving_requirements,
    tuning_for_architecture,
    tuning_for_gpu_memory,
    tuning_for_objective,
)
from ..core.paths import settings_dir
from ..core.runtime_support import load_llamacpp_support_manifest
from ..core.serving_runtime import vllm_serve_args
from ..core.tool_call_probe import verify_tool_calling
from ..core.vast_runtime import GPU_INVENTORY_COMMAND, parse_gpu_inventory
from ..engines.sizer import ModelInspection
from ..engines.spec import DeploySpec
from ..protocol.enums import BackendType, ComputeProvider, SpeculativeDecodingMethod
from ..protocol.models import DeploymentConfig, EndpointInfo
from .ssh_driver import pick_free_loopback_port

DEFAULT_LOCAL_VLLM_IMAGE = "vllm/vllm-openai:v0.19.1"
APPLE_SILICON_USABLE_MEMORY_FRACTION = 0.70


def local_state_path() -> Path:
    return settings_dir() / "local_deployments.json"


def local_logs_dir() -> Path:
    return settings_dir() / "logs"


@dataclass(frozen=True)
class LocalComputeInfo:
    """Detected local accelerator hardware and available serving runner."""

    accelerator: str
    count: int
    per_device_vram_gib: float
    runner: str  # "llama-server" | "docker" | "mlx-lm" | "none"
    has_nvidia: bool = False
    has_apple_silicon: bool = False

    @property
    def runnable(self) -> bool:
        return self.runner != "none" and self.count > 0 and self.per_device_vram_gib > 0

    def as_placement_tuple(self) -> tuple[str, int, float]:
        return (self.accelerator, self.count, self.per_device_vram_gib)


@dataclass(frozen=True)
class LocalDeploymentRecord:
    """Persisted metadata for one local workstation deployment."""

    alias: str
    runner: str  # "llama-server" | "docker"
    pid: int | None
    container_name: str | None
    local_port: int
    endpoint_api_key: str
    model_id: str
    repo_id: str
    backend: str
    gpu_summary: str
    log_path: str
    started_at: float

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LocalDeploymentRecord:
        raw_pid = data.get("pid")
        return cls(
            alias=str(data["alias"]),
            runner=str(data.get("runner") or "llama-server"),
            pid=int(raw_pid) if isinstance(raw_pid, int) else None,
            container_name=str(data["container_name"]) if data.get("container_name") else None,
            local_port=int(data["local_port"]),
            endpoint_api_key=str(data.get("endpoint_api_key") or ""),
            model_id=str(data.get("model_id") or data["alias"]),
            repo_id=str(data.get("repo_id") or ""),
            backend=str(data.get("backend") or "llamacpp"),
            gpu_summary=str(data.get("gpu_summary") or ""),
            log_path=str(data.get("log_path") or ""),
            started_at=float(data.get("started_at") or time.time()),
        )


def _load_records(path: Path | None = None) -> dict[str, LocalDeploymentRecord]:
    target = path or local_state_path()
    if not target.exists():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return {}
        return {
            alias: LocalDeploymentRecord.from_dict(item)
            for alias, item in entries.items()
            if isinstance(item, dict)
        }
    except Exception:
        return {}


def _save_records(records: dict[str, LocalDeploymentRecord], path: Path | None = None) -> None:
    target = path or local_state_path()
    write_json_atomic(
        target,
        {"entries": {alias: rec.to_dict() for alias, rec in records.items()}},
        indent=2,
    )
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass


def probe_local_compute() -> LocalComputeInfo | None:
    """Detect local NVIDIA GPU(s) or Apple Silicon unified memory + available runner."""
    llama_bin = shutil.which("llama-server")
    docker_bin = shutil.which("docker")
    mlx_bin = shutil.which("mlx_lm.server")

    # 1. Local NVIDIA GPUs via nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["sh", "-c", GPU_INVENTORY_COMMAND],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                devices = parse_gpu_inventory(proc.stdout)
                if devices:
                    min_gib = min(
                        dev.memory_free_gib if (dev.memory_free_mib or 0) > 0 else dev.memory_total_mib / 1024.0
                        for dev in devices
                    )
                    runner = "llama-server" if llama_bin else ("docker" if docker_bin else "none")
                    return LocalComputeInfo(
                        accelerator=devices[0].name,
                        count=len(devices),
                        per_device_vram_gib=round(min_gib, 1),
                        runner=runner,
                        has_nvidia=True,
                    )
        except (OSError, subprocess.TimeoutExpired):
            pass

    # 2. Apple Silicon unified memory on macOS
    if sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                total_bytes = int(proc.stdout.strip())
                usable_gib = round((total_bytes * APPLE_SILICON_USABLE_MEMORY_FRACTION) / (1024**3), 1)
                runner = "llama-server" if llama_bin else ("mlx-lm" if mlx_bin else "none")
                return LocalComputeInfo(
                    accelerator="Apple Silicon",
                    count=1,
                    per_device_vram_gib=usable_gib,
                    runner=runner,
                    has_apple_silicon=True,
                )
        except (OSError, subprocess.TimeoutExpired):
            pass

    return None


def _wait_local_ready(
    base_url: str,
    api_key: str,
    *,
    timeout_seconds: int = 600,
    proc: subprocess.Popen[Any] | None = None,
) -> bool:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    deadline = time.monotonic() + max(5, timeout_seconds)
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        for path in ("/health", "/v1/models"):
            try:
                resp = requests.get(f"{base_url.rstrip('/')}{path}", headers=headers, timeout=2)
                if 200 <= resp.status_code < 300:
                    return True
            except requests.RequestException:
                pass
        time.sleep(1.0)
    return False


def _is_pid_running(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _stop_existing_record(record: LocalDeploymentRecord) -> None:
    if record.runner == "docker" and record.container_name:
        docker_bin = shutil.which("docker") or "docker"
        subprocess.run([docker_bin, "rm", "-f", record.container_name], capture_output=True, text=True, timeout=20)
        return
    if record.pid and _is_pid_running(record.pid):
        try:
            os.kill(record.pid, signal.SIGTERM)
        except OSError:
            return
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and _is_pid_running(record.pid):
            time.sleep(0.1)
        if _is_pid_running(record.pid):
            try:
                os.kill(record.pid, signal.SIGKILL)
            except OSError:
                pass


def deploy_local_host(
    *,
    spec: DeploySpec,
    inspection: ModelInspection,
    compute: LocalComputeInfo | None = None,
    on_log: Callable[[str], None] | None = None,
    state_path: Path | None = None,
    logs_dir: Path | None = None,
    readiness_timeout_seconds: int = 600,
) -> EndpointInfo:
    """Serve a model directly on this workstation via native ``llama-server`` or local Docker."""
    emit = on_log or (lambda _msg: None)
    info = compute or probe_local_compute()
    if info is None or not info.runnable:
        raise RuntimeError(
            "No runnable local GPU/Metal runtime found. Install llama.cpp (`llama-server`) "
            "or Docker with NVIDIA runtime, or specify a cloud/SSH provider."
        )

    alias = spec.resolved_alias()
    records = _load_records(state_path)
    if alias in records:
        _stop_existing_record(records[alias])

    port = pick_free_loopback_port()
    api_key = secrets.token_urlsafe(32)
    base_url = f"http://127.0.0.1:{port}"
    log_root = logs_dir or local_logs_dir()
    log_root.mkdir(parents=True, exist_ok=True)
    log_file = log_root / f"local-{alias}.log"
    gpu_summary = f"{info.count}x {info.accelerator}"

    hf_token = ""
    try:
        from huggingface_hub import get_token

        hf_token = (get_token() or "").strip()
    except Exception:
        pass

    llama_bin = shutil.which("llama-server")
    docker_bin = shutil.which("docker")
    proc: subprocess.Popen[Any] | None = None
    container_name: str | None = None
    runner_used = "llama-server"

    if inspection.engine == BackendType.LLAMACPP and llama_bin:
        runner_used = "llama-server"
        requirements = serving_requirements(inspection.context_tokens)
        base_tuning = inspection.runtime_tuning or tuning_for_architecture(
            replace(tuning_for_objective(requirements.objective), parallel_slots=max(1, spec.concurrency)),
            inspection.architecture,
            layout=inspection.serving_metadata,
        )
        tuning = tuning_for_gpu_memory(base_tuning, info.per_device_vram_gib)
        extra_args = tuple(shlex.split(spec.server_args)) if spec.server_args else ()
        compiled = list(
            compile_server_args(
                requirements,
                tuning,
                extra_args=extra_args,
                gpu_count=info.count if info.count > 1 else None,
            )
        )
        hf_ref = f"{inspection.repo_id}:{inspection.quant}" if inspection.quant else inspection.repo_id
        cmd = [
            llama_bin,
            "-hf",
            hf_ref,
            *compiled,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--alias",
            alias,
            "--metrics",
        ]
        if not inspection.vision_enabled:
            cmd.append("--no-mmproj")
        if (
            inspection.speculative_decoding is not None
            and inspection.speculative_decoding.draft_artifact is None
            and inspection.speculative_decoding.method == SpeculativeDecodingMethod.MTP
            and inspection.speculative_decoding.num_speculative_tokens > 0
        ):
            cmd.extend(
                ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(inspection.speculative_decoding.num_speculative_tokens)]
            )
        env = dict(os.environ)
        env["LLAMA_ARG_API_KEY"] = api_key
        if hf_token:
            env["HF_TOKEN"] = hf_token
        if spec.gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = spec.gpu_ids
        emit(f"Starting local llama-server on {gpu_summary} ({base_url})...")
        with log_file.open("ab") as handle:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=handle,
                close_fds=True,
                start_new_session=True,
            )
    elif docker_bin and info.has_nvidia:
        runner_used = "docker"
        container_name = f"llm-launchpad-local-{alias}"
        env_path = settings_dir() / "local_env" / f"{alias}.env"
        env_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        env_values: dict[str, str] = {}
        if hf_token:
            env_values["HF_TOKEN"] = hf_token
        cache_root = settings_dir() / "local_cache"
        (cache_root / "huggingface").mkdir(parents=True, exist_ok=True)
        (cache_root / "llama.cpp").mkdir(parents=True, exist_ok=True)
        (cache_root / "vllm").mkdir(parents=True, exist_ok=True)

        gpu_flag = f"device={spec.gpu_ids}" if spec.gpu_ids else "all"
        if inspection.engine == BackendType.VLLM:
            image = (
                spec.runtime_image
                or os.environ.get("LLM_LAUNCHPAD_RUNTIME_IMAGE", "").strip()
                or DEFAULT_LOCAL_VLLM_IMAGE
            )
            env_values["VLLM_API_KEY"] = api_key
            env_values.update(hf_download_env())
            env_values["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            cfg = DeploymentConfig(
                backend=BackendType.VLLM,
                model_name=inspection.repo_id,
                model_revision=spec.revision,
                served_model_name=alias,
                n_gpu=info.count,
                gpu_count=info.count,
                max_context_tokens=inspection.context_tokens,
                max_concurrent_sequences=spec.concurrency,
                tool_call_parser=inspection.parsers.tool_call_parser,
                reasoning_parser=inspection.parsers.reasoning_parser,
                trust_remote_code=spec.trust_remote_code,
                vision_mode=spec.vision,
            )
            args = list(vllm_serve_args(cfg, host="0.0.0.0", port=8000))
            tail = args[2:] if args[:2] == ["vllm", "serve"] else args
            volumes = [
                (str(cache_root / "huggingface"), "/root/.cache/huggingface"),
                (str(cache_root / "vllm"), "/root/.cache/vllm"),
            ]
        else:
            image = (
                spec.runtime_image
                or os.environ.get("LLM_LAUNCHPAD_RUNTIME_IMAGE", "").strip()
                or os.environ.get("LLAMA_CPP_IMAGE_REF", "").strip()
                or load_llamacpp_support_manifest(inspection.architecture).image_ref
            )
            env_values["LLAMA_ARG_API_KEY"] = api_key
            requirements = serving_requirements(inspection.context_tokens)
            base_tuning = inspection.runtime_tuning or tuning_for_architecture(
                replace(tuning_for_objective(requirements.objective), parallel_slots=max(1, spec.concurrency)),
                inspection.architecture,
                layout=inspection.serving_metadata,
            )
            tuning = tuning_for_gpu_memory(base_tuning, info.per_device_vram_gib)
            extra_args = tuple(shlex.split(spec.server_args)) if spec.server_args else ()
            compiled = list(
                compile_server_args(requirements, tuning, extra_args=extra_args, gpu_count=info.count)
            )
            hf_ref = f"{inspection.repo_id}:{inspection.quant}" if inspection.quant else inspection.repo_id
            tail = [
                "-hf",
                hf_ref,
                *compiled,
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
                "--alias",
                alias,
                "--metrics",
            ]
            if not inspection.vision_enabled:
                tail.append("--no-mmproj")
            volumes = [
                (str(cache_root / "llama.cpp"), "/root/.cache/llama.cpp"),
                (str(cache_root / "huggingface"), "/root/.cache/huggingface"),
            ]

        env_path.write_text(
            "".join(f"{k}={v}\n" for k, v in env_values.items() if v),
            encoding="utf-8",
        )
        os.chmod(env_path, 0o600)
        subprocess.run([docker_bin, "rm", "-f", container_name], capture_output=True, text=True, timeout=20)
        docker_cmd = [
            docker_bin,
            "run",
            "-d",
            "--rm",
            "--gpus",
            gpu_flag,
            "--ipc=host",
            "--name",
            container_name,
            "-p",
            f"127.0.0.1:{port}:8000",
            "--env-file",
            str(env_path),
        ]
        for host_dir, container_dir in volumes:
            docker_cmd.extend(["-v", f"{host_dir}:{container_dir}"])
        docker_cmd.append(image)
        docker_cmd.extend(tail)
        emit(f"Starting local {inspection.engine.value} container ({image}) on {gpu_summary}...")
        res = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            raise RuntimeError(f"Local Docker start failed: {(res.stderr or res.stdout).strip()[:300]}")
    else:
        raise RuntimeError(
            f"Engine {inspection.engine.value!r} requires local Docker + NVIDIA GPU (or install `llama-server` for GGUF)."
        )

    emit(f"Waiting for local '{alias}' to become ready at {base_url}...")
    if not _wait_local_ready(base_url, api_key, timeout_seconds=readiness_timeout_seconds, proc=proc):
        recent = logs_local_deployment(
            alias,
            tail=40,
            record_override=LocalDeploymentRecord(
                alias=alias,
                runner=runner_used,
                pid=proc.pid if proc else None,
                container_name=container_name,
                local_port=port,
                endpoint_api_key=api_key,
                model_id=alias,
                repo_id=inspection.repo_id,
                backend=inspection.engine.value,
                gpu_summary=gpu_summary,
                log_path=str(log_file),
                started_at=time.time(),
            ),
        )
        raise RuntimeError(f"Local endpoint '{alias}' did not become ready in time. Recent logs:\n{recent}")

    if spec.verify_tools:
        probe = verify_tool_calling(base_url, alias, api_key)
        if probe is not None:
            emit(f"Tool calling check: {probe.status} ({probe.detail})")

    record = LocalDeploymentRecord(
        alias=alias,
        runner=runner_used,
        pid=proc.pid if proc else None,
        container_name=container_name,
        local_port=port,
        endpoint_api_key=api_key,
        model_id=alias,
        repo_id=inspection.repo_id,
        backend=inspection.engine.value,
        gpu_summary=gpu_summary,
        log_path=str(log_file),
        started_at=time.time(),
    )
    records[alias] = record
    _save_records(records, state_path)

    return EndpointInfo(
        name=container_name or f"local-{alias}",
        app_id=f"local:{alias}",
        state="running",
        backend=inspection.engine,
        instance_name=alias,
        web_url=base_url,
        served_model_name=alias,
        repo_id=inspection.repo_id if inspection.engine == BackendType.LLAMACPP else None,
        model_name=inspection.repo_id if inspection.engine == BackendType.VLLM else None,
        quant=inspection.quant,
        provider=ComputeProvider.VAST,
        endpoint_api_key=api_key,
        hourly_cost_usd=0.0,
    )


def stop_local_deployment(alias: str, *, state_path: Path | None = None) -> bool:
    """Stop a running local workstation deployment and clean up its record."""
    records = _load_records(state_path)
    record = records.pop(alias, None)
    if record is None:
        return False
    try:
        _stop_existing_record(record)
    finally:
        _save_records(records, state_path)
    return True


def logs_local_deployment(
    alias: str,
    *,
    tail: int = 80,
    state_path: Path | None = None,
    record_override: LocalDeploymentRecord | None = None,
) -> str:
    """Return recent log lines for one local deployment."""
    record = record_override or _load_records(state_path).get(alias)
    if record is None:
        return ""
    if record.runner == "docker" and record.container_name:
        docker_bin = shutil.which("docker") or "docker"
        res = subprocess.run(
            [docker_bin, "logs", "--tail", str(max(1, int(tail))), record.container_name],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return (res.stdout or "") + (res.stderr or "")
    if record.log_path:
        path = Path(record.log_path)
        if path.exists():
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max(1, int(tail)) :])
    return ""


def list_local_deployments(state_path: Path | None = None) -> list[LocalDeploymentRecord]:
    """List recorded local deployments."""
    return list(_load_records(state_path).values())

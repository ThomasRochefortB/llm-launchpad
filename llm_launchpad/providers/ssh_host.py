"""Bring-Your-Own-SSH GPU provider (home rigs, lab servers, persistent cloud VMs).

Deploys llama.cpp or vLLM containers directly onto any SSH-accessible Linux GPU
host with persistent weight caching and automatic loopback tunnel forwarding.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import secrets
import shlex
import time
from typing import Any

from ..core.config import SETTINGS_DIR
from ..core.hf_download import hf_download_env
from ..core.json_store import write_json_atomic
from ..core.llamacpp_planner import (
    compile_server_args,
    serving_requirements,
    tuning_for_architecture,
    tuning_for_gpu_memory,
    tuning_for_objective,
)
from ..core.runtime_resolver import runtime_definition
from ..core.runtime_support import load_llamacpp_support_manifest
from ..core.serving_runtime import (
    projector_setup,
    speculative_draft_server_args,
    speculative_draft_setup,
    stage_pinned_gguf,
    vllm_serve_args,
)
from ..core.tool_call_probe import verify_tool_calling
from ..engines.sizer import ModelInspection
from ..engines.spec import DeploySpec, SshHostConfig
from ..protocol.enums import BackendType, ComputeProvider, SpeculativeDecodingMethod
from ..protocol.models import (
    DeploymentConfig,
    EndpointInfo,
    ProjectorArtifact,
    VisionCapabilities,
)
from .ssh_driver import SshContainerDriver, SshTarget, authenticated_endpoint_ready, is_loopback_port_open, pick_free_loopback_port

SSH_STATE_PATH = SETTINGS_DIR / "ssh_deployments.json"
SSH_CONTROL_ROOT = SETTINGS_DIR / "ssh_tunnels"
DEFAULT_VLLM_IMAGE = runtime_definition(BackendType.VLLM).image_reference


@dataclass(frozen=True)
class SshDeploymentRecord:
    """Persisted metadata for one BYO-SSH container + tunnel."""

    alias: str
    host_name: str
    target: str
    port: int
    identity_file: str | None
    cache_dir: str
    docker_bin: str
    container_name: str
    local_port: int
    remote_port: int
    endpoint_api_key: str
    model_id: str
    repo_id: str
    backend: str
    gpu_summary: str
    started_at: float

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SshDeploymentRecord:
        return cls(
            alias=str(data["alias"]),
            host_name=str(data.get("host_name") or data["target"]),
            target=str(data["target"]),
            port=int(data.get("port") or 22),
            identity_file=str(data["identity_file"]) if data.get("identity_file") else None,
            cache_dir=str(data.get("cache_dir") or "/var/cache/llm-launchpad"),
            docker_bin=str(data.get("docker_bin") or "docker"),
            container_name=str(data["container_name"]),
            local_port=int(data["local_port"]),
            remote_port=int(data.get("remote_port") or 8000),
            endpoint_api_key=str(data.get("endpoint_api_key") or ""),
            model_id=str(data.get("model_id") or data["alias"]),
            repo_id=str(data.get("repo_id") or ""),
            backend=str(data.get("backend") or "llamacpp"),
            gpu_summary=str(data.get("gpu_summary") or ""),
            started_at=float(data.get("started_at") or time.time()),
        )


def _load_records(path: Path | None = None) -> dict[str, SshDeploymentRecord]:
    target = path or SSH_STATE_PATH
    if not target.exists():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return {}
        return {
            alias: SshDeploymentRecord.from_dict(item)
            for alias, item in entries.items()
            if isinstance(item, dict)
        }
    except Exception:
        return {}


def _save_records(records: dict[str, SshDeploymentRecord], path: Path | None = None) -> None:
    target = path or SSH_STATE_PATH
    write_json_atomic(
        target,
        {"entries": {alias: rec.to_dict() for alias, rec in records.items()}},
        indent=2,
    )
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass


def _driver_for(
    *,
    alias: str,
    target: str,
    port: int,
    identity_file: str | None,
    docker_bin: str,
    control_root: Path | None = None,
) -> SshContainerDriver:
    ctrl_dir = (control_root or SSH_CONTROL_ROOT) / alias
    return SshContainerDriver(
        SshTarget(
            target=target,
            port=port,
            identity_file=identity_file,
            control_dir=ctrl_dir,
            docker_bin=docker_bin,
        )
    )


def probe_ssh_host_gpus(host_cfg: SshHostConfig) -> tuple[str, int, float] | None:
    """Query one SSH host's GPUs and return (gpu_name, count, min_total_gib)."""
    driver = SshContainerDriver(
        SshTarget(
            target=host_cfg.target,
            port=host_cfg.port,
            identity_file=host_cfg.identity_file,
            docker_bin=host_cfg.docker_bin,
        )
    )
    try:
        devices = driver.probe_gpus()
    except Exception:
        return None
    if not devices:
        return None
    min_gib = min(
        dev.memory_free_gib if (dev.memory_free_mib or 0) > 0 else dev.memory_total_mib / 1024.0
        for dev in devices
    )
    return devices[0].name, len(devices), round(min_gib, 1)


def _ssh_container_failure(driver: SshContainerDriver, container_name: str) -> str | None:
    """Return a failure description only when the remote container is confirmed dead."""
    docker = shlex.quote(driver.target.docker_bin)
    name_q = shlex.quote(container_name)
    try:
        output = driver.run(
            f"{docker} inspect --format "
            "'{{{{.State.Status}}}}|{{{{.State.ExitCode}}}}|{{{{.State.OOMKilled}}}}' "
            f"{name_q} 2>&1",
            timeout=20,
        )
    except Exception as exc:
        message = str(exc).casefold()
        if "no such container" not in message and "no such object" not in message:
            # SSH timeouts, transport errors, and Docker daemon failures are
            # indeterminate; keep polling until the readiness deadline.
            return None
        detail = "exited or was removed before becoming ready"
    else:
        raw = getattr(output, "stdout", output)
        text = raw.strip() if isinstance(raw, str) else ""
        if not text:
            return None
        fields = [field.strip() for field in text.splitlines()[0].split("|")]
        state = fields[0].casefold() if fields else ""
        if state not in {"exited", "dead", "oomkilled", "removing", "stopped"}:
            return None
        detail = f"is {state} before becoming ready"
        if len(fields) > 1 and fields[1]:
            detail += f" (exit code {fields[1]})"
        if len(fields) > 2 and fields[2].casefold() == "true":
            detail += " (OOM killed)"
    logs = ""
    try:
        logs = driver.container_logs(container_name, tail=40)
    except Exception:
        logs = ""
    message = f"BYO-SSH container {container_name!r} {detail}."
    if isinstance(logs, str) and logs.strip():
        message += f" Recent logs:\n{logs.strip()}"
    return message


def _wait_endpoint_ready(
    base_url: str,
    api_key: str,
    *,
    timeout_seconds: int = 600,
    on_poll: Callable[[float], None] | None = None,
    container_failure: Callable[[], str | None] | None = None,
) -> bool:
    started = time.monotonic()
    deadline = started + max(10, timeout_seconds)
    while time.monotonic() < deadline:
        if authenticated_endpoint_ready(base_url, api_key):
            return True
        if container_failure is not None:
            failure = container_failure()
            if failure is not None:
                raise RuntimeError(failure)
        if on_poll is not None:
            on_poll(time.monotonic() - started)
        time.sleep(2.0)
    return False


def _stage_vision_projector(inspection: ModelInspection, spec: DeploySpec) -> tuple[str, str]:
    filename = (inspection.projector_file or "").strip()
    if not filename:
        raise ValueError(
            f"Vision is enabled for {inspection.repo_id!r} but no mmproj projector was resolved."
        )
    revision = (
        inspection.gguf_artifact.revision
        if inspection.gguf_artifact is not None
        else (spec.revision or "main")
    )
    vision_config = DeploymentConfig(
        backend=BackendType.LLAMACPP,
        repo_id=inspection.repo_id,
        quant=inspection.quant,
        revision=revision,
        vision=VisionCapabilities(
            supported=True,
            enabled=True,
            projector=ProjectorArtifact(
                repo_id=inspection.repo_id,
                revision=revision,
                filename=filename,
            ),
        ),
    )
    return projector_setup(vision_config, root="/root/.cache/llama.cpp")


def deploy_ssh_host(
    host_cfg: SshHostConfig,
    *,
    spec: DeploySpec,
    inspection: ModelInspection,
    on_log: Callable[[str], None] | None = None,
    state_path: Path | None = None,
    control_root: Path | None = None,
    readiness_timeout_seconds: int = 900,
) -> EndpointInfo:
    """Launch llama.cpp or vLLM on a BYO-SSH GPU machine with persistent cache."""
    emit = on_log or (lambda _msg: None)
    alias = spec.resolved_alias()
    driver = _driver_for(
        alias=alias,
        target=host_cfg.target,
        port=host_cfg.port,
        identity_file=host_cfg.identity_file,
        docker_bin=host_cfg.docker_bin,
        control_root=control_root,
    )

    emit(f"Probing GPUs on ssh://{host_cfg.name} ({host_cfg.target})...")
    devices = driver.probe_gpus()
    if not devices:
        raise RuntimeError(f"No NVIDIA GPUs detected on {host_cfg.target}.")
    selected_gpu_ids = (spec.gpu_ids or host_cfg.gpu_ids or "").strip() or None
    active_devices = devices
    if selected_gpu_ids:
        wanted_indices = {part.strip() for part in selected_gpu_ids.split(",") if part.strip()}
        filtered = tuple(d for d in devices if str(d.index) in wanted_indices)
        if filtered:
            active_devices = filtered
    gpu_summary = f"{len(active_devices)}x {active_devices[0].name}"
    if selected_gpu_ids:
        gpu_summary += f" (gpus={selected_gpu_ids})"
    emit(f"Detected {gpu_summary} on {host_cfg.target}.")

    existing_records = _load_records(state_path)
    used_ports_on_host = {
        rec.remote_port
        for rec_alias, rec in existing_records.items()
        if rec.target == host_cfg.target and rec_alias != alias
    }
    remote_port = host_cfg.remote_port if host_cfg.remote_port > 0 else 8000
    while remote_port in used_ports_on_host:
        remote_port += 1

    api_key = secrets.token_urlsafe(32)
    container_name = f"llm-launchpad-{alias}"

    hf_token = ""
    try:
        from huggingface_hub import get_token

        hf_token = (get_token() or "").strip()
    except Exception:
        pass

    env_values: dict[str, str] = {}
    if hf_token:
        env_values["HF_TOKEN"] = hf_token

    if inspection.engine == BackendType.VLLM:
        image = (
            spec.runtime_image
            or os.environ.get("LLM_LAUNCHPAD_RUNTIME_IMAGE", "").strip()
            or DEFAULT_VLLM_IMAGE
        )
        env_values["VLLM_API_KEY"] = api_key
        env_values.update(hf_download_env())
        env_values["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        cfg = DeploymentConfig(
            backend=BackendType.VLLM,
            model_name=inspection.repo_id,
            model_revision=spec.revision,
            served_model_name=alias,
            n_gpu=len(active_devices),
            gpu_count=len(active_devices),
            max_context_tokens=inspection.context_tokens,
            max_concurrent_sequences=spec.concurrency,
            tool_call_parser=inspection.parsers.tool_call_parser,
            reasoning_parser=inspection.parsers.reasoning_parser,
            trust_remote_code=spec.trust_remote_code,
            vision_mode=spec.vision,
        )
        args = list(vllm_serve_args(cfg, host="0.0.0.0", port=8000))
        # Official vllm-openai entrypoint is already `vllm serve`
        cmd = args[2:] if args[:2] == ["vllm", "serve"] else args
        volumes = [
            (f"{host_cfg.cache_dir.rstrip('/')}/huggingface", "/root/.cache/huggingface"),
            (f"{host_cfg.cache_dir.rstrip('/')}/vllm", "/root/.cache/vllm"),
        ]
        entrypoint = None
    else:
        image = (
            spec.runtime_image
            or os.environ.get("LLM_LAUNCHPAD_RUNTIME_IMAGE", "").strip()
            or os.environ.get("LLAMA_CPP_IMAGE_REF", "").strip()
            or load_llamacpp_support_manifest(inspection.architecture).image_ref
        )
        env_values["LLAMA_API_KEY"] = api_key
        min_gpu_gib = min(
            dev.memory_free_gib if (dev.memory_free_mib or 0) > 0 else dev.memory_total_mib / 1024.0
            for dev in active_devices
        )
        requirements = serving_requirements(inspection.context_tokens)
        base_tuning = inspection.runtime_tuning or tuning_for_architecture(
            replace(tuning_for_objective(requirements.objective), parallel_slots=max(1, spec.concurrency)),
            inspection.architecture,
            layout=inspection.serving_metadata,
        )
        tuning = tuning_for_gpu_memory(base_tuning, min_gpu_gib)
        extra_args = tuple(shlex.split(spec.server_args)) if spec.server_args else ()
        compiled = list(
            compile_server_args(
                requirements,
                tuning,
                extra_args=extra_args,
                gpu_count=len(active_devices),
            )
        )
        server_tail = [
            *compiled,
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--alias",
            alias,
            "--metrics",
        ]
        projector_setup_text = ""
        if inspection.vision_enabled:
            projector_setup_text, projector_path = _stage_vision_projector(inspection, spec)
            server_tail.extend(["--mmproj", projector_path])
        else:
            server_tail.append("--no-mmproj")
        draft_setup = ""
        if inspection.speculative_decoding is not None:
            spec_cfg = inspection.speculative_decoding
            if spec_cfg.draft_artifact is not None:
                draft_setup, draft_path = speculative_draft_setup(
                    spec_cfg.draft_artifact,
                    root="/root/.cache/llama.cpp",
                )
                draft_n_max = (
                    spec_cfg.num_speculative_tokens
                    if spec_cfg.method == SpeculativeDecodingMethod.MTP and spec_cfg.num_speculative_tokens > 0
                    else None
                )
                server_tail.extend(
                    speculative_draft_server_args(
                        spec_cfg.method.llamacpp_spec_type,
                        draft_path,
                        draft_n_max=draft_n_max,
                    )
                )
            elif spec_cfg.method == SpeculativeDecodingMethod.MTP and spec_cfg.num_speculative_tokens > 0:
                server_tail.extend(
                    ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(spec_cfg.num_speculative_tokens)]
                )
        volumes = [
            (f"{host_cfg.cache_dir.rstrip('/')}/llama.cpp", "/root/.cache/llama.cpp"),
            (f"{host_cfg.cache_dir.rstrip('/')}/huggingface", "/root/.cache/huggingface"),
        ]
        if inspection.gguf_artifact is not None:
            # Stage pinned shards with parallel curl+dd into the persistent
            # host cache volume so subsequent launches start in seconds.
            setup, model_path = stage_pinned_gguf(
                inspection.repo_id,
                inspection.gguf_artifact,
                root="/root/.cache/llama.cpp",
            )
            inner = (
                projector_setup_text
                + setup
                + draft_setup
                + "exec "
                + shlex.join(["/app/llama-server", "--model", model_path, *server_tail])
            )
            entrypoint = "/bin/sh"
            cmd = ["-lc", inner]
        elif draft_setup or projector_setup_text:
            hf_ref = f"{inspection.repo_id}:{inspection.quant}" if inspection.quant else inspection.repo_id
            inner = (
                projector_setup_text
                + draft_setup
                + "exec "
                + shlex.join(["/app/llama-server", "-hf", hf_ref, *server_tail])
            )
            entrypoint = "/bin/sh"
            cmd = ["-lc", inner]
        else:
            hf_ref = f"{inspection.repo_id}:{inspection.quant}" if inspection.quant else inspection.repo_id
            cmd = ["-hf", hf_ref, *server_tail]
            entrypoint = None

    driver.run(
        "mkdir -p "
        + " ".join(shlex.quote(host_dir) for host_dir, _ in volumes),
        timeout=20,
    )
    emit(f"Starting {inspection.engine.value} container ({image}) on {host_cfg.target} (port {remote_port})...")
    driver.start_container(
        container_name=container_name,
        image=image,
        environment=env_values,
        volumes=volumes,
        remote_bind_port=remote_port,
        container_port=8000,
        entrypoint=entrypoint,
        command=cmd,
        gpu_ids=selected_gpu_ids,
    )

    try:
        local_port = pick_free_loopback_port()
        emit(f"Opening loopback SSH tunnel 127.0.0.1:{local_port} -> {host_cfg.target}:{remote_port}...")
        driver.open_tunnel(local_port=local_port, remote_port=remote_port)
        base_url = f"http://127.0.0.1:{local_port}"
        emit(f"Waiting for {alias} to become ready at {base_url}...")
        if not _wait_endpoint_ready(
            base_url,
            api_key,
            timeout_seconds=readiness_timeout_seconds,
            container_failure=lambda: _ssh_container_failure(driver, container_name),
        ):
            logs = driver.container_logs(container_name, tail=40)
            raise RuntimeError(f"BYO-SSH endpoint did not become ready in time. Recent logs:\n{logs}")
    except BaseException:
        try:
            driver.stop_container(container_name)
        except Exception:
            pass
        try:
            driver.close_tunnel()
        except Exception:
            pass
        raise

    if spec.verify_tools:
        probe = verify_tool_calling(base_url, alias, api_key)
        if probe is not None:
            emit(f"Tool calling check: {probe.status} ({probe.detail})")

    record = SshDeploymentRecord(
        alias=alias,
        host_name=host_cfg.name,
        target=host_cfg.target,
        port=host_cfg.port,
        identity_file=host_cfg.identity_file,
        cache_dir=host_cfg.cache_dir,
        docker_bin=host_cfg.docker_bin,
        container_name=container_name,
        local_port=local_port,
        remote_port=remote_port,
        endpoint_api_key=api_key,
        model_id=alias,
        repo_id=inspection.repo_id,
        backend=inspection.engine.value,
        gpu_summary=gpu_summary,
        started_at=time.time(),
    )
    records = _load_records(state_path)
    records[alias] = record
    _save_records(records, state_path)

    return EndpointInfo(
        name=container_name,
        app_id=f"ssh:{host_cfg.name}:{container_name}",
        state="running",
        backend=inspection.engine,
        instance_name=alias,
        web_url=base_url,
        served_model_name=alias,
        repo_id=inspection.repo_id if inspection.engine == BackendType.LLAMACPP else None,
        model_name=inspection.repo_id if inspection.engine == BackendType.VLLM else None,
        quant=inspection.quant,
        provider=ComputeProvider.VAST,  # local-tunnel semantics for legacy displays
        endpoint_api_key=api_key,
        hourly_cost_usd=0.0,
    )


def reconnect_ssh_host_tunnel(
    alias: str,
    *,
    state_path: Path | None = None,
    control_root: Path | None = None,
) -> str | None:
    """Re-establish a dropped SSH loopback tunnel for a BYO-SSH deployment."""
    records = _load_records(state_path)
    record = records.get(alias)
    if record is None:
        return None
    if is_loopback_port_open(record.local_port):
        return record.base_url
    driver = _driver_for(
        alias=record.alias,
        target=record.target,
        port=record.port,
        identity_file=record.identity_file,
        docker_bin=record.docker_bin,
        control_root=control_root,
    )
    driver.open_tunnel(local_port=record.local_port, remote_port=record.remote_port)
    return record.base_url


def stop_ssh_host_deployment(
    alias: str,
    *,
    state_path: Path | None = None,
    control_root: Path | None = None,
) -> bool:
    """Stop the remote container and close the SSH tunnel while preserving host weight cache.

    The persisted record is retained until both container removal and tunnel
    close succeed so a failed stop can be retried without losing ownership.
    """
    records = _load_records(state_path)
    record = records.get(alias)
    if record is None:
        return False
    driver = _driver_for(
        alias=record.alias,
        target=record.target,
        port=record.port,
        identity_file=record.identity_file,
        docker_bin=record.docker_bin,
        control_root=control_root,
    )
    failure: Exception | None = None
    try:
        driver.stop_container(record.container_name)
    except Exception as exc:
        failure = exc
    try:
        driver.close_tunnel()
    except Exception as exc:
        if failure is None:
            failure = exc
    if failure is not None:
        raise failure
    records.pop(alias, None)
    _save_records(records, state_path)
    return True


def list_ssh_host_deployments(state_path: Path | None = None) -> list[SshDeploymentRecord]:
    """Return all recorded BYO-SSH deployments."""
    return list(_load_records(state_path).values())


def logs_ssh_host_deployment(
    alias: str,
    *,
    tail: int = 80,
    state_path: Path | None = None,
    control_root: Path | None = None,
) -> str:
    """Fetch recent remote container logs for one BYO-SSH deployment."""
    record = _load_records(state_path).get(alias)
    if record is None:
        return ""
    driver = _driver_for(
        alias=record.alias,
        target=record.target,
        port=record.port,
        identity_file=record.identity_file,
        docker_bin=record.docker_bin,
        control_root=control_root,
    )
    return driver.container_logs(record.container_name, tail=tail)

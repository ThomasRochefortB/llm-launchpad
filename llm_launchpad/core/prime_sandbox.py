"""Prime GPU sandbox API, pricing, and inference runtime."""

from __future__ import annotations

from importlib.resources import files
import math
import os
import re
import secrets
import time
from typing import TYPE_CHECKING, Any

import requests

from ..protocol.enums import BackendType
from ..protocol.models import ComputeOffer, DeploymentConfig
from .prime_auth import PrimeApiError
from .prime_offers import PrimeLaunchSpec
from .prime_runtime import build_docker_env_file, build_runtime_env, expected_model_bytes, llamacpp_process, redact_runtime_log
from .provider_options import prime_provider_options
from .serving_runtime import vllm_serve_args

if TYPE_CHECKING:
    from .prime_backend import PrimeBackend

SANDBOX_PREFIX = "sandbox:"
LABEL = "llm-launchpad"

# Published GPU, vCPU, GiB RAM and root-disk rates, 2026-12-24:
# https://docs.primeintellect.ai/sandboxes/{gpus,overview}
GPU_RATES = {
    "A100_80GB": (80, 2.50, 1.25),
    "H100_80GB": (80, 4.29, 2.145),
    "H200_141GB": (141, 4.88, 2.44),
    "RTX_PRO_6000B_96GB": (96, 3.03, 1.515),
}


class SandboxCreationUnconfirmed(PrimeApiError):
    """Creation may have succeeded, but we have no ID to tear down."""


def sandbox_offer(gpu: str, count: int, spot: bool) -> ComputeOffer:
    vram, standard_rate, spot_rate = GPU_RATES[gpu]
    cores, memory, disk = min(48, 8 * count), 32 * count, min(512, 160 * count)
    hourly = count * (spot_rate if spot else standard_rate) + cores * 0.02 + memory * 0.0125 + disk * 0.0002
    mode = "spot" if spot else "on-demand"
    return ComputeOffer(
        id=f"sandbox-{mode}-{count}x{gpu}", cloud_id="sandbox", provider_name=f"Prime Sandbox ({mode})",
        gpu_type=gpu, gpu_count=count, gpu_memory_gb=vram, security="microVM",
        stock_status="available", price_per_hour=round(hourly, 4), is_spot=spot,
        vcpu_default=cores, memory_default_gb=memory, disk_default_gb=disk,
    )


def sandbox_minutes(rate: float, budget: float | None) -> int:
    if budget is None:
        return 60
    if not math.isfinite(budget) or budget < rate / 60:
        raise ValueError("Prime budget must cover at least one minute of sandbox runtime.")
    return math.floor(budget * 60 / rate)


def _id(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise PrimeApiError("Invalid Prime sandbox resource ID.")
    return value


def sandbox_url(resource_id: str) -> str:
    return f"https://8000-{_id(resource_id.removeprefix(SANDBOX_PREFIX))}.sandbox-v2-prod.pinfra.io"


def sandbox_runtime(config: DeploymentConfig, launch: PrimeLaunchSpec) -> dict[str, Any]:
    options = prime_provider_options(config)
    env = dict(line.split("=", 1) for line in build_docker_env_file(config, build_runtime_env(config)).splitlines())
    hosts = ["huggingface.co", "*.huggingface.co", "*.hf.co", "*.xethub.hf.co", "*.xethub.huggingface.co"]
    image = options.runtime_image or launch.container_image
    if config.backend == BackendType.LLAMACPP:
        setup = ""
        if not options.runtime_image and not os.getenv("LLM_LAUNCHPAD_PRIME_LLAMACPP_CONTAINER_IMAGE", "").strip():
            if launch.build_recipe:
                raise ValueError("Use --runtime-image with a prebuilt Prime image for this llama.cpp architecture.")
            image = "nvidia/cuda:12.8.1-runtime-ubuntu24.04"
            hosts.extend(["archive.ubuntu.com", "security.ubuntu.com",
                          "github.com", "release-assets.githubusercontent.com"])
            setup = files("llm_launchpad.data").joinpath("prime_llamacpp_install.sh").read_text(encoding="utf-8") + "\n"
        extra, script = llamacpp_process(config, "/data/llama.cpp" if options.volume else "/tmp/llama.cpp")
        env.update(extra)
        argv = ["/bin/sh", "-c", setup + script]
    else:
        argv = list(vllm_serve_args(config, host="0.0.0.0", port=8000))
        if options.volume:
            env["HF_HUB_CACHE"] = "/data/hub"
    if "/" in image and "." in image.split("/", 1)[0]:
        raise ValueError("Prime sandboxes require a Docker Hub or prime/ image. Import other images with prime images push.")
    credentials = {key: env.pop(key) for key in ("HF_TOKEN", "LLAMA_API_KEY", "VLLM_API_KEY") if key in env}
    return {
        "docker_image": image, "start_command": {"executable": argv[0], "args": argv[1:]},
        "environment_vars": env, "secrets": credentials, "network_allowlist": hosts,
    }


class PrimeSandboxes:
    def __init__(self, backend: PrimeBackend) -> None:
        self.backend = backend
        self.scope = {"team_id": backend.config.team_id} if backend.config.team_id else {}

    def offers(self, gpu_type: str | None, gpu_count: int | None, spot: bool) -> list[ComputeOffer]:
        if gpu_count is not None and not 1 <= gpu_count <= 8:
            raise ValueError("Prime sandboxes support 1–8 GPUs.")
        offers = []
        for count in (gpu_count,) if gpu_count is not None else (1, 2, 4, 8):
            payload = self.backend._request("GET", "/sandbox/gpu-availability", params={
                **self.scope, "gpu_count": count, "spot": spot,
            })
            if not isinstance(payload, dict) or not isinstance(payload.get("gpus"), list):
                raise PrimeApiError("Malformed Prime sandbox GPU availability response.")
            for row in payload["gpus"]:
                gpu = row.get("gpu_type")
                if row.get("available") is not True or gpu not in GPU_RATES:
                    continue
                if gpu_type and gpu_type.upper().replace("-", "_").replace(" ", "_") not in {
                    gpu, gpu.rsplit("_", 1)[0], gpu.removesuffix("B_96GB"),
                }:
                    continue
                offers.append(sandbox_offer(gpu, count, spot))
        return offers

    def create(self, config: DeploymentConfig, offer: ComputeOffer, launch: PrimeLaunchSpec, minutes: int) -> str:
        options = prime_provider_options(config)
        volume = options.volume
        model_bytes = expected_model_bytes(config)
        if not volume and model_bytes > ((offer.disk_default_gb or 0) - 16) * 2**30:
            raise ValueError("Model exceeds sandbox root disk capacity. Provide a private --prime-volume.")
        payload = {
            **self.scope, **sandbox_runtime(config, launch),
            "name": config.app_name or f"llp-prime-{config.backend.value}", "labels": [LABEL, "spot" if offer.is_spot else "on-demand"],
            "gpu_type": "RTX_PRO_6000" if offer.gpu_type == "RTX_PRO_6000B_96GB" else offer.gpu_type,
            "gpu_count": offer.gpu_count, "spot": offer.is_spot, "cpu_cores": offer.vcpu_default,
            "memory_gb": offer.memory_default_gb, "disk_size_gb": offer.disk_default_gb,
            "timeout_minutes": minutes, "idempotency_key": secrets.token_hex(16),
        }
        if volume:
            if not re.fullmatch(r"[a-z0-9]([a-z0-9-]{0,38}[a-z0-9])?", volume):
                raise ValueError("Use the bare name of an existing private Prime sandbox volume.")
            info = self.backend._request("GET", f"/sandbox/volumes/{volume}", params=self.scope)
            if str(info.get("visibility")).lower() != "private":
                raise ValueError("Prime model caches require a private volume.")
            if info.get("size_gb") and model_bytes > float(info["size_gb"]) * 2**30:
                raise ValueError(f"Model exceeds the capacity of Prime volume {volume}.")
            payload["volumes"] = [{"name": volume, "mount_path": "/data"}]

        def submit() -> str:
            created = self.backend._request("POST", "/sandbox", json_payload=payload, timeout=60)
            return SANDBOX_PREFIX + _id(created.get("id") if isinstance(created, dict) else None)

        try:
            return submit()
        except PrimeApiError as exc:
            if exc.status_code == 403 and not offer.is_spot:
                raise PrimeApiError(f"{exc} On-demand GPU sandboxes require beta access; --spot is interruptible.") from exc
            if exc.status_code is not None and exc.status_code < 500:
                raise
        # Only replay the original idempotency key after an ambiguous response.
        try:
            return submit()
        except PrimeApiError as exc:
            raise SandboxCreationUnconfirmed(
                f"{exc} Creation unconfirmed. Check `launchpad list --provider prime` for "
                f"{config.app_name} before retrying; billing may continue."
            ) from exc

    def publish(self, resource_id: str) -> str:
        sid = _id(resource_id.removeprefix(SANDBOX_PREFIX))
        network = self.backend._request("POST", "/sandbox/networks", json_payload={
            **self.scope, "name": f"llp-{sid}", "rules": [{"from": "internet", "to": "tag:inference", "ports": [8000]}],
        })
        nid = _id(network["id"])
        self.backend._request("PUT", f"/sandbox/networks/{nid}/members/{sid}", json_payload={"tags": ["inference"]})
        return sandbox_url(resource_id)

    @staticmethod
    def verify_auth(endpoint: str) -> None:
        response = requests.post(f"{endpoint}/v1/chat/completions", json={}, timeout=10, allow_redirects=False)
        if response.status_code not in {401, 403}:
            raise PrimeApiError("Sandbox did not reject an unauthenticated inference request.")

    def publish_cache(self, resource_id: str, volume: str) -> None:
        sid = _id(resource_id.removeprefix(SANDBOX_PREFIX))
        result = self.backend._request("POST", f"/sandbox/{sid}/volumes/{volume}/publish")
        checkpoint = _id(result["id"])
        deadline = time.monotonic() + 300
        while result.get("state") != "DURABLE":
            if result.get("state") in {"FAILED", "ERROR"} or result.get("error") or time.monotonic() >= deadline:
                raise PrimeApiError(f"Prime volume checkpoint {checkpoint} did not become durable.")
            time.sleep(3)
            result = self.backend._request("GET", f"/sandbox/checkpoints/{checkpoint}")

    def list_active(self) -> list[dict[str, Any]]:
        rows = []
        page = 1
        while True:
            payload = self.backend._request("GET", "/sandbox", params={
                **self.scope, "labels": [LABEL], "is_active": True, "page": page, "per_page": 100,
            })
            for row in payload["sandboxes"]:
                rows.append({**row, "id": SANDBOX_PREFIX + _id(row["id"])})
            if not payload.get("has_next"):
                return rows
            page += 1

    def get(self, resource_id: str) -> dict[str, Any]:
        sid = _id(resource_id.removeprefix(SANDBOX_PREFIX))
        row = self.backend._request("GET", f"/sandbox/{sid}")
        return {**row, "id": resource_id}

    def logs(self, resource_id: str, tail: int) -> list[str]:
        sid = _id(resource_id.removeprefix(SANDBOX_PREFIX))
        result = self.backend._request("GET", f"/sandbox/{sid}/logs")
        return [redact_runtime_log(line) for line in result["logs"].splitlines()[-tail:]]

    def delete(self, resource_id: str) -> None:
        sid = _id(resource_id.removeprefix(SANDBOX_PREFIX))
        try:
            result = self.backend._request("DELETE", f"/sandbox/{sid}")
            if not isinstance(result, dict) or result.get("success") is not True:
                raise PrimeApiError(f"Prime did not confirm deletion of sandbox {sid}.")
        except PrimeApiError as exc:
            if exc.status_code not in (404, 410):
                raise
        self.remove_network(resource_id)

    def remove_network(self, resource_id: str) -> None:
        sid = _id(resource_id.removeprefix(SANDBOX_PREFIX))
        networks = self.backend._request("GET", "/sandbox/networks", params=self.scope)
        for network in networks["networks"]:
            if network["name"] == f"llp-{sid}":
                try:
                    self.backend._request("DELETE", f"/sandbox/networks/{_id(network['id'])}")
                except PrimeApiError as exc:
                    if exc.status_code != 404:
                        raise

"""Prime Intellect REST integration for GPU offer and pod lifecycle management."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import Any

import requests

from ..protocol.enums import BackendType, ComputeProvider
from ..protocol.models import ComputeOffer, DeploymentConfig, EndpointInfo
from .coerce import optional_float
from .config import SETTINGS_DIR
from .diagnostics import log_exception
from .naming import infer_instance_from_app_name
from .offer_cache import (
    DEFAULT_OFFER_CACHE_MAX_ENTRIES,
    DEFAULT_OFFER_CACHE_STALE_SECONDS,
    DEFAULT_OFFER_CACHE_TTL_SECONDS,
    OfferDiscoveryCache,
)
from .prime_auth import PrimeApiError, PrimeConfig, load_prime_config
from .prime_sandbox import PrimeSandboxes, SANDBOX_PREFIX
from .prime_offers import (
    PRIME_DEFAULT_BOOTSTRAP_IMAGE as PRIME_DEFAULT_BOOTSTRAP_IMAGE,
    PRIME_VRAM_HEADROOM_FACTOR as PRIME_VRAM_HEADROOM_FACTOR,
    PrimeDiskOffer as PrimeDiskOffer,
    PrimeLaunchSpec as PrimeLaunchSpec,
    _dict,
    _optional_int,
    cached_hourly_rate as _cached_hourly_rate,
    default_prime_container_image as default_prime_container_image,
    is_compatible_prime_offer as is_compatible_prime_offer,
    is_prime_gpu_offer as is_prime_gpu_offer,
    parse_prime_offer as parse_prime_offer,
    preferred_prime_offer_image as preferred_prime_offer_image,
    prime_networking_runtime as prime_networking_runtime,
    prime_offer_gpu_memory_gb as prime_offer_gpu_memory_gb,
    prime_offer_id as prime_offer_id,
    prime_offer_matches_location as prime_offer_matches_location,
    prime_offer_satisfies_vram as prime_offer_satisfies_vram,
    prime_pod_hourly_rate as _prime_pod_hourly_rate,
    prime_pod_started_at as _prime_pod_started_at,
    prime_runtime as prime_runtime,
    prime_stock_availability as prime_stock_availability,
    resolve_prime_launch_spec as resolve_prime_launch_spec,
    select_prime_offer as select_prime_offer,
    supports_prime_image as supports_prime_image,
)
from .prime_runtime import (
    LLAMACPP_FIT_LOG_VERBOSITY as LLAMACPP_FIT_LOG_VERBOSITY,
    PRIME_FIT_FILE_VARIABLE as PRIME_FIT_FILE_VARIABLE,
    PRIME_RUNTIME_CONTAINER_NAME as PRIME_RUNTIME_CONTAINER_NAME,
    PRIME_RUNTIME_ROOT as PRIME_RUNTIME_ROOT,
    PRIME_TUNNEL_ID_NAME as PRIME_TUNNEL_ID_NAME,
    PRIME_TUNNEL_LABEL as PRIME_TUNNEL_LABEL,
    PRIME_TUNNEL_LOG_PATH as PRIME_TUNNEL_LOG_PATH,
    PRIME_TUNNEL_PID_PATH as PRIME_TUNNEL_PID_PATH,
    build_bootstrap_docker_command,
    build_bootstrap_script,
    build_docker_env_file,
    build_probe_config,
    build_runtime_env,
    build_tunnel_config,
    build_tunnel_start_script,
    expected_model_bytes,
    format_runtime_load_detail,
    parse_docker_byte_count,
    parse_runtime_image_progress,
    parse_runtime_progress_output,
    redact_runtime_log,
    runtime_failure_detail as runtime_failure_detail,
)
from .provider_options import prime_provider_options

PRIME_POD_PREFIX = "llp-prime-"
PRIME_BOOTSTRAP_SSH_KEY_NAME = "llm-launchpad-bootstrap"
PRIME_BOOTSTRAP_SSH_KEY_PATH = SETTINGS_DIR / "prime" / "bootstrap_ed25519"
PRIME_KNOWN_HOSTS_DIR = SETTINGS_DIR / "prime" / "known_hosts"


@dataclass(frozen=True)
class PrimeTunnel:
    """Prime Tunnel registration and its ephemeral client credentials."""

    tunnel_id: str
    hostname: str
    url: str
    name: str = ""
    frp_token: str = ""
    binding_secret: str = ""
    server_host: str = ""
    server_port: int = 7000
    expires_at: str = ""
    status: str = ""
    labels: tuple[str, ...] = ()


def _format_prime_error_value(value: Any, *, field: str = "") -> str:
    """Format Prime/FastAPI error payloads without echoing submitted values."""

    if isinstance(value, str):
        value = value.strip()
        return f"{field}: {value}" if field and value else value
    if isinstance(value, list):
        parts = [_format_prime_error_value(item) for item in value]
        return "; ".join(part for part in parts if part)
    if not isinstance(value, dict):
        return ""

    location = value.get("loc")
    message = value.get("msg") or value.get("message")
    if message:
        location_text = ""
        if isinstance(location, (list, tuple)):
            location_text = ".".join(str(item) for item in location if str(item))
        elif location:
            location_text = str(location)
        return _format_prime_error_value(message, field=location_text or field)

    for key in ("detail", "error", "errors", "reason"):
        if key not in value:
            continue
        detail = _format_prime_error_value(value[key], field=field)
        if detail:
            return detail

    parts: list[str] = []
    for key, item in value.items():
        # FastAPI includes the rejected input and validation context. Neither is
        # needed to explain the failure, and an env-var input may be a secret.
        if key in {"input", "ctx", "url", "type", "loc"}:
            continue
        detail = _format_prime_error_value(item, field=str(key))
        if detail:
            parts.append(detail)
    return "; ".join(parts)


def _prime_error_detail(payload: Any, fallback_text: str = "") -> str:
    """Extract a concise validation message from any documented error shape."""

    detail = _format_prime_error_value(payload)
    if not detail:
        detail = fallback_text.strip()
    return detail[:2000]


def _pod_tunnel_label(pod_id: str) -> str:
    """Return a stable label that associates a Prime Tunnel with one pod."""

    clean = re.sub(r"[^A-Za-z0-9_.:-]+", "-", pod_id.strip())
    if not clean:
        raise ValueError("Prime Tunnel requires a pod ID.")
    return f"pod:{clean}"


def _parse_prime_tunnel(payload: Any, *, credentials_required: bool) -> PrimeTunnel:
    """Validate and normalize one Prime Tunnel response."""

    if not isinstance(payload, dict):
        raise PrimeApiError("Prime Tunnel response was not an object.")
    tunnel_id = str(payload.get("tunnel_id") or "").strip()
    hostname = str(payload.get("hostname") or "").strip()
    url = str(payload.get("url") or "").strip().rstrip("/")
    frp_token = str(payload.get("frp_token") or "").strip()
    binding_secret = str(payload.get("binding_secret") or "").strip()
    server_host = str(payload.get("server_host") or "").strip()
    try:
        server_port = int(payload.get("server_port") or 7000)
    except (TypeError, ValueError) as exc:
        raise PrimeApiError("Prime Tunnel returned an invalid server port.") from exc
    required = {
        "tunnel ID": tunnel_id,
        "hostname": hostname,
        "HTTPS URL": url,
    }
    if credentials_required:
        required.update({"frpc token": frp_token, "binding secret": binding_secret, "server host": server_host,})
    missing = [label for label, value in required.items() if not value]
    if missing:
        raise PrimeApiError("Prime Tunnel response is missing " + ", ".join(missing) + ".")
    if not url.startswith("https://"):
        raise PrimeApiError("Prime Tunnel did not return an HTTPS URL.")
    raw_labels = payload.get("labels")
    labels = (
        tuple(str(label) for label in raw_labels if str(label).strip())
        if isinstance(raw_labels, list)
        else ()
    )
    return PrimeTunnel(
        tunnel_id=tunnel_id,
        hostname=hostname,
        url=url,
        name=str(payload.get("name") or "").strip(),
        frp_token=frp_token,
        binding_secret=binding_secret,
        server_host=server_host,
        server_port=server_port,
        expires_at=str(payload.get("expires_at") or "").strip(),
        status=str(payload.get("status") or "").strip(),
        labels=labels,
    )


_PRIME_OFFER_CACHE: OfferDiscoveryCache[ComputeOffer] = OfferDiscoveryCache(
    ttl_seconds=DEFAULT_OFFER_CACHE_TTL_SECONDS,
    stale_seconds=DEFAULT_OFFER_CACHE_STALE_SECONDS,
    max_entries=DEFAULT_OFFER_CACHE_MAX_ENTRIES,
)


def clear_prime_offer_cache() -> None:
    """Clear the process-local Prime offer discovery cache."""
    _PRIME_OFFER_CACHE.clear()


class PrimeBackend:
    """Small requests-based client compatible with Prime CLI authentication state."""

    def __init__(
        self,
        config: PrimeConfig | None = None,
        session: requests.Session | None = None,
        timeout: float = 30.0,
        ssh_private_key_path: Path | None = None,
    ) -> None:
        self.config = config or load_prime_config()
        self.session = session or requests.Session()
        self.timeout = timeout
        self.ssh_private_key_path = ssh_private_key_path or PRIME_BOOTSTRAP_SSH_KEY_PATH
        self._runtime_byte_samples: dict[str, int] = {}
        self.sandboxes = PrimeSandboxes(self) if self.config.uses_sandboxes else None

    def preflight(self) -> tuple[bool, str]:
        if not self.config.api_key:
            return False, "Prime authentication missing. Run: llm-launchpad prime-auth login"
        try:
            if self.sandboxes:
                try:
                    self._request("GET", "/sandbox", params={"per_page": 1, **self.sandboxes.scope})
                except PrimeApiError as exc:
                    if exc.status_code != 403:
                        raise
                    self._request("GET", "/pods", params={"offset": 0, "limit": 1})
            else:
                self._request("GET", "/pods", params={"offset": 0, "limit": 1})
        except PrimeApiError as exc:
            return False, f"Prime authentication failed: {exc}"
        return True, ""

    @staticmethod
    def _public_key_identity(value: str) -> str:
        """Normalize an OpenSSH public key without its mutable comment."""
        parts = value.strip().split()
        return " ".join(parts[:2]) if len(parts) >= 2 else value.strip()

    def _ensure_bootstrap_key_files(self) -> str:
        """Create Launchpad's dedicated Prime bootstrap key when absent."""
        private_path = self.ssh_private_key_path
        public_path = Path(f"{private_path}.pub")
        private_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(private_path.parent, 0o700)
        except OSError:
            log_exception("Could not restrict Prime key directory permissions")

        if not private_path.exists():
            try:
                result = subprocess.run(
                    [
                        "ssh-keygen",
                        "-q",
                        "-t",
                        "ed25519",
                        "-N",
                        "",
                        "-C",
                        PRIME_BOOTSTRAP_SSH_KEY_NAME,
                        "-f",
                        str(private_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("ssh-keygen is required for Prime portable launches.") from exc
            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip()
                raise RuntimeError(f"Could not create the Prime bootstrap SSH key: {detail}")

        if not public_path.exists():
            try:
                result = subprocess.run(
                    ["ssh-keygen", "-y", "-f", str(private_path)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("ssh-keygen is required for Prime portable launches.") from exc
            if result.returncode != 0 or not result.stdout.strip():
                raise RuntimeError("Could not derive the Prime bootstrap public SSH key.")
            public_path.write_text(f"{result.stdout.strip()} {PRIME_BOOTSTRAP_SSH_KEY_NAME}\n", encoding="utf-8")

        try:
            os.chmod(private_path, 0o600)
            os.chmod(public_path, 0o644)
        except OSError:
            log_exception("Could not restrict Prime SSH key file permissions")
        return public_path.read_text(encoding="utf-8").strip()

    def ensure_bootstrap_ssh_key(self) -> str:
        """Return the Prime key ID for Launchpad's dedicated bootstrap key."""
        public_key = self._ensure_bootstrap_key_files()
        wanted = self._public_key_identity(public_key)
        payload = self._request("GET", "/ssh_keys/", params={"offset": 0, "limit": 100})
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        for row in rows:
            if not isinstance(row, dict):
                continue
            if self._public_key_identity(str(row.get("publicKey") or "")) == wanted:
                key_id = str(row.get("id") or "").strip()
                if key_id:
                    return key_id
        created = self._request(
            "POST",
            "/ssh_keys/",
            json_payload={"name": PRIME_BOOTSTRAP_SSH_KEY_NAME, "publicKey": public_key},
        )
        key_id = str(created.get("id") or "").strip() if isinstance(created, dict) else ""
        if not key_id:
            raise PrimeApiError("Prime did not return an ID for the bootstrap SSH key.")
        return key_id

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        if not self.config.api_key:
            raise PrimeApiError("Prime API key is not configured.", status_code=401)
        url = f"{self.config.base_url}/api/v1/{path.lstrip('/')}"
        try:
            response = self.session.request(
                method,
                url,
                params=params,
                json=json_payload,
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                allow_redirects=False,
                timeout=timeout or self.timeout,
            )
        except requests.RequestException as exc:
            raise PrimeApiError(f"Prime API request failed: {exc}") from exc
        if 200 <= response.status_code < 300:
            if not response.content:
                return None
            try:
                return response.json()
            except ValueError as exc:
                raise PrimeApiError("Prime API returned malformed JSON.") from exc
        payload: Any = None
        try:
            payload = response.json()
        except ValueError:
            pass
        detail = _prime_error_detail(payload, response.text or "")
        if json_payload and path == "/sandbox":
            for secret in json_payload.get("secrets", {}).values():
                if secret:
                    detail = detail.replace(secret, "[redacted]")
        labels = {401: "authentication failed", 403: "permission denied", 402: "insufficient balance"}
        label = labels.get(response.status_code, f"HTTP {response.status_code}")
        message = f"Prime API {label}"
        if detail:
            message = f"{message}: {detail}"
        raise PrimeApiError(message, status_code=response.status_code, detail=detail)


    def list_offers(
        self,
        *,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        region: str | None = None,
        disk_id: str | None = None,
        force_refresh: bool = False,
        spot: bool = False,
    ) -> list[ComputeOffer]:
        if self.sandboxes and (region or disk_id):
            raise PrimeApiError("Prime sandboxes do not support legacy pod disks or region selection.")
        if spot and not self.sandboxes:
            raise PrimeApiError("Spot mode requires Prime GPU Sandboxes.")
        if not self.config.api_key:
            raise PrimeApiError("Prime API key is not configured.", status_code=401)
        params: dict[str, Any] = {}
        if gpu_type:
            params["gpu_type"] = gpu_type
        if gpu_count is not None:
            params["gpu_count"] = gpu_count
        if disk_id:
            params["disks"] = [disk_id]
        if self.sandboxes:
            params["spot"] = spot
        cache_key = _PRIME_OFFER_CACHE.make_key(
            credential=self.config.api_key,
            query=params,
            scope=f"prime:{self.config.base_url}:{self.config.team_id or ''}",
        )
        fresh, stale = _PRIME_OFFER_CACHE.lookup(
            cache_key, force_refresh=force_refresh, now=time.monotonic(),
        )
        if fresh is not None:
            return [row for row in fresh if prime_offer_matches_location(row, region)]
        try:
            if self.sandboxes:
                gpu_rows = self.sandboxes.offers(gpu_type, gpu_count, spot)
            else:
                gpu_rows = [
                    row
                    for item in self._iter_availability("/availability/gpus", params)
                    if is_prime_gpu_offer(row := parse_prime_offer(item))
                ]
        except PrimeApiError as exc:
            if exc.status_code == 429 and stale is not None and not (self.sandboxes and force_refresh):
                return [row for row in stale if prime_offer_matches_location(row, region)]
            raise
        _PRIME_OFFER_CACHE.store(cache_key, tuple(gpu_rows), now=time.monotonic())
        return [row for row in gpu_rows if prime_offer_matches_location(row, region)]

    def _iter_availability(
        self, path: str, params: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        query = params or {}
        page_size = 100
        page = 1
        while True:
            payload = self._request("GET", path, params={**query, "page": page, "page_size": page_size})
            payload = _dict(payload)
            page_rows = payload.get("items", [])
            yield from (item for item in page_rows if isinstance(item, dict))
            if len(page_rows) < page_size:
                return
            total = _optional_int(payload.get("totalCount"))
            if total and page * page_size >= total:
                return
            page += 1

    def list_disk_offers(self) -> list[PrimeDiskOffer]:
        """Return live persistent-disk availability without leaking provider shapes."""
        rows: list[PrimeDiskOffer] = []
        for item in self._iter_availability("/availability/disks"):
            spec = _dict(item.get("spec"))
            rows.append(
                PrimeDiskOffer(
                    cloud_id=str(item.get("cloudId") or ""),
                    provider_name=str(item.get("provider") or ""),
                    data_center=str(item.get("dataCenter") or ""),
                    country=str(item.get("country") or ""),
                    region=str(item.get("region") or ""),
                    stock_status=str(item.get("stockStatus") or ""),
                    price_per_gb_hour=optional_float(spec.get("pricePerUnit")),
                    minimum_size_gb=_optional_int(spec.get("minCount")),
                    maximum_size_gb=_optional_int(spec.get("maxCount")),
                    raw=item,
                )
            )
        return rows

    def create_disk(
        self,
        offer: PrimeDiskOffer,
        *,
        size_gb: int,
        name: str,
    ) -> dict[str, Any]:
        """Create one persistent disk from an exact availability row."""
        if size_gb <= 0:
            raise ValueError("Prime disk size must be greater than zero.")
        if offer.minimum_size_gb is not None and size_gb < offer.minimum_size_gb:
            raise ValueError(f"Prime disk size must be at least {offer.minimum_size_gb} GB.")
        if offer.maximum_size_gb is not None and size_gb > offer.maximum_size_gb:
            raise ValueError(f"Prime disk size must be at most {offer.maximum_size_gb} GB.")
        payload: dict[str, Any] = {
            "disk": {
                "size": size_gb,
                "name": name,
                "country": offer.country or None,
                "cloudId": offer.cloud_id or None,
                "dataCenterId": offer.data_center or None,
            },
            "provider": {"type": offer.provider_name},
        }
        payload["disk"] = {
            key: value for key, value in payload["disk"].items() if value is not None
        }
        if self.config.team_id:
            payload["team"] = {"teamId": self.config.team_id}
        result = self._request("POST", "/disks", json_payload=payload, timeout=60)
        if not isinstance(result, dict):
            raise PrimeApiError("Prime create-disk response was not an object.")
        return result

    def get_disk(self, disk_id: str) -> dict[str, Any]:
        """Return one persistent disk."""
        payload = self._request("GET", f"/disks/{disk_id}")
        if not isinstance(payload, dict):
            raise PrimeApiError("Prime disk response was not an object.")
        return payload

    def list_disks(self) -> list[dict[str, Any]]:
        """Return every persistent disk on the account, across pages."""
        rows: list[dict[str, Any]] = []
        offset = 0
        limit = 100
        while True:
            payload = self._request("GET", "/disks", params={"offset": offset, "limit": limit})
            page_rows = payload.get("data", []) if isinstance(payload, dict) else []
            rows.extend(row for row in page_rows if isinstance(row, dict))
            total = (
                optional_float(payload.get("total_count", payload.get("totalCount")))
                if isinstance(payload, dict)
                else None
            )
            offset += len(page_rows)
            if len(page_rows) < limit or (total is not None and offset >= total):
                break
        return rows

    def delete_disk(self, disk_id: str) -> None:
        """Permanently terminate one persistent disk."""
        self._request("DELETE", f"/disks/{disk_id}")

    def create_tunnel(
        self,
        pod_id: str,
        *,
        name: str,
        local_port: int = 8000,
    ) -> PrimeTunnel:
        """Register an authenticated Prime reverse tunnel for one pod."""
        if not 1 <= local_port <= 65535:
            raise ValueError("Prime Tunnel local port must be between 1 and 65535.")
        payload: dict[str, Any] = {
            "name": (name.strip() or f"llm-launchpad-{pod_id}")[:64],
            "local_port": local_port,
            "labels": [PRIME_TUNNEL_LABEL, _pod_tunnel_label(pod_id)],
        }
        if self.config.team_id:
            payload["teamId"] = self.config.team_id
        result = self._request("POST", "/tunnel", json_payload=payload, timeout=60)
        return _parse_prime_tunnel(result, credentials_required=True)

    def get_tunnel(self, tunnel_id: str) -> PrimeTunnel | None:
        """Return an active Prime Tunnel, or ``None`` after it is removed."""
        try:
            result = self._request("GET", f"/tunnel/{tunnel_id}")
        except PrimeApiError as exc:
            if exc.status_code == 404:
                return None
            raise
        return _parse_prime_tunnel(result, credentials_required=False)

    def list_tunnels(self) -> list[PrimeTunnel]:
        """List active Prime Tunnels for the configured user or team."""
        rows: list[PrimeTunnel] = []
        page = 1
        per_page = 100
        while True:
            params: dict[str, Any] = {"page": page, "perPage": per_page}
            if self.config.team_id:
                params["teamId"] = self.config.team_id
            result = self._request("GET", "/tunnel", params=params)
            payload_rows = result.get("tunnels", []) if isinstance(result, dict) else []
            rows.extend(
                _parse_prime_tunnel(item, credentials_required=False)
                for item in payload_rows
                if isinstance(item, dict)
            )
            has_next = bool(result.get("has_next")) if isinstance(result, dict) else False
            total = _optional_int(result.get("total")) if isinstance(result, dict) else None
            if not payload_rows:
                break
            if not has_next and (total is None or len(rows) >= total):
                break
            page += 1
        return rows

    def delete_tunnel(self, tunnel_id: str) -> None:
        """Delete one Prime Tunnel, tolerating an already-removed registration."""
        try:
            self._request("DELETE", f"/tunnel/{tunnel_id}")
        except PrimeApiError as exc:
            if exc.status_code != 404:
                raise

    def delete_tunnels_for_pod(self, pod_id: str) -> list[str]:
        """Delete every Launchpad tunnel associated with a pod."""
        pod_label = _pod_tunnel_label(pod_id)
        tunnel_ids = [
            tunnel.tunnel_id
            for tunnel in self.list_tunnels()
            if PRIME_TUNNEL_LABEL in tunnel.labels and pod_label in tunnel.labels
        ]
        for tunnel_id in tunnel_ids:
            self.delete_tunnel(tunnel_id)
        return tunnel_ids

    def create_pod(self, config: DeploymentConfig, offer: ComputeOffer) -> dict[str, Any]:
        options = prime_provider_options(config)
        launch = resolve_prime_launch_spec(config)
        if not supports_prime_image(offer, launch.offer_image):
            raise ValueError(f"Prime offer {offer.id} does not support runtime image {launch.offer_image}.")
        raw = offer.raw
        pod: dict[str, Any] = {
            "name": config.app_name,
            "cloudId": offer.cloud_id,
            "gpuType": offer.gpu_type,
            "socket": offer.socket or raw.get("socket") or "PCIe",
            "gpuCount": offer.gpu_count,
            "image": launch.offer_image,
            "dataCenterId": offer.data_center,
            "country": offer.country,
            "security": offer.security,
            "diskSize": offer.disk_default_gb,
            "vcpus": offer.vcpu_default,
            "memory": offer.memory_default_gb,
            "autoRestart": False,
        }
        pod["sshKeyId"] = self.ensure_bootstrap_ssh_key()
        pod = {key: value for key, value in pod.items() if value is not None}
        payload: dict[str, Any] = {
            "pod": pod,
            "provider": {"type": offer.provider_name},
        }
        if options.disk_id:
            payload["disks"] = [options.disk_id]
        if self.config.team_id:
            payload["team"] = {"teamId": self.config.team_id}
        result = self._request("POST", "/pods", json_payload=payload, timeout=60)
        if not isinstance(result, dict):
            raise PrimeApiError("Prime create-pod response was not an object.")
        return result


    @staticmethod
    def runtime_env(config: DeploymentConfig) -> dict[str, str]:
        return build_runtime_env(config)

    @staticmethod
    def _docker_env_file(config: DeploymentConfig) -> str:
        return build_docker_env_file(config, PrimeBackend.runtime_env(config))

    @staticmethod
    def _probe_config(config: DeploymentConfig) -> str:
        return build_probe_config(config)

    @staticmethod
    def _bootstrap_docker_command(
        config: DeploymentConfig,
        launch: PrimeLaunchSpec,
    ) -> list[str]:
        return build_bootstrap_docker_command(config, launch)

    @staticmethod
    def _bootstrap_script(config: DeploymentConfig, launch: PrimeLaunchSpec) -> str:
        return build_bootstrap_script(config, launch, PrimeBackend._bootstrap_docker_command(config, launch))

    @staticmethod
    def _tunnel_config(tunnel: PrimeTunnel, *, local_port: int = 8000) -> str:
        return build_tunnel_config(tunnel, local_port=local_port)

    @staticmethod
    def _tunnel_start_script(*, cache_filename: str = "frpc") -> str:
        return build_tunnel_start_script(cache_filename=cache_filename)

    @staticmethod
    def _redact_runtime_log(value: str) -> str:
        return redact_runtime_log(value)

    @staticmethod
    def _expected_model_bytes(config: DeploymentConfig) -> int:
        return expected_model_bytes(config)

    @staticmethod
    def _parse_docker_byte_count(value: str) -> int | None:
        return parse_docker_byte_count(value)

    @staticmethod
    def _parse_runtime_progress_output(stdout: str) -> tuple[str, int, int]:
        return parse_runtime_progress_output(stdout)

    @staticmethod
    def _runtime_load_detail(
        *,
        network: str,
        cache_bytes: int,
        expected_bytes: int,
        growing: bool | None = None,
    ) -> str:
        return format_runtime_load_detail(
            network=network,
            cache_bytes=cache_bytes,
            expected_bytes=expected_bytes,
            growing=growing,
        )

    @staticmethod
    def _parse_runtime_image_progress(stdout: str) -> tuple[str, bool, int | None]:
        return parse_runtime_image_progress(stdout)


    @staticmethod
    def _ssh_connection(pod: dict[str, Any]) -> tuple[str, str | None]:
        value = pod.get("sshConnection")
        if isinstance(value, list):
            value = next((item for item in value if item), "")
        tokens = shlex.split(str(value or ""))
        target = next((token for token in tokens if "@" in token and not token.startswith("-")), "")
        if not re.fullmatch(r"[A-Za-z0-9._-]+@[A-Za-z0-9.:\[\]-]+", target):
            raise ValueError("Prime pod is active but has no valid SSH connection.")
        port: str | None = None
        for index, token in enumerate(tokens[:-1]):
            if token == "-p" and tokens[index + 1].isdigit():
                port = tokens[index + 1]
                break
        return target, port

    def _ssh_args(self, pod: dict[str, Any]) -> list[str]:
        if not self.ssh_private_key_path.exists():
            raise ValueError("Launchpad's Prime bootstrap SSH key is missing; the pod cannot be managed.")
        target, port = self._ssh_connection(pod)
        pod_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(pod.get("id") or "pod"))
        PRIME_KNOWN_HOSTS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(PRIME_KNOWN_HOSTS_DIR, 0o700)
        except OSError:
            log_exception("Could not restrict Prime known-hosts directory permissions")
        args = [
            "ssh",
            "-i",
            str(self.ssh_private_key_path),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            f"UserKnownHostsFile={PRIME_KNOWN_HOSTS_DIR / pod_id}",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ConnectTimeout=20",
        ]
        if port:
            args.extend(["-p", port])
        args.append(target)
        return args

    def _run_ssh(
        self,
        pod: dict[str, Any],
        command: str,
        *,
        input_text: str | None = None,
        timeout: float = 60.0,
    ) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                [*self._ssh_args(pod), command],
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("OpenSSH is required for Prime portable launches.") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Timed out connecting to the Prime pod over SSH.") from exc

    def _run_ssh_bytes(
        self,
        pod: dict[str, Any],
        command: str,
        *,
        input_data: bytes | None = None,
        timeout: float = 60.0,
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(
                [*self._ssh_args(pod), command],
                input=input_data,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("OpenSSH is required for Prime portable launches.") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Timed out connecting to the Prime pod over SSH.") from exc

    @staticmethod
    def _privileged_shell_command(command: str) -> str:
        """Run as root directly, or use passwordless sudo for non-root images."""
        quoted = shlex.quote(command)
        return (
            'if [ "$(id -u)" -eq 0 ]; then '
            f"sh -c {quoted}; "
            "elif command -v sudo >/dev/null 2>&1; then "
            f"sudo -n sh -c {quoted}; "
            "else echo 'Prime image requires root or passwordless sudo' >&2; exit 127; fi"
        )

    def _run_privileged_ssh(
        self,
        pod: dict[str, Any],
        command: str,
        *,
        input_text: str | None = None,
        timeout: float = 60.0,
    ) -> subprocess.CompletedProcess[str]:
        return self._run_ssh(pod, self._privileged_shell_command(command), input_text=input_text, timeout=timeout)

    def _run_privileged_ssh_bytes(
        self,
        pod: dict[str, Any],
        command: str,
        *,
        input_data: bytes | None = None,
        timeout: float = 60.0,
    ) -> subprocess.CompletedProcess[bytes]:
        return self._run_ssh_bytes(pod, self._privileged_shell_command(command), input_data=input_data, timeout=timeout)

    def _prepare_remote_runtime_dir(self, pod: dict[str, Any], filename: str) -> str:
        if not re.fullmatch(r"[a-z][a-z0-9_.-]*", filename):
            raise ValueError(f"Invalid Prime runtime filename: {filename}")
        directory = self._run_privileged_ssh(pod, f"install -d -m 700 {PRIME_RUNTIME_ROOT}")
        if directory.returncode != 0:
            raise RuntimeError(
                "Could not prepare the Prime runtime directory: "
                f"{(directory.stderr or directory.stdout).strip()}"
            )
        return f"{PRIME_RUNTIME_ROOT}/{filename}"

    def _write_remote_runtime_file(
        self,
        pod: dict[str, Any],
        filename: str,
        content: str,
        *,
        mode: str,
    ) -> None:
        path = self._prepare_remote_runtime_dir(pod, filename)
        written = self._run_privileged_ssh(pod, f"umask 077; cat > {path}", input_text=content)
        if written.returncode != 0:
            raise RuntimeError(
                f"Could not upload {filename} to the Prime pod: "
                f"{(written.stderr or written.stdout).strip()}"
            )
        changed = self._run_privileged_ssh(pod, f"chmod {mode} {path}")
        if changed.returncode != 0:
            raise RuntimeError(f"Could not secure {filename} on the Prime pod.")

    def _write_remote_runtime_bytes(
        self,
        pod: dict[str, Any],
        filename: str,
        content: bytes,
        *,
        mode: str,
        timeout: float = 180.0,
    ) -> None:
        path = self._prepare_remote_runtime_dir(pod, filename)
        written = self._run_privileged_ssh_bytes(pod, f"umask 077; cat > {path}", input_data=content, timeout=timeout)
        if written.returncode != 0:
            detail = (written.stderr or written.stdout or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(f"Could not upload {filename} to the Prime pod: {detail}")
        changed = self._run_privileged_ssh(pod, f"chmod {mode} {path}")
        if changed.returncode != 0:
            raise RuntimeError(f"Could not secure {filename} on the Prime pod.")


    def start_bootstrap_runtime(
        self,
        config: DeploymentConfig,
        pod: dict[str, Any],
    ) -> None:
        """Upload and asynchronously start a portable inference runtime."""
        launch = resolve_prime_launch_spec(config)
        if launch.build_recipe:
            self._write_remote_runtime_file(pod, "runtime.dockerfile", launch.build_recipe, mode="644")
        self._write_remote_runtime_file(pod, "expected-bytes", f"{self._expected_model_bytes(config)}\n", mode="644")
        self._write_remote_runtime_file(pod, "bootstrap.sh", self._bootstrap_script(config, launch), mode="700")
        try:
            self._write_remote_runtime_file(pod, "runtime.env", self._docker_env_file(config), mode="600")
            self._write_remote_runtime_file(pod, "probe.curl", self._probe_config(config), mode="600")
            started = self._run_privileged_ssh(
                pod,
                f"nohup {PRIME_RUNTIME_ROOT}/bootstrap.sh > {PRIME_RUNTIME_ROOT}/bootstrap.log 2>&1 </dev/null &",
            )
            if started.returncode != 0:
                raise RuntimeError(
                    "Could not start the Prime runtime bootstrap: "
                    f"{(started.stderr or started.stdout).strip()}"
                )
        except BaseException:
            self._run_privileged_ssh(pod, f"rm -f {PRIME_RUNTIME_ROOT}/runtime.env {PRIME_RUNTIME_ROOT}/probe.curl")
            raise

    def start_idle_watchdog(
        self,
        pod: dict[str, Any],
        pod_id: str,
        endpoint_api_key: str,
        idle_seconds: int,
    ) -> None:
        """Let the pod delete itself once idle, with the user's opted-in key."""
        from .idle_watchdog import (
            WATCHDOG_SCRIPT_NAME,
            WatchdogSpec,
            prime_destroy_command,
            start_command,
            watchdog_script,
        )

        key_path = f"{PRIME_RUNTIME_ROOT}/prime-api-key"
        self._write_remote_runtime_file(pod, "prime-api-key", f"{self.config.api_key}\n", mode="600")
        script = watchdog_script(
            WatchdogSpec(
                metrics_url="http://127.0.0.1:8000/metrics",
                endpoint_api_key=endpoint_api_key,
                idle_seconds=idle_seconds,
                destroy_command=prime_destroy_command(
                    f"{self.config.base_url}/api/v1",
                    pod_id,
                    key_path,
                    f"{PRIME_RUNTIME_ROOT}/{PRIME_TUNNEL_ID_NAME}",
                ),
                runtime_dir=PRIME_RUNTIME_ROOT,
            )
        )
        self._write_remote_runtime_file(pod, WATCHDOG_SCRIPT_NAME, script, mode="700")
        started = self._run_privileged_ssh(pod, start_command(PRIME_RUNTIME_ROOT))
        if started.returncode != 0:
            raise RuntimeError("Could not start the idle watchdog: " f"{(started.stderr or started.stdout).strip()}")

    def _pod_frpc_arch(self, pod: dict[str, Any]) -> str:
        from .prime_frpc import normalize_frpc_arch

        result = self._run_privileged_ssh(pod, "uname -m", timeout=20)
        if result.returncode != 0:
            raise RuntimeError(
                "Could not detect the Prime pod architecture: "
                f"{(result.stderr or result.stdout).strip()}"
            )
        return normalize_frpc_arch((result.stdout or "").strip())

    @staticmethod
    def _frpc_cache_filename(arch: str) -> str:
        from .prime_frpc import frpc_release_meta

        try:
            version, _ = frpc_release_meta()
        except Exception:
            version = "unknown"
        return f"frpc-{version}-{arch}"

    def _ensure_remote_frpc(self, pod: dict[str, Any], arch: str) -> None:
        from .prime_frpc import ensure_cached_frpc

        cache_filename = self._frpc_cache_filename(arch)
        cached_path = f"/data/llm-launchpad/{cache_filename}"
        probe = self._run_privileged_ssh(
            pod,
            (
                f"if [ -x {PRIME_RUNTIME_ROOT}/frpc ]; then echo ready; "
                f"elif [ -x {cached_path} ]; then "
                f"install -d -m 700 {PRIME_RUNTIME_ROOT}; "
                f"cp {cached_path} {PRIME_RUNTIME_ROOT}/frpc; "
                "echo ready; else echo missing; fi"
            ),
            timeout=30,
        )
        if probe.returncode == 0 and "ready" in (probe.stdout or ""):
            return
        binary = ensure_cached_frpc(arch)
        self._write_remote_runtime_bytes(pod, "frpc", binary.read_bytes(), mode="755", timeout=180)

    def start_tunnel(
        self,
        pod: dict[str, Any],
        tunnel: PrimeTunnel,
        *,
        local_port: int = 8000,
    ) -> None:
        """Copy the cached tunnel client to the pod and start it."""
        self._write_remote_runtime_file(
            pod,
            "tunnel.toml",
            self._tunnel_config(tunnel, local_port=local_port),
            mode="600",
        )
        self._write_remote_runtime_file(pod, PRIME_TUNNEL_ID_NAME, f"{tunnel.tunnel_id}\n", mode="600")
        arch = self._pod_frpc_arch(pod)
        cache_filename = self._frpc_cache_filename(arch)
        self._ensure_remote_frpc(pod, arch)
        self._write_remote_runtime_file(
            pod,
            "tunnel-bootstrap.sh",
            self._tunnel_start_script(cache_filename=cache_filename),
            mode="700",
        )
        started = self._run_privileged_ssh(pod, f"{PRIME_RUNTIME_ROOT}/tunnel-bootstrap.sh", timeout=60)
        if started.returncode != 0:
            detail = (started.stderr or started.stdout).strip()
            raise RuntimeError("Could not start Prime Tunnel: " + self._redact_runtime_log(detail))

    def tunnel_runtime_logs(self, pod: dict[str, Any], tail: int = 50) -> list[str]:
        """Return sanitized Prime Tunnel client logs from the pod."""
        count = min(500, max(1, int(tail)))
        result = self._run_privileged_ssh(pod, f"tail -n {count} {PRIME_TUNNEL_LOG_PATH}", timeout=20)
        lines = (result.stdout or result.stderr).splitlines()
        return [self._redact_runtime_log(line) for line in lines]

    def tunnel_runtime_status(
        self,
        pod: dict[str, Any],
        tunnel_id: str,
    ) -> tuple[bool, bool, str]:
        """Return ``(ready, failed, detail)`` for the pod-side tunnel client."""
        process = self._run_privileged_ssh(
            pod,
            f"test -s {PRIME_TUNNEL_PID_PATH} && kill -0 $(cat {PRIME_TUNNEL_PID_PATH})",
            timeout=20,
        )
        if process.returncode == 255:
            return False, False, "waiting for pod SSH (transient disconnect)"
        logs = self.tunnel_runtime_logs(pod, tail=30)
        lowered_logs = "\n".join(logs).casefold()
        if process.returncode != 0:
            detail = logs[-1] if logs else "Prime Tunnel client exited"
            return False, True, detail
        tunnel = self.get_tunnel(tunnel_id)
        if tunnel is None:
            return False, True, "Prime Tunnel registration no longer exists"
        status = tunnel.status.casefold()
        if status in {"failed", "error", "expired", "terminated", "deleted"}:
            return False, True, f"Prime Tunnel entered {status} state"
        if status in {"connected", "active", "running"} or "start proxy success" in lowered_logs:
            return True, False, "secure HTTPS tunnel is connected"
        return False, False, f"waiting for Prime Tunnel ({status or 'pending'})"

    def bootstrap_runtime_status(self, pod: dict[str, Any]) -> tuple[bool, bool, str]:
        """Return ``(ready, failed, detail)`` for a portable runtime."""
        probe = self._run_privileged_ssh(
            pod,
            f"curl --config {PRIME_RUNTIME_ROOT}/probe.curl http://127.0.0.1:8000/v1/models >/dev/null && "
            "code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 -H 'Content-Type: application/json' "
            "-d '{}' http://127.0.0.1:8000/v1/chat/completions) && "
            f"rm -f {PRIME_RUNTIME_ROOT}/probe.curl && "
            'case "$code" in 401|403) exit 0;; *) exit 90;; esac',
            timeout=20,
        )
        if probe.returncode == 0:
            return True, False, "OpenAI-compatible endpoint is ready"
        if probe.returncode == 90:
            return False, True, "Runtime did not reject anonymous inference"

        state = self._run_privileged_ssh(
            pod,
            (
                "docker inspect "
                "--format='{{.State.Status}}|{{.State.ExitCode}}|{{.RestartCount}}' "
                f"{PRIME_RUNTIME_CONTAINER_NAME}"
            ),
            timeout=20,
        )
        state_fields = state.stdout.strip().split("|") if state.returncode == 0 else []
        container_state = state_fields[0].casefold() if state_fields else ""
        try:
            exit_code = int(state_fields[1]) if len(state_fields) > 1 else 0
        except ValueError:
            exit_code = 0
        try:
            restart_count = int(state_fields[2]) if len(state_fields) > 2 else 0
        except ValueError:
            restart_count = 0
        if container_state == "restarting" or restart_count > 0:
            logs = self.bootstrap_runtime_logs(pod, tail=30)
            detail = runtime_failure_detail(logs, f"last exit code {exit_code}")
            return (
                False,
                True,
                f"runtime container restart loop (count {restart_count}): {detail}",
            )
        if container_state in {"exited", "dead", "removing"}:
            logs = self.bootstrap_runtime_logs(pod, tail=30)
            detail = runtime_failure_detail(logs, f"runtime container is {container_state} (exit code {exit_code})")
            return False, True, detail
        if container_state == "running":
            network = ""
            cache_bytes = 0
            expected_bytes = 0
            try:
                progress = self._run_privileged_ssh(
                    pod,
                    (
                        "docker stats --no-stream --format='{{.NetIO}}' "
                        f"{PRIME_RUNTIME_CONTAINER_NAME}; "
                        f"echo CACHE:$(docker exec {PRIME_RUNTIME_CONTAINER_NAME} sh -lc "
                        "'if [ -n \"$LLM_LAUNCHPAD_GGUF_CACHE\" ]; then "
                        "du -sb \"$LLM_LAUNCHPAD_GGUF_CACHE\" 2>/dev/null | cut -f1; "
                        "else du -scb /root/.cache/huggingface /root/.cache/llama.cpp "
                        "/data/huggingface /data/llama.cpp 2>/dev/null | tail -n1 | cut -f1; "
                        "fi' 2>/dev/null || echo 0); "
                        f"echo EXPECTED:$(cat {PRIME_RUNTIME_ROOT}/expected-bytes "
                        "2>/dev/null || echo 0)"
                    ),
                    timeout=20,
                )
            except RuntimeError:
                progress = None
            if progress is not None and progress.returncode == 0:
                network, cache_bytes, expected_bytes = self._parse_runtime_progress_output(progress.stdout or "")
            return False, False, self._runtime_load_detail(
                network=network,
                cache_bytes=cache_bytes,
                expected_bytes=expected_bytes,
                growing=self._runtime_bytes_growing(pod, cache_bytes, network),
            )

        bootstrap = self._run_privileged_ssh(
            pod,
            (
                f"echo EXIT:$(cat {PRIME_RUNTIME_ROOT}/bootstrap.exit 2>/dev/null); "
                f"test -f {PRIME_RUNTIME_ROOT}/runtime.dockerfile "
                "&& echo KIND:build || echo KIND:pull; "
                f"tail -n 40 {PRIME_RUNTIME_ROOT}/bootstrap.log 2>/dev/null"
            ),
            timeout=20,
        )
        if bootstrap.returncode != 0:
            return False, False, "pulling the runtime image"
        exit_status, building, percent = self._parse_runtime_image_progress(bootstrap.stdout or "")
        if exit_status not in {"", "0"}:
            logs = self.bootstrap_runtime_logs(pod, tail=30)
            detail = logs[-1] if logs else "runtime bootstrap failed"
            return False, True, detail
        if not building:
            return False, False, "pulling the runtime image"
        if percent is None:
            return False, False, "building the runtime image from source"
        return False, False, f"building the runtime image from source ({percent}%)"

    def _runtime_bytes_growing(
        self,
        pod: dict[str, Any],
        cache_bytes: int,
        network: str,
    ) -> bool | None:
        observed = max(0, cache_bytes)
        if observed <= 0:
            rx = PrimeBackend._parse_docker_byte_count((network or "").split("/", 1)[0].strip())
            observed = rx or 0
        key = str(pod.get("id") or pod.get("name") or "")
        previous = self._runtime_byte_samples.get(key)
        self._runtime_byte_samples[key] = observed
        if previous is None:
            return None
        return observed > previous

    def bootstrap_runtime_logs(self, pod: dict[str, Any], tail: int = 200) -> list[str]:
        """Read portable runtime logs over SSH without exposing env files."""
        count = min(5000, max(1, int(tail)))
        result = self._run_privileged_ssh(
            pod,
            (
                f"docker logs --tail {count} {PRIME_RUNTIME_CONTAINER_NAME} "
                f"2>&1 || tail -n {count} {PRIME_RUNTIME_ROOT}/bootstrap.log"
            ),
            timeout=30,
        )
        lines = (result.stdout or result.stderr).splitlines()
        return [self._redact_runtime_log(line) for line in lines]

    def billing_wallet(self, *, limit: int = 100) -> tuple[Any | None, str | None]:
        """Return the Prime wallet billing snapshot and an optional error message."""
        params: dict[str, Any] = {"limit": max(1, min(int(limit), 1000))}
        if self.config.team_id:
            params["teamId"] = self.config.team_id
        try:
            payload = self._request("GET", "/billing/wallet", params=params)
        except PrimeApiError as exc:
            return None, str(exc)
        except Exception as exc:
            return None, f"Prime billing wallet request failed: {exc}"
        if not isinstance(payload, dict):
            return None, "Prime billing wallet returned an unsupported response."
        return payload, None

    def list_pods(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        offset = 0
        limit = 100
        while True:
            payload = self._request("GET", "/pods", params={"offset": offset, "limit": limit})
            page_rows = payload.get("data", []) if isinstance(payload, dict) else []
            rows.extend(row for row in page_rows if isinstance(row, dict))
            total = (
                _optional_int(payload.get("total_count"))
                if isinstance(payload, dict) and payload.get("total_count") is not None
                else (
                    _optional_int(payload.get("totalCount"))
                    if isinstance(payload, dict)
                    else None
                )
            )
            offset += len(page_rows)
            if not page_rows:
                break
            if total is not None:
                if offset >= total:
                    break
            elif len(page_rows) < limit:
                break
        return rows

    def list_deployments(self) -> list[EndpointInfo]:
        from .connection_store import load_connection_entries

        cached_entries = load_connection_entries()
        results: list[EndpointInfo] = []
        rows = []
        if self.sandboxes:
            try:
                rows = self.sandboxes.list_active()
            except PrimeApiError as exc:
                if exc.status_code != 403:
                    raise
                rows = self.list_pods()
            else:
                try:
                    rows.extend(self.list_pods())
                except PrimeApiError as exc:
                    if exc.status_code not in (403, 404):
                        raise
        else:
            rows = self.list_pods()
        for row in rows:
            name = str(row.get("name") or "")
            cached = cached_entries.get(name, {})
            cached_provider = str(cached.get("provider") or "")
            if (
                not name.startswith(PRIME_POD_PREFIX)
                and cached_provider != ComputeProvider.PRIME.value
            ):
                continue
            instance_name = str(cached.get("instance_name") or "").strip() or None
            backend_value = str(cached.get("backend") or "").strip()
            try:
                backend = BackendType(backend_value)
            except ValueError:
                backend = (
                    BackendType.LLAMACPP
                    if name.startswith("llp-prime-llamacpp-")
                    else BackendType.VLLM
                )
            results.append(
                EndpointInfo(
                    name=name,
                    app_id=str(row.get("id") or ""),
                    state=str(row.get("status") or "unknown").lower(),
                    backend=backend,
                    instance_name=instance_name
                    or infer_instance_from_app_name(name, backend),
                    provider=ComputeProvider.PRIME,
                    hourly_cost_usd=_prime_pod_hourly_rate(row)
                    or _cached_hourly_rate(cached),
                    run_started_at_epoch=_prime_pod_started_at(row),
                )
            )
        return results

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        if pod_id.startswith(SANDBOX_PREFIX):
            return self._sandbox_client().get(pod_id)
        payload = self._request("GET", f"/pods/{pod_id}")
        if not isinstance(payload, dict):
            raise PrimeApiError("Prime pod response was not an object.")
        return payload

    def get_pod_logs(self, pod_id: str, tail: int = 200) -> list[str]:
        if pod_id.startswith(SANDBOX_PREFIX):
            return self._sandbox_client().logs(pod_id, tail)
        pod = self.get_pod(pod_id)
        return self.bootstrap_runtime_logs(pod, tail=tail)

    def _sandbox_client(self) -> PrimeSandboxes:
        if self.sandboxes is None:
            raise PrimeApiError("Switch to Prime's public API to manage a GPU sandbox.")
        return self.sandboxes

    def delete_pod(self, pod_id: str) -> None:
        if pod_id.startswith(SANDBOX_PREFIX):
            self._sandbox_client().delete(pod_id)
            return
        tunnel_error: Exception | None = None
        try:
            self.delete_tunnels_for_pod(pod_id)
        except Exception as exc:
            tunnel_error = exc
        self._request("DELETE", f"/pods/{pod_id}")
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", pod_id or "pod")
        try:
            (PRIME_KNOWN_HOSTS_DIR / safe_id).unlink(missing_ok=True)
        except OSError:
            pass
        if tunnel_error is not None:
            raise PrimeApiError(
                f"Prime pod was terminated, but its tunnel cleanup failed: {tunnel_error}"
            ) from tunnel_error

    @staticmethod
    def endpoint_url(
        pod: dict[str, Any],
        *,
        allow_insecure_http: bool = False,
        allow_direct_ip: bool = False,
    ) -> str:
        mappings = pod.get("primePortMapping")
        rows = mappings if isinstance(mappings, list) else []
        mapping = next(
            (
                row
                for row in rows
                if isinstance(row, dict) and str(row.get("internal") or "") == "8000"
            ),
            None,
        )
        if mapping is None:
            mapping = next(
                (
                    row
                    for row in rows
                    if isinstance(row, dict) and str(row.get("internal") or "") == "*"
                ),
                None,
            )
        if not isinstance(mapping, dict):
            if not allow_direct_ip:
                raise ValueError("Prime pod does not expose the inference port (internal 8000).")
            ip = pod.get("ip")
            if isinstance(ip, list):
                ip = next((item for item in ip if item), "")
            host = str(ip or "").strip()
            if not host:
                raise ValueError("Prime pod is missing a public IP address.")
            if not allow_insecure_http:
                raise ValueError(
                    "Prime's default image exposes this endpoint over HTTP; enable "
                    "the explicit HTTP opt-in to use it."
                )
            return f"http://{host}:8000"
        external = str(mapping.get("external") or "").strip()
        if external == "*":
            external = "8000"
        if external.startswith("https://"):
            return external.rstrip("/")
        if external.startswith("http://"):
            if not allow_insecure_http:
                raise ValueError("Prime endpoint is HTTP-only; pass --allow-insecure-http to use it.")
            return external.rstrip("/")
        ip = pod.get("ip")
        if isinstance(ip, list):
            ip = next((item for item in ip if item), "")
        host = str(ip or "").strip()
        if not host or not external:
            raise ValueError("Prime pod is missing a public IP or external port mapping.")
        protocol = str(mapping.get("protocol") or "").casefold()
        scheme = "https" if protocol == "https" else "http"
        if scheme == "http" and not allow_insecure_http:
            raise ValueError("Prime endpoint is HTTP-only; pass --allow-insecure-http to use it.")
        return f"{scheme}://{host}:{external}"

    def public_endpoint_ready(self, endpoint: str, api_key: str) -> tuple[bool, str]:
        """Probe the public runtime endpoint without forwarding Prime credentials."""
        try:
            response = requests.get(
                f"{endpoint.rstrip('/')}/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
                allow_redirects=False,
                timeout=10,
            )
        except requests.RequestException as exc:
            return False, str(exc)
        if 200 <= response.status_code < 300:
            return True, ""
        return False, f"HTTP {response.status_code}"

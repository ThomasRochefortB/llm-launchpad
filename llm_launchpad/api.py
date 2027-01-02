"""Supported Python SDK for planning, serving, benchmarking, and managing LLMs.

High-level developer workflow::

    import llm_launchpad as lp

    # Zero-GPU planning across local, SSH, Vast, Prime, and Modal
    plan = lp.plan("Qwen/Qwen3-Coder-30B-A3B-Instruct")
    print(plan.recommended)

    # Ephemeral GPU context manager with guaranteed teardown & spend cap
    with lp.serve("Qwen/Qwen3-Coder-30B-A3B-Instruct", max_spend_usd=3.00) as ep:
        # Unpack directly into OpenAI(**ep.openai_kwargs()) or Anthropic(**ep.anthropic_kwargs())
        answer = ep.chat("Write a quick benchmark in Python")
        print(f"Spent so far: ${ep.spend_usd or 0.0:.3f}")

Low-level ``Orchestrator`` event-stream compatibility methods (``deploy``,
``warmup``, ``status``, ``logs``, ``list_deployments``, ``stop``) remain
supported on :class:`Launchpad`.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
import os
from pathlib import Path
import shlex
from typing import Any

import requests

from .core.benchmark import benchmark_config_from_endpoint
from .core.connection_store import remove_connection, save_connection
from .core.diagnostics import log_debug
from .core.deployment_lifecycle import (
    LifecycleAttempt,
    LifecycleCallbacks,
    LifecycleOptions,
    run_lifecycle,
)
from .core.llamacpp_planner import (
    compile_server_args_string,
    serving_requirements,
    tuning_for_architecture,
    tuning_for_gpu_memory,
    tuning_for_objective,
)
from .core.naming import build_deployment_name
from .core.orchestrator import Orchestrator
from .core.prime_auth import load_prime_config
from .core.prime_backend import PrimeBackend
from .core.vast_auth import resolve_vast_credentials
from .core.vast_backend import VastBackend
from .engines.sizer import ModelInspection, PlacementCandidate, inspect_model, rank_placements
from .engines.spec import (
    DeploySpec,
    LaunchpadManifest,
    SshHostConfig,
    load_launchpad_manifest,
    parse_duration_seconds,
    resolve_spec_target,
)
from .gateway.config import GatewayConfig, GatewayConfigError, ensure_gateway_config, load_gateway_config
from .gateway.daemon import probe_gateway_health, start_gateway_daemon
from .gateway.store import GatewayRoute, GatewayStore, LogicalAlias, RouteTelemetry
from .protocol.enums import BackendType, ComputeProvider, VisionMode
from .protocol.events import BaseEvent, OperationCompleteEvent
from .protocol.models import (
    BenchmarkRunSummary,
    ComputeOffer,
    DeploymentConfig,
    EndpointInfo,
    ModalProviderOptions,
    PrimeProviderOptions,
    VastOffer,
    VastOfferQuery,
    VastProviderOptions,
)

__all__ = [
    "DeploymentPlan",
    "Endpoint",
    "Launchpad",
    "down",
    "endpoints",
    "plan",
    "serve",
    "up",
]


def _drain(stream: Generator[BaseEvent, None, None]) -> list[BaseEvent]:
    return list(stream)


@dataclass(frozen=True)
class DeploymentPlan:
    """Result of inspecting a model and ranking live placements without allocating GPUs."""

    spec: DeploySpec
    inspection: ModelInspection
    placements: tuple[PlacementCandidate, ...]

    @property
    def alias(self) -> str:
        return self.spec.resolved_alias()

    @property
    def recommended(self) -> PlacementCandidate | None:
        return self.placements[0] if self.placements else None

    @property
    def estimated_vram_gib(self) -> float:
        return self.inspection.total_vram_gib

    @property
    def estimated_first_hour_usd(self) -> float | None:
        top = self.recommended
        return top.first_hour_cost_usd if top is not None else None


@dataclass(frozen=True)
class Endpoint:
    """Typed handle to a running model endpoint (routed via the local gateway or direct)."""

    alias: str
    model: str
    base_url: str
    openai_base_url: str
    anthropic_base_url: str
    api_key: str
    upstream_url: str
    provider: str
    backend: str
    hourly_cost_usd: float | None = None
    context_limit: int | None = None
    verified_tools: bool = False
    verified_vision: bool = False
    reasoning_enabled: bool = False
    via_gateway: bool = True
    _store_path: Path | None = None

    def openai_kwargs(self) -> dict[str, str]:
        """Keyword arguments suitable for ``openai.OpenAI(**ep.openai_kwargs())``."""
        return {"base_url": self.openai_base_url, "api_key": self.api_key or "unused"}

    def anthropic_kwargs(self) -> dict[str, str]:
        """Keyword arguments suitable for ``anthropic.Anthropic(**ep.anthropic_kwargs())``."""
        return {"base_url": self.anthropic_base_url, "api_key": self.api_key or "unused"}

    def env(self) -> dict[str, str]:
        """Environment variables directing OpenAI and Anthropic clients to this endpoint."""
        return {
            "OPENAI_BASE_URL": self.openai_base_url,
            "OPENAI_API_KEY": self.api_key,
            "OPENAI_MODEL": self.model,
            "ANTHROPIC_BASE_URL": self.anthropic_base_url,
            "ANTHROPIC_AUTH_TOKEN": self.api_key,
            "ANTHROPIC_MODEL": self.model,
            "LAUNCHPAD_API_KEY": self.api_key,
        }

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout: int = 180,
    ) -> str:
        """Send one chat turn and return the assistant's text reply."""
        messages: list[dict[str, Any]] = []
        if system and system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.post(
            f"{self.openai_base_url.rstrip('/')}/chat/completions",
            json=payload,
            headers=headers,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        return str(msg.get("content") or "")

    def telemetry(self) -> RouteTelemetry:
        """Read live request, token, KV-cache, and spend telemetry from the gateway ledger."""
        return GatewayStore(path=self._store_path).telemetry(self.alias)

    @property
    def spend_usd(self) -> float | None:
        return self.telemetry().accrued_usd

    def stop(self, *, delete_disk: bool = False) -> RouteTelemetry | None:
        """Tear down this endpoint and return its final session telemetry."""
        return Launchpad(gateway_store=GatewayStore(path=self._store_path)).down(
            self.alias,
            delete_disk=delete_disk,
        )


def _endpoint_from_route(
    route: GatewayRoute,
    gw_cfg: GatewayConfig | None,
    *,
    gateway_running: bool,
    store_path: Path | None = None,
) -> Endpoint:
    if gw_cfg is not None and gateway_running:
        return Endpoint(
            alias=route.alias,
            model=route.alias,
            base_url=gw_cfg.base_url,
            openai_base_url=gw_cfg.openai_base_url,
            anthropic_base_url=gw_cfg.anthropic_base_url,
            api_key=gw_cfg.api_key,
            upstream_url=route.upstream_url,
            provider=route.provider,
            backend=route.backend,
            hourly_cost_usd=route.hourly_cost_usd,
            context_limit=route.context_limit,
            verified_tools=route.verified_tools,
            verified_vision=route.verified_vision,
            reasoning_enabled=route.reasoning_enabled,
            via_gateway=True,
            _store_path=store_path,
        )
    upstream_root = route.upstream_url.rstrip("/").removesuffix("/v1")
    return Endpoint(
        alias=route.alias,
        model=route.model_id,
        base_url=upstream_root,
        openai_base_url=f"{upstream_root}/v1",
        anthropic_base_url=upstream_root,
        api_key=route.upstream_api_key,
        upstream_url=upstream_root,
        provider=route.provider,
        backend=route.backend,
        hourly_cost_usd=route.hourly_cost_usd,
        context_limit=route.context_limit,
        verified_tools=route.verified_tools,
        verified_vision=route.verified_vision,
        reasoning_enabled=route.reasoning_enabled,
        via_gateway=False,
        _store_path=store_path,
    )


def _configured_ssh_hosts(spec: DeploySpec, manifest: LaunchpadManifest) -> dict[str, SshHostConfig]:
    hosts = dict(manifest.ssh_hosts)
    for raw in spec.providers:
        cleaned = raw.strip()
        if cleaned.startswith("ssh://"):
            target = cleaned.removeprefix("ssh://").strip()
            if target and target not in hosts:
                host_part, _, port_part = target.rpartition(":") if ":" in target.split("@")[-1] else (target, "", "")
                port = int(port_part) if port_part.isdigit() else 22
                name = target.split("@")[-1].split(":")[0]
                hosts[name] = SshHostConfig(name=name, target=host_part, port=port)
    return hosts


def _probe_local_gpu_for_spec(spec: DeploySpec) -> tuple[str, int, float] | None:
    wanted = {p.strip().lower() for p in spec.providers}
    if not ("any" in wanted or "local" in wanted):
        return None
    try:
        from .providers.local_host import probe_local_compute

        info = probe_local_compute()
        if info is not None and info.runnable:
            return info.as_placement_tuple()
    except Exception:
        pass
    return None


def _probe_cloud_and_ssh_supply(
    spec: DeploySpec,
    inspection: ModelInspection,
    manifest: LaunchpadManifest,
) -> tuple[dict[str, tuple[str, int, float]], list[VastOffer], list[ComputeOffer], dict[str, float] | None]:
    wanted = {p.strip().lower() for p in spec.providers}
    allow_all = "any" in wanted

    ssh_gpus: dict[str, tuple[str, int, float]] = {}
    ssh_hosts = _configured_ssh_hosts(spec, manifest)
    if ssh_hosts and (allow_all or any(p.startswith("ssh") or p in ssh_hosts for p in wanted)):
        try:
            from .providers.ssh_host import probe_ssh_host_gpus

            for host_name, host_cfg in ssh_hosts.items():
                probed = probe_ssh_host_gpus(host_cfg)
                if probed is not None:
                    ssh_gpus[host_name] = probed
        except Exception:
            pass

    vast_offers: list[VastOffer] = []
    if allow_all or "vast" in wanted:
        try:
            creds = resolve_vast_credentials()
            if creds.api_key:
                disk_gb = max(100, int(inspection.disk_gib * 1.4) + 20)
                vast_offers = VastBackend(creds).list_catalog_offers(
                    VastOfferQuery(disk_gb=disk_gb, min_reliability=0.98, limit=250)
                )
        except Exception:
            vast_offers = []

    prime_offers: list[ComputeOffer] = []
    if allow_all or "prime" in wanted:
        try:
            prime_cfg = load_prime_config()
            if prime_cfg.api_key or wanted == {"prime"}:
                prime_offers = PrimeBackend(prime_cfg).list_offers(gpu_count=spec.gpu_count, spot=spec.spot)
        except Exception:
            if wanted == {"prime"}:
                raise
            prime_offers = []

    modal_prices: dict[str, float] | None = None
    if allow_all or "modal" in wanted:
        from .core.modal_auth import get_modal_auth_status
        from .core.modal_gpu import load_bundled_modal_prices

        if get_modal_auth_status().authenticated or "modal" in wanted:
            modal_prices = load_bundled_modal_prices()
        else:
            modal_prices = {}

    return ssh_gpus, vast_offers, prime_offers, modal_prices


def _build_cloud_deployment_config(
    spec: DeploySpec,
    inspection: ModelInspection,
    placement: PlacementCandidate,
) -> DeploymentConfig:
    alias = spec.resolved_alias()
    provider = ComputeProvider(placement.provider)
    app_name = build_deployment_name(provider, inspection.engine, alias)
    provider_options: Any
    if provider == ComputeProvider.VAST:
        disk_gb = max(100, int(inspection.disk_gib * 1.4) + 20)
        provider_options = VastProviderOptions(
            offer_id=placement.offer_id or "",
            disk_gb=disk_gb,
            max_hourly_cost_usd=(placement.hourly_cost_usd or 0.0) * 1.05 + 0.01,
        )
    elif provider == ComputeProvider.PRIME:
        provider_options = PrimeProviderOptions(
            offer_id=placement.offer_id,
            region=placement.region,
            spot=spec.spot, volume=spec.prime_volume, runtime_image=spec.runtime_image,
            max_hourly_cost_usd=spec.max_hourly_usd,
        )
    else:
        provider_options = ModalProviderOptions(max_hourly_cost_usd=spec.max_hourly_usd)

    server_args = spec.server_args
    requirements = None
    tuning = None
    if inspection.engine == BackendType.LLAMACPP:
        requirements = serving_requirements(
            inspection.context_tokens,
            max_hourly_cost_usd=spec.max_hourly_usd,
        )
        base_tuning = inspection.runtime_tuning or tuning_for_architecture(
            replace(tuning_for_objective(requirements.objective), parallel_slots=max(1, spec.concurrency)),
            inspection.architecture,
            layout=inspection.serving_metadata,
        )
        tuning = tuning_for_gpu_memory(base_tuning, placement.per_gpu_vram_gib)
        extra_tokens = tuple(shlex.split(spec.server_args)) if spec.server_args else ()
        server_args = compile_server_args_string(
            requirements,
            tuning,
            extra_args=extra_tokens,
            gpu_count=placement.gpu_count if provider != ComputeProvider.MODAL else None,
        )

    return DeploymentConfig(
        backend=inspection.engine,
        provider=provider,
        app_name=app_name,
        instance_name=alias,
        do_deploy=True,
        do_warmup=True,
        repo_id=inspection.repo_id if inspection.engine == BackendType.LLAMACPP else None,
        quant=inspection.quant if inspection.engine == BackendType.LLAMACPP else None,
        revision=(
            inspection.gguf_artifact.revision
            if inspection.engine == BackendType.LLAMACPP and inspection.gguf_artifact is not None
            else (spec.revision if inspection.engine == BackendType.LLAMACPP else None)
        ),
        gguf_artifact=inspection.gguf_artifact if inspection.engine == BackendType.LLAMACPP else None,
        model_name=inspection.repo_id if inspection.engine == BackendType.VLLM else None,
        model_revision=spec.revision if inspection.engine == BackendType.VLLM else None,
        served_model_name=alias,
        gpu_type=placement.gpu_type,
        gpu_count=placement.gpu_count,
        n_gpu=placement.gpu_count,
        required_vram_gb=inspection.total_vram_gib,
        max_context_tokens=inspection.context_tokens,
        max_concurrent_sequences=spec.concurrency,
        tool_call_parser=inspection.parsers.tool_call_parser if inspection.engine == BackendType.VLLM else None,
        reasoning_parser=inspection.parsers.reasoning_parser if inspection.engine == BackendType.VLLM else None,
        trust_remote_code=spec.trust_remote_code,
        server_args=server_args,
        serving_requirements=requirements,
        runtime_tuning=tuning,
        speculative_decoding=inspection.speculative_decoding if inspection.engine == BackendType.LLAMACPP else None,
        vision_mode=spec.vision,
        projector_file=inspection.projector_file,
        gguf_architecture=inspection.architecture,
        price_per_hour_usd=placement.hourly_cost_usd,
        idle_shutdown_seconds=spec.idle_shutdown_seconds,
        max_spend_usd=spec.max_spend_usd,
        provider_options=provider_options,
    )


class Launchpad:
    """High-level Python SDK and Orchestrator facade for llm-launchpad."""

    def __init__(
        self,
        orchestrator: Orchestrator | None = None,
        *,
        gateway_store: GatewayStore | None = None,
    ) -> None:
        self.orchestrator = orchestrator or Orchestrator()
        self._gateway_store = gateway_store

    def _store(self) -> GatewayStore:
        return self._gateway_store if self._gateway_store is not None else GatewayStore()

    # ── High-level developer SDK ──────────────────────────────────────────────

    def plan(
        self,
        target: str,
        *,
        alias: str | None = None,
        engine: str | None = None,
        quant: str | None = None,
        revision: str | None = None,
        context_tokens: int | None = None,
        concurrency: int | None = None,
        vision: VisionMode | str | None = None,
        providers: Sequence[str] | str | None = None,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        spot: bool | None = None,
        prime_volume: str | None = None,
        max_hourly_usd: float | None = None,
        max_spend_usd: float | None = None,
        idle_shutdown: str | int | None = None,
        runtime_image: str | None = None,
        strict_arch: bool = False,
        gpu_ids: str | None = None,
        manifest_path: Path | None = None,
    ) -> DeploymentPlan:
        """Inspect a Hugging Face model and rank live placements without allocating GPUs."""
        manifest = load_launchpad_manifest(explicit_path=manifest_path)
        providers_override: tuple[str, ...] | None = None
        if isinstance(providers, str):
            providers_override = tuple(p.strip() for p in providers.split(",") if p.strip())
        elif providers is not None:
            providers_override = tuple(str(p).strip() for p in providers if str(p).strip())
        vision_override = VisionMode(vision.lower()) if isinstance(vision, str) else vision
        idle_override = parse_duration_seconds(idle_shutdown) if idle_shutdown is not None else None
        spec = resolve_spec_target(
            target,
            manifest,
            alias=alias,
            engine=engine,
            quant=quant,
            revision=revision,
            context_tokens=context_tokens,
            concurrency=concurrency,
            vision=vision_override,
            providers=providers_override,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            spot=spot, prime_volume=prime_volume,
            max_hourly_usd=max_hourly_usd,
            max_spend_usd=max_spend_usd,
            idle_shutdown_seconds=idle_override,
            runtime_image=runtime_image,
            strict_arch=strict_arch if strict_arch else None,
            gpu_ids=gpu_ids,
        )
        inspection = inspect_model(spec)
        local_gpu = _probe_local_gpu_for_spec(spec)
        ssh_gpus, vast_offers, prime_offers, modal_prices = _probe_cloud_and_ssh_supply(spec, inspection, manifest)
        placements = rank_placements(
            spec,
            inspection,
            manifest=manifest,
            modal_prices=modal_prices,
            vast_offers=vast_offers,
            prime_offers=prime_offers,
            ssh_host_gpus=ssh_gpus,
            local_gpu=local_gpu,
        )
        return DeploymentPlan(spec=spec, inspection=inspection, placements=tuple(placements))

    def up(
        self,
        target: str,
        *,
        alias: str | None = None,
        engine: str | None = None,
        quant: str | None = None,
        revision: str | None = None,
        context_tokens: int | None = None,
        concurrency: int | None = None,
        vision: VisionMode | str | None = None,
        providers: Sequence[str] | str | None = None,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        spot: bool | None = None,
        prime_volume: str | None = None,
        max_hourly_usd: float | None = None,
        max_spend_usd: float | None = None,
        idle_shutdown: str | int | None = None,
        runtime_image: str | None = None,
        strict_arch: bool = False,
        gpu_ids: str | None = None,
        manifest_path: Path | None = None,
        start_gateway: bool = True,
        on_log: Callable[[str], None] | None = None,
    ) -> Endpoint:
        """Plan, provision, verify, and attach one endpoint to the local gateway."""
        manifest = load_launchpad_manifest(explicit_path=manifest_path)
        deployment_plan = self.plan(
            target,
            alias=alias,
            engine=engine,
            quant=quant,
            revision=revision,
            context_tokens=context_tokens,
            concurrency=concurrency,
            vision=vision,
            providers=providers,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            spot=spot, prime_volume=prime_volume,
            max_hourly_usd=max_hourly_usd,
            max_spend_usd=max_spend_usd,
            idle_shutdown=idle_shutdown,
            runtime_image=runtime_image,
            strict_arch=strict_arch,
            gpu_ids=gpu_ids,
            manifest_path=manifest_path,
        )
        if not deployment_plan.placements:
            raise RuntimeError(
                f"No fitting GPU placement found for {deployment_plan.spec.repo_id} "
                f"(estimated {deployment_plan.estimated_vram_gib:.1f} GiB VRAM)."
            )
        spec = deployment_plan.spec
        inspection = deployment_plan.inspection
        chosen = deployment_plan.placements[0]
        resolved_alias = spec.resolved_alias()
        store = self._store()
        store.sync_from_manifest(manifest)

        if spec.runtime_image:
            os.environ["LLM_LAUNCHPAD_RUNTIME_IMAGE"] = spec.runtime_image
            if inspection.engine == BackendType.LLAMACPP:
                os.environ["LLAMA_CPP_IMAGE_REF"] = spec.runtime_image

        gw_cfg: GatewayConfig | None = None
        gateway_running = False
        if start_gateway:
            try:
                gw_cfg = start_gateway_daemon()
                gateway_running = True
            except GatewayConfigError as exc:
                log_debug(f"Gateway config error; continuing without the local gateway: {exc}")
            except Exception:
                try:
                    gw_cfg = ensure_gateway_config()
                except GatewayConfigError as exc:
                    log_debug(f"Gateway config error; continuing without the local gateway: {exc}")
                else:
                    gateway_running = probe_gateway_health(gw_cfg) is not None
        else:
            try:
                gw_cfg = load_gateway_config()
            except GatewayConfigError as exc:
                log_debug(f"Gateway config error; using direct endpoint URLs: {exc}")
            gateway_running = gw_cfg is not None and probe_gateway_health(gw_cfg) is not None

        if chosen.provider == "local":
            from .providers.local_host import deploy_local_host

            ep_info = deploy_local_host(spec=spec, inspection=inspection, on_log=on_log)
            route = store.upsert_route(
                GatewayRoute(
                    alias=resolved_alias,
                    app_name=ep_info.name,
                    provider="local",
                    backend=inspection.engine.value,
                    resource_id=resolved_alias,
                    upstream_url=ep_info.web_url or "",
                    upstream_api_key=ep_info.endpoint_api_key or "",
                    model_id=ep_info.served_model_name or resolved_alias,
                    display_name=inspection.repo_id,
                    context_limit=inspection.context_tokens,
                    hourly_cost_usd=0.0,
                    verified_tools=True,
                    verified_vision=inspection.vision_enabled,
                    reasoning_enabled=bool(inspection.parsers.reasoning_parser),
                    fallback_aliases=spec.fallback_aliases,
                )
            )
            return _endpoint_from_route(route, gw_cfg, gateway_running=gateway_running, store_path=store.path)

        if chosen.provider.startswith("ssh://"):
            from .providers.ssh_host import deploy_ssh_host

            host_name = chosen.provider.removeprefix("ssh://")
            host_cfg = _configured_ssh_hosts(spec, manifest)[host_name]
            ep_info = deploy_ssh_host(host_cfg, spec=spec, inspection=inspection, on_log=on_log)
            route = store.upsert_route(
                GatewayRoute(
                    alias=resolved_alias,
                    app_name=ep_info.name,
                    provider="ssh",
                    backend=inspection.engine.value,
                    resource_id=host_name,
                    upstream_url=ep_info.web_url or "",
                    upstream_api_key=ep_info.endpoint_api_key or "",
                    model_id=ep_info.served_model_name or resolved_alias,
                    display_name=inspection.repo_id,
                    context_limit=inspection.context_tokens,
                    hourly_cost_usd=0.0,
                    verified_tools=True,
                    verified_vision=inspection.vision_enabled,
                    reasoning_enabled=bool(inspection.parsers.reasoning_parser),
                    fallback_aliases=spec.fallback_aliases,
                )
            )
            return _endpoint_from_route(route, gw_cfg, gateway_running=gateway_running, store_path=store.path)

        cloud_placements = [
            p for p in deployment_plan.placements if p.provider != "local" and not p.provider.startswith("ssh://")
        ][:3]
        if spec.max_spend_usd is not None and any(p.provider == "prime" for p in cloud_placements):
            cloud_placements = cloud_placements[:1]
        attempts = [
            LifecycleAttempt(
                config=_build_cloud_deployment_config(spec, inspection, p),
                retry_allowed=True,
            )
            for p in cloud_placements
        ]
        saved_url: list[str] = []
        saved_config: list[DeploymentConfig] = []

        def _on_connection(cfg: DeploymentConfig, url: str | None, ep: EndpointInfo | None) -> None:
            final_url = url or (ep.web_url if ep else "") or ""
            if final_url:
                saved_url.append(final_url)
                saved_config.append(cfg)
                save_connection(
                    cfg,
                    ep
                    or EndpointInfo(
                        name=cfg.app_name or resolved_alias,
                        backend=cfg.backend,
                        provider=cfg.provider,
                        instance_name=resolved_alias,
                        web_url=final_url,
                        served_model_name=cfg.served_model_name,
                        endpoint_api_key=cfg.endpoint_api_key,
                        hourly_cost_usd=cfg.price_per_hour_usd,
                    ),
                )

        def _on_event(ev: BaseEvent) -> None:
            if on_log is None:
                return
            line = getattr(ev, "line", None) or getattr(ev, "message", None)
            if isinstance(line, str) and line.strip():
                on_log(line)

        result = run_lifecycle(
            self.orchestrator,
            attempts,
            options=LifecycleOptions(
                warmup_timeout_seconds=1800,
                tail_logs=True,
                warmup_enabled=True,
                verify_tool_calls=spec.verify_tools,
            ),
            callbacks=LifecycleCallbacks(
                on_event=_on_event,
                on_connection=_on_connection,
                on_credentials=_on_connection,
            ),
        )
        if not result.succeeded:
            raise RuntimeError(f"Deployment failed: {result.outcome}")

        endpoint_url = result.url or (saved_url[-1] if saved_url else "")
        final_cfg = saved_config[-1] if saved_config else attempts[0].config
        route = store.upsert_route(
            GatewayRoute(
                alias=resolved_alias,
                app_name=final_cfg.app_name or resolved_alias,
                provider=final_cfg.provider.value,
                backend=final_cfg.backend.value,
                resource_id=result.attempts[-1].resource_app_id or "" if result.attempts else "",
                upstream_url=endpoint_url,
                upstream_api_key=final_cfg.endpoint_api_key or "",
                model_id=final_cfg.served_model_name or resolved_alias,
                display_name=inspection.repo_id,
                context_limit=inspection.context_tokens,
                hourly_cost_usd=final_cfg.price_per_hour_usd,
                one_time_cost_usd=chosen.one_time_cost_usd,
                max_spend_usd=spec.max_spend_usd,
                idle_shutdown_seconds=spec.idle_shutdown_seconds,
                verified_tools=(final_cfg.tool_calling or "").lower() == "passed",
                verified_vision=inspection.vision_enabled,
                reasoning_enabled=bool(inspection.parsers.reasoning_parser),
                fallback_aliases=spec.fallback_aliases,
            )
        )
        return _endpoint_from_route(route, gw_cfg, gateway_running=gateway_running, store_path=store.path)

    @contextmanager
    def serve(
        self,
        target: str,
        *,
        reuse_existing: bool = True,
        teardown_on_exit: bool = True,
        delete_disk: bool = False,
        **up_kwargs: Any,
    ) -> Generator[Endpoint, None, None]:
        """Context manager that serves a model and guarantees teardown on exit.

        If ``reuse_existing=True`` and an active gateway route already matches
        ``target`` (or ``alias``), that endpoint is reused without being torn
        down when leaving the ``with`` block.
        """
        explicit_alias = up_kwargs.get("alias")
        lookup = str(explicit_alias).strip() if explicit_alias else target.strip()
        if reuse_existing:
            existing = self.endpoint(lookup)
            if existing is not None:
                if up_kwargs.get("spot") or up_kwargs.get("prime_volume"):
                    raise ValueError(
                        f"Cannot verify spot capacity or cache volume for active alias {existing.alias!r}. "
                        "Stop it or choose another alias."
                    )
                yield existing
                return

        ep = self.up(target, **up_kwargs)
        try:
            yield ep
        finally:
            if teardown_on_exit:
                self.down(ep.alias, delete_disk=delete_disk)

    def down(self, alias: str, *, delete_disk: bool = False) -> RouteTelemetry | None:
        """Stop an active endpoint by alias across Local, SSH, Vast, Prime, or Modal."""
        store = self._store()
        store.sync_from_connection_store()
        route = store.get_route(alias) or store.resolve_route(alias)
        if route is None:
            return None

        if route.provider == "local":
            from .providers.local_host import stop_local_deployment

            if not stop_local_deployment(route.alias):
                raise RuntimeError(
                    f"Could not stop local deployment {route.alias!r}: no persisted deployment record found."
                )
        elif route.provider == "ssh":
            from .providers.ssh_host import stop_ssh_host_deployment

            if not stop_ssh_host_deployment(route.alias):
                raise RuntimeError(
                    f"Could not stop SSH deployment {route.alias!r}: no persisted deployment record found."
                )
        elif route.provider == "prime-inference":
            from .core.prime_inference import PrimeInference

            PrimeInference().delete(route.resource_id)
        elif route.provider != "external":
            provider = ComputeProvider(route.provider)
            backend = BackendType(route.backend)
            for ev in self.orchestrator.stop_app(
                backend,
                app_name=route.app_name or route.alias,
                app_id=route.resource_id or None,
                provider=provider,
                delete_disk=delete_disk,
            ):
                if isinstance(ev, OperationCompleteEvent) and not ev.success:
                    raise RuntimeError(ev.detail or f"Failed to stop {route.alias}")

        store.mark_stopped(route.alias)
        if route.app_name:
            remove_connection(route.app_name)
        return store.telemetry(route.alias)

    def endpoints(self, *, active_only: bool = True) -> list[Endpoint]:
        """List registered gateway endpoints as typed :class:`Endpoint` handles."""
        store = self._store()
        store.sync_from_connection_store()
        try:
            gw_cfg = load_gateway_config()
        except GatewayConfigError as exc:
            log_debug(f"Gateway config error; listing direct endpoints: {exc}")
            gw_cfg = None
        running = gw_cfg is not None and probe_gateway_health(gw_cfg) is not None
        return [
            _endpoint_from_route(route, gw_cfg, gateway_running=running, store_path=store.path)
            for route in store.list_routes(active_only=active_only)
        ]

    def endpoint(self, alias: str = "default") -> Endpoint | None:
        """Resolve one active gateway endpoint by alias, logical alias, or model ID."""
        store = self._store()
        store.sync_from_connection_store()
        route = store.resolve_route(alias)
        if route is None:
            return None
        try:
            gw_cfg = load_gateway_config()
        except GatewayConfigError as exc:
            log_debug(f"Gateway config error; exposing direct endpoint: {exc}")
            gw_cfg = None
        running = gw_cfg is not None and probe_gateway_health(gw_cfg) is not None
        return _endpoint_from_route(route, gw_cfg, gateway_running=running, store_path=store.path)

    def set_alias(
        self,
        alias: str,
        target: str,
        *,
        fallbacks: Sequence[str] = (),
    ) -> LogicalAlias:
        """Point a logical role name (e.g. ``coder``) at a target alias with optional fallbacks."""
        return self._store().set_alias(alias, target, fallback_aliases=fallbacks)

    def remove_alias(self, alias: str) -> bool:
        """Delete a logical role alias."""
        return self._store().remove_alias(alias)

    def list_aliases(self) -> list[LogicalAlias]:
        """Return all configured logical role aliases."""
        return self._store().list_aliases()

    def benchmark(
        self,
        target: str | Endpoint,
        *,
        concurrency: Sequence[int] = (1, 2, 4),
        request_count: int | None = None,
        input_tokens: int = 550,
        output_tokens: int = 128,
        timeout_seconds: int = 300,
    ) -> BenchmarkRunSummary:
        """Run the built-in concurrent streaming benchmark against an alias or :class:`Endpoint`."""
        ep = target if isinstance(target, Endpoint) else self.endpoint(target)
        if ep is None:
            raise ValueError(f"No active endpoint found for {target!r}.")
        backend = BackendType.VLLM if ep.backend == "vllm" else BackendType.LLAMACPP
        try:
            provider = ComputeProvider(ep.provider)
        except ValueError:
            provider = ComputeProvider.MODAL
        cfg = benchmark_config_from_endpoint(
            None,
            backend=backend,
            app_name=ep.alias,
            instance_name=ep.alias,
            server_url=ep.base_url,
            model_name=ep.model,
            concurrency=list(concurrency),
            request_count=request_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            request_timeout_seconds=timeout_seconds,
            provider=provider,
            api_key=ep.api_key or None,
        )
        cfg.hourly_cost_usd = ep.hourly_cost_usd
        summary: BenchmarkRunSummary | None = None
        for event in self.orchestrator.benchmark(cfg):
            if isinstance(event, OperationCompleteEvent):
                if not event.success:
                    raise RuntimeError(event.detail or "Benchmark failed.")
                if isinstance(event.data, BenchmarkRunSummary):
                    summary = event.data
        if summary is None:
            raise RuntimeError("Benchmark did not produce a summary.")
        return summary

    # ── Low-level Orchestrator event-stream facade (backward-compatible) ──────

    def deploy(self, config: DeploymentConfig) -> list[BaseEvent]:
        """Deploy (and, when requested on the config, warm up) one endpoint."""
        return _drain(self.orchestrator.deploy(config))

    def warmup(
        self,
        backend: BackendType,
        server_url: str,
        *,
        timeout: int = 1800,
        app_name: str | None = None,
        served_model_name: str | None = None,
        provider: ComputeProvider = ComputeProvider.MODAL,
        api_key: str | None = None,
        pod_id: str | None = None,
    ) -> list[BaseEvent]:
        """Wait for an already-deployed endpoint to answer."""
        return _drain(
            self.orchestrator.warmup(
                backend,
                server_url,
                timeout=timeout,
                app_name=app_name,
                served_model_name=served_model_name,
                provider=provider,
                api_key=api_key,
                pod_id=pod_id,
            )
        )

    def status(
        self,
        backend: BackendType,
        server_url: str,
        *,
        timeout: int = 60,
        served_model_name: str | None = None,
        provider: ComputeProvider = ComputeProvider.MODAL,
        api_key: str | None = None,
        pod_id: str | None = None,
    ) -> list[BaseEvent]:
        """Probe one endpoint's readiness."""
        return _drain(
            self.orchestrator.check_status(
                backend,
                server_url,
                timeout=timeout,
                served_model_name=served_model_name,
                provider=provider,
                api_key=api_key,
                pod_id=pod_id,
            )
        )

    def logs(
        self,
        backend: BackendType,
        *,
        follow: bool = False,
        app_name: str | None = None,
        app_id: str | None = None,
        provider: ComputeProvider = ComputeProvider.MODAL,
    ) -> list[BaseEvent]:
        """Read one endpoint's logs. ``follow=False`` returns after one pass."""
        return _drain(
            self.orchestrator.tail_logs(
                backend,
                follow=follow,
                app_name=app_name,
                app_id=app_id,
                provider=provider,
            )
        )

    def list_deployments(self, provider: ComputeProvider = ComputeProvider.MODAL) -> list[BaseEvent]:
        """List deployments for one provider."""
        return _drain(self.orchestrator.list_deployments(provider))

    def stop(
        self,
        backend: BackendType,
        *,
        app_name: str | None = None,
        app_id: str | None = None,
        provider: ComputeProvider = ComputeProvider.MODAL,
    ) -> list[BaseEvent]:
        """Stop one deployment. The stream names what, if anything, keeps billing."""
        return _drain(
            self.orchestrator.stop_app(backend, app_name=app_name, app_id=app_id, provider=provider)
        )


def plan(target: str, **kwargs: Any) -> DeploymentPlan:
    """Module-level shortcut for :meth:`Launchpad.plan`."""
    return Launchpad().plan(target, **kwargs)


def up(target: str, **kwargs: Any) -> Endpoint:
    """Module-level shortcut for :meth:`Launchpad.up`."""
    return Launchpad().up(target, **kwargs)


@contextmanager
def serve(target: str, **kwargs: Any) -> Generator[Endpoint, None, None]:
    """Module-level context manager shortcut for :meth:`Launchpad.serve`."""
    with Launchpad().serve(target, **kwargs) as ep:
        yield ep


def down(alias: str, *, delete_disk: bool = False) -> RouteTelemetry | None:
    """Module-level shortcut for :meth:`Launchpad.down`."""
    return Launchpad().down(alias, delete_disk=delete_disk)


def endpoints(*, active_only: bool = True) -> list[Endpoint]:
    """Module-level shortcut for :meth:`Launchpad.endpoints`."""
    return Launchpad().endpoints(active_only=active_only)

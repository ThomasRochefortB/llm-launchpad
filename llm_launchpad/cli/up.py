"""Developer-first ``launchpad up``, ``down``, ``run``, ``alias``, ``smoke``, ``compare``, and ``discover`` CLI flows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
from typing import Any

import typer

from ..api import Launchpad
from ..core.connection_store import remove_connection, save_connection
from ..core.deploy_log_summary import DeployLogSummarizer, beautify_summary_line
from ..core.deployment_lifecycle import (
    LifecycleAttempt,
    LifecycleCallbacks,
    LifecycleOptions,
    run_lifecycle,
)
from ..core.llamacpp_planner import (
    compile_server_args_string,
    serving_requirements,
    tuning_for_architecture,
    tuning_for_gpu_memory,
    tuning_for_objective,
)
from ..core.naming import build_deployment_name
from ..core.orchestrator import Orchestrator
from ..core.prime_auth import load_prime_config
from ..core.prime_backend import PrimeBackend
from ..core.runner import compare_endpoints, run_command_with_env, run_gateway_smoke
from ..core.vast_auth import resolve_vast_credentials
from ..core.vast_backend import VastBackend
from ..engines.sizer import ModelInspection, PlacementCandidate, inspect_model, rank_placements
from ..engines.spec import (
    DeploySpec,
    LaunchpadManifest,
    SshHostConfig,
    load_launchpad_manifest,
    parse_duration_seconds,
    resolve_spec_target,
)
from ..gateway.config import GatewayConfig, GatewayConfigError, ensure_gateway_config, load_gateway_config
from ..gateway.daemon import probe_gateway_health, start_gateway_daemon
from ..gateway.store import GatewayRoute, GatewayStore
from ..protocol.enums import BackendType, ComputeProvider, VisionMode
from ..protocol.events import BaseEvent, ErrorEvent, LogEvent, OperationCompleteEvent, StateChangeEvent
from ..protocol.models import (
    ComputeOffer,
    DeploymentConfig,
    EndpointInfo,
    ModalProviderOptions,
    PrimeProviderOptions,
    VastOffer,
    VastOfferQuery,
    VastProviderOptions,
)

alias_app = typer.Typer(help="Manage logical role aliases (e.g. 'coder' -> target model) and fallbacks.")


def _best_effort_up_gateway() -> GatewayConfig | None:
    """Start the local gateway after a deployment without failing the deployment."""
    try:
        return start_gateway_daemon()
    except GatewayConfigError as exc:
        typer.echo(
            f"Warning: {exc} Continuing without the local gateway; use the direct upstream URL.",
            err=True,
        )
        return None
    except Exception:
        try:
            return ensure_gateway_config()
        except GatewayConfigError as exc:
            typer.echo(
                f"Warning: {exc} Continuing without the local gateway; use the direct upstream URL.",
                err=True,
            )
            return None


def _probe_local_gpu(spec: DeploySpec) -> tuple[str, int, float] | None:
    wanted = {p.strip().lower() for p in spec.providers}
    if not ("any" in wanted or "local" in wanted):
        return None
    try:
        from ..providers.local_host import probe_local_compute

        info = probe_local_compute()
        if info is not None and info.runnable:
            return info.as_placement_tuple()
    except Exception:
        pass
    return None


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


def _probe_live_provider_supply(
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
            from ..providers.ssh_host import probe_ssh_host_gpus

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
        except Exception as exc:
            if wanted == {"prime"}:
                raise typer.BadParameter(str(exc), param_hint="--provider") from exc
            prime_offers = []

    modal_prices: dict[str, float] | None = None
    if allow_all or "modal" in wanted:
        from ..core.modal_auth import get_modal_auth_status
        from ..core.modal_gpu import load_bundled_modal_prices

        if get_modal_auth_status().authenticated or "modal" in wanted:
            modal_prices = load_bundled_modal_prices()
        else:
            modal_prices = {}

    return ssh_gpus, vast_offers, prime_offers, modal_prices


def _build_deployment_config_for_placement(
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


def _print_placement_table(inspection: ModelInspection, placements: list[PlacementCandidate]) -> None:
    vision_str = "on" if inspection.vision_enabled else ("supported (off)" if inspection.vision_supported else "text-only")
    quant_str = f" ({inspection.quant})" if inspection.quant else ""
    spec_str = ""
    if inspection.speculative_decoding is not None:
        spec_cfg = inspection.speculative_decoding
        kind = f"{spec_cfg.method.display_name} draft" if spec_cfg.draft_artifact is not None else "native MTP"
        spec_str = f"  spec={kind}"
    typer.echo(
        f"Model: {inspection.repo_id}{quant_str}  engine={inspection.engine.value}  "
        f"est_vram={inspection.total_vram_gib:.1f} GiB  ctx={inspection.context_tokens:,}  vision={vision_str}{spec_str}"
    )
    if inspection.engine == BackendType.VLLM:
        typer.echo(
            f"Parsers: tool={inspection.parsers.tool_call_parser or 'none'}  "
            f"reasoning={inspection.parsers.reasoning_parser or 'none'} ({inspection.parsers.family})"
        )
    if inspection.architecture_warning:
        typer.secho(f"Warning: {inspection.architecture_warning}", fg=typer.colors.YELLOW)
    typer.echo("")
    typer.echo(f"{'#':<3} {'PROVIDER':<16} {'GPU':<22} {'VRAM':<9} {'HOURLY':<10} {'EST SPEED':<11} {'$/1M':<8} NOTES")
    for idx, p in enumerate(placements[:10], start=1):
        hourly = f"${p.hourly_cost_usd:.2f}/hr" if p.hourly_cost_usd is not None else "n/a"
        speed = f"~{p.estimated_output_tokens_per_second:.0f} tok/s" if p.estimated_output_tokens_per_second else "n/a"
        ppm = (
            f"${p.estimated_cost_per_million_output_tokens_usd:.2f}"
            if p.estimated_cost_per_million_output_tokens_usd is not None
            else "n/a"
        )
        typer.echo(
            f"{idx:<3} {p.provider:<16} {p.gpu_count}x {p.gpu_type:<18} "
            f"{p.total_vram_gib:<5.0f}GiB  {hourly:<10} {speed:<11} {ppm:<8} {p.notes}"
        )


def _up_prime_inference(spec: DeploySpec, *, dry_run: bool, as_json: bool, yes: bool) -> None:
    from ..core.prime_inference import PrimeInference

    if spec.max_hourly_usd is not None or spec.max_spend_usd is not None:
        raise typer.BadParameter("Prime dedicated inference has no price quote for spend limits. Use --provider prime.")
    if (
        spec.gpu_count or spec.gpu_type or spec.quant or spec.revision or spec.runtime_image or spec.engine != "auto"
        or spec.server_args or spec.trust_remote_code or spec.tool_call_parser or spec.reasoning_parser or spec.gpu_ids
    ):
        raise typer.BadParameter("Dedicated inference uses the catalog's GPU, quantization and runtime.")
    client = PrimeInference()
    alias = spec.resolved_alias()
    try:
        model = client.resolve(spec.repo_id)
        if dry_run:
            typer.echo(json.dumps({"alias": alias, "model": model, "hourly_cost_usd": None}, indent=2))
            return
        store = GatewayStore()
        store.sync_from_connection_store()
        existing = store.get_route(alias)
        if existing and existing.active:
            raise typer.BadParameter(f"Alias {alias} is active. Stop it or choose another alias.")
        if not yes:
            typer.confirm(
                f"Reserve one {model['id']} replica on Prime? Hourly rate unknown. "
                "Billing continues while idle until you run launchpad down.", abort=True,
            )
        try:
            gateway = start_gateway_daemon()
        except GatewayConfigError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from None
        deployment_id = client.create(model["id"])
        try:
            typer.echo(f"Waiting for dedicated Prime deployment {deployment_id}…", err=True)
            row = client.wait(deployment_id, lambda line: typer.echo(line, err=True))
            store.upsert_route(GatewayRoute(
                alias=alias, provider="prime-inference", backend="managed", resource_id=deployment_id,
                upstream_url=row["endpointUrl"], model_id=row["servedModelAlias"], display_name=spec.repo_id,
                context_limit=model.get("maxSeqLen"), fallback_aliases=spec.fallback_aliases,
            ))
        except BaseException:
            try:
                client.delete(deployment_id)
            except Exception as exc:
                typer.echo(f"Cleanup unconfirmed for {deployment_id}; billing may continue: {exc}", err=True)
            raise
        _emit_ready_summary(spec, row["endpointUrl"], gateway, as_json=as_json)
    except typer.Exit:
        raise
    except GatewayConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc), param_hint="prime-inference") from exc


def _resolve_up_spec(target: str, manifest: LaunchpadManifest, **kwargs: Any) -> DeploySpec:
    try:
        return resolve_spec_target(target, manifest, **kwargs)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def run_up_command(
    target: str,
    *,
    alias: str | None = None,
    engine: str | None = None,
    quant: str | None = None,
    revision: str | None = None,
    context_tokens: int | None = None,
    concurrency: int | None = None,
    vision: VisionMode | None = None,
    provider: str | None = None,
    gpu_type: str | None = None,
    gpu_count: int | None = None,
    spot: bool | None = None,
    prime_volume: str | None = None,
    max_hourly_usd: float | None = None,
    max_spend_usd: float | None = None,
    idle_shutdown: str | None = None,
    runtime_image: str | None = None,
    strict_arch: bool = False,
    gpu_ids: str | None = None,
    fallback: str | None = None,
    manifest_path: Path | None = None,
    dry_run: bool = False,
    yes: bool = False,
    no_proxy: bool = False,
    as_json: bool = False,
    debug_logs: bool = False,
) -> None:
    """Plan, deploy, verify, and attach any model to the local gateway in one command."""
    manifest = load_launchpad_manifest(explicit_path=manifest_path)
    providers_override = (
        tuple(part.strip() for part in provider.split(",") if part.strip())
        if provider
        else None
    )
    fallbacks_override = (
        tuple(part.strip() for part in fallback.split(",") if part.strip())
        if fallback
        else None
    )
    idle_override = parse_duration_seconds(idle_shutdown) if idle_shutdown is not None else None
    spec = _resolve_up_spec(
        target,
        manifest,
        alias=alias,
        engine=engine,
        quant=quant,
        revision=revision,
        context_tokens=context_tokens,
        concurrency=concurrency,
        vision=vision,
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
        fallback_aliases=fallbacks_override,
    )

    if "prime-inference" in spec.providers:
        if (
            spec.providers != ("prime-inference",) or no_proxy or idle_shutdown is not None
            or context_tokens or concurrency or gpu_ids or vision or strict_arch
        ):
            raise typer.BadParameter("Use prime-inference alone with the gateway and catalog runtime defaults.")
        _up_prime_inference(spec, dry_run=dry_run, as_json=as_json, yes=yes)
        return

    try:
        inspection = inspect_model(spec)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from None

    local_gpu = _probe_local_gpu(spec)
    ssh_gpus, vast_offers, prime_offers, modal_prices = _probe_live_provider_supply(spec, inspection, manifest)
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
    if not placements:
        typer.echo(
            f"Error: no fitting GPU placement found for {spec.repo_id} "
            f"(estimated {inspection.total_vram_gib:.1f} GiB VRAM) under your provider/budget filters.",
            err=True,
        )
        raise typer.Exit(code=1)

    if dry_run:
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "alias": spec.resolved_alias(),
                        "model": inspection.repo_id,
                        "engine": inspection.engine.value,
                        "quant": inspection.quant,
                        "estimated_vram_gib": inspection.total_vram_gib,
                        "context_tokens": inspection.context_tokens,
                        "vision_enabled": inspection.vision_enabled,
                        "placements": [
                            {
                                "provider": p.provider,
                                "gpu_type": p.gpu_type,
                                "gpu_count": p.gpu_count,
                                "total_vram_gib": p.total_vram_gib,
                                "hourly_cost_usd": p.hourly_cost_usd,
                                "first_hour_cost_usd": p.first_hour_cost_usd,
                                "offer_id": p.offer_id,
                                "notes": p.notes,
                                "region": p.region,
                            }
                            for p in placements[:10]
                        ],
                    },
                    indent=2,
                )
            )
            return
        _print_placement_table(inspection, placements)
        return

    chosen = placements[0]
    if not as_json:
        _print_placement_table(inspection, placements[:5])
        typer.echo("")
        spend_note = f", hard cap ${spec.max_spend_usd:.2f}" if spec.max_spend_usd else ""
        if (chosen.offer_id or "").startswith("sandbox-") and chosen.hourly_cost_usd:
            from ..core.prime_sandbox import sandbox_minutes

            try:
                minutes = sandbox_minutes(chosen.hourly_cost_usd, spec.max_spend_usd)
            except ValueError as exc:
                raise typer.BadParameter(str(exc), param_hint="--max-spend") from exc
            spend_note = f", estimated compute cost, lifetime {minutes} min"
        typer.echo(
            f"Selected #1: {chosen.provider} ({chosen.gpu_count}x {chosen.gpu_type}, "
            f"${chosen.hourly_cost_usd or 0.0:.2f}/hr{spend_note}) -> alias '{spec.resolved_alias()}'"
        )
        if (
            not yes
            and chosen.hourly_cost_usd
            and chosen.hourly_cost_usd > 0
            and not typer.confirm("Deploy this placement?", default=True)
        ):
            typer.echo("Aborted.")
            raise typer.Exit(code=1)

    if spec.runtime_image:
        os.environ["LLM_LAUNCHPAD_RUNTIME_IMAGE"] = spec.runtime_image
        if inspection.engine == BackendType.LLAMACPP:
            os.environ["LLAMA_CPP_IMAGE_REF"] = spec.runtime_image

    # Route zero-account local workstation deployments through LocalHostProvider
    if chosen.provider == "local":
        from ..providers.local_host import deploy_local_host

        endpoint = deploy_local_host(
            spec=spec,
            inspection=inspection,
            on_log=lambda line: None if as_json else typer.echo(line),
        )
        gw_cfg = None if no_proxy else _best_effort_up_gateway()
        store = GatewayStore()
        store.sync_from_manifest(manifest)
        store.upsert_route(
            GatewayRoute(
                alias=spec.resolved_alias(),
                app_name=endpoint.name,
                provider="local",
                backend=inspection.engine.value,
                resource_id=spec.resolved_alias(),
                upstream_url=endpoint.web_url or "",
                upstream_api_key=endpoint.endpoint_api_key or "",
                model_id=endpoint.served_model_name or spec.resolved_alias(),
                display_name=inspection.repo_id,
                context_limit=inspection.context_tokens,
                hourly_cost_usd=0.0,
                verified_tools=True,
                verified_vision=inspection.vision_enabled,
                reasoning_enabled=bool(inspection.parsers.reasoning_parser),
                fallback_aliases=spec.fallback_aliases,
            )
        )
        _emit_ready_summary(spec, endpoint.web_url or "", gw_cfg, as_json=as_json)
        return

    # Route BYO-SSH hosts through the dedicated SshHostProvider
    if chosen.provider.startswith("ssh://"):
        from ..providers.ssh_host import deploy_ssh_host

        host_name = chosen.provider.removeprefix("ssh://")
        host_cfg = _configured_ssh_hosts(spec, manifest)[host_name]
        endpoint = deploy_ssh_host(
            host_cfg,
            spec=spec,
            inspection=inspection,
            on_log=lambda line: None if as_json else typer.echo(line),
        )
        gw_cfg = None if no_proxy else _best_effort_up_gateway()
        store = GatewayStore()
        store.sync_from_manifest(manifest)
        store.upsert_route(
            GatewayRoute(
                alias=spec.resolved_alias(),
                app_name=endpoint.name,
                provider="ssh",
                backend=inspection.engine.value,
                resource_id=host_name,
                upstream_url=endpoint.web_url or "",
                upstream_api_key=endpoint.endpoint_api_key or "",
                model_id=endpoint.served_model_name or spec.resolved_alias(),
                display_name=inspection.repo_id,
                context_limit=inspection.context_tokens,
                hourly_cost_usd=0.0,
                verified_tools=True,
                verified_vision=inspection.vision_enabled,
                reasoning_enabled=bool(inspection.parsers.reasoning_parser),
                fallback_aliases=spec.fallback_aliases,
            )
        )
        _emit_ready_summary(spec, endpoint.web_url or "", gw_cfg, as_json=as_json)
        return

    # Cloud placements: build failover ladder across top 3 cloud placements
    cloud_placements = [p for p in placements if p.provider != "local" and not p.provider.startswith("ssh://")][:3]
    if spec.max_spend_usd is not None and any(p.provider == "prime" for p in cloud_placements):
        cloud_placements = cloud_placements[:1]
    attempts = [
        LifecycleAttempt(
            config=_build_deployment_config_for_placement(spec, inspection, p),
            retry_allowed=True,
        )
        for p in cloud_placements
    ]
    summarizer = None if (debug_logs or as_json) else DeployLogSummarizer(inspection.engine)

    def _on_event(event: BaseEvent) -> None:
        if as_json:
            return
        if summarizer is not None:
            if isinstance(event, LogEvent):
                for line in summarizer.transform(event.line, event.operation):
                    typer.echo(beautify_summary_line(line))
            elif isinstance(event, StateChangeEvent):
                for line in summarizer.transform_state(event.detail, event.operation):
                    typer.echo(beautify_summary_line(line))
            elif isinstance(event, ErrorEvent):
                typer.echo(beautify_summary_line(f"Error: {event.message}"), err=True)
        elif isinstance(event, LogEvent):
            typer.echo(event.line)
        elif isinstance(event, ErrorEvent):
            typer.echo(f"Error: {event.message}", err=True)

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
                    name=cfg.app_name or spec.resolved_alias(),
                    backend=cfg.backend,
                    provider=cfg.provider,
                    instance_name=spec.resolved_alias(),
                    web_url=final_url,
                    served_model_name=cfg.served_model_name,
                    endpoint_api_key=cfg.endpoint_api_key,
                    hourly_cost_usd=cfg.price_per_hour_usd,
                ),
            )

    result = run_lifecycle(
        Orchestrator(),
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
        typer.echo(f"Error: {result.outcome}", err=True)
        raise typer.Exit(code=1)

    endpoint_url = result.url or (saved_url[-1] if saved_url else "")
    final_cfg = saved_config[-1] if saved_config else attempts[0].config
    gw_cfg = None if no_proxy else _best_effort_up_gateway()

    store = GatewayStore()
    store.sync_from_manifest(manifest)
    store.upsert_route(
        GatewayRoute(
            alias=spec.resolved_alias(),
            app_name=final_cfg.app_name or spec.resolved_alias(),
            provider=final_cfg.provider.value,
            backend=final_cfg.backend.value,
            resource_id=result.attempts[-1].resource_app_id or "" if result.attempts else "",
            upstream_url=endpoint_url,
            upstream_api_key=final_cfg.endpoint_api_key or "",
            model_id=final_cfg.served_model_name or spec.resolved_alias(),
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
    _emit_ready_summary(spec, endpoint_url, gw_cfg, as_json=as_json)


def _emit_ready_summary(spec: DeploySpec, upstream_url: str, gw_cfg: Any, *, as_json: bool) -> None:
    alias = spec.resolved_alias()
    payload = {
        "alias": alias,
        "upstream_url": upstream_url,
        "gateway_openai_url": gw_cfg.openai_base_url if gw_cfg else None,
        "gateway_anthropic_url": gw_cfg.anthropic_base_url if gw_cfg else None,
        "max_spend_usd": spec.max_spend_usd,
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo("")
    typer.secho(f"Ready: '{alias}' is serving.", fg=typer.colors.GREEN)
    if gw_cfg is not None:
        typer.echo(f"  OpenAI API:    {gw_cfg.openai_base_url}  (model: {alias})")
        typer.echo(f"  Anthropic API: {gw_cfg.anthropic_base_url}  (model: {alias})")
        typer.echo(f"  Chat / Smoke:  launchpad chat {alias} --prompt \"Hello\"  |  launchpad smoke {alias}")
        typer.echo(f"  Benchmark:     launchpad bench {alias}")
    else:
        typer.echo(f"  Direct URL:    {upstream_url}")


def run_down_command(
    alias: str,
    *,
    delete_disk: bool = False,
    yes: bool = False,
) -> None:
    """Stop any deployment by gateway alias across Local, SSH, Vast, Prime, or Modal."""
    store = GatewayStore()
    store.sync_from_connection_store()
    route = store.get_route(alias) or store.resolve_route(alias)
    if route is None:
        typer.echo(f"Error: no deployment found for alias {alias!r}. Run `launchpad ps` to inspect.", err=True)
        raise typer.Exit(code=1)

    tel = store.telemetry(route.alias)
    if not yes:
        spent = f" (accrued ~${route.accrued_usd():.2f})" if route.accrued_usd() is not None else ""
        if not typer.confirm(f"Stop '{route.alias}' on {route.provider}{spent}?", default=True):
            typer.echo("Aborted.")
            raise typer.Exit(code=1)

    if route.provider == "local":
        from ..providers.local_host import stop_local_deployment

        try:
            stopped = stop_local_deployment(route.alias)
        except Exception as exc:
            typer.echo(f"Error: failed to stop '{route.alias}': {exc}", err=True)
            raise typer.Exit(code=1) from exc
        if not stopped:
            typer.echo(f"Error: no local deployment record found for '{route.alias}'.", err=True)
            raise typer.Exit(code=1)
    elif route.provider == "ssh":
        from ..providers.ssh_host import stop_ssh_host_deployment

        try:
            stopped = stop_ssh_host_deployment(route.alias)
        except Exception as exc:
            typer.echo(f"Error: failed to stop '{route.alias}': {exc}", err=True)
            raise typer.Exit(code=1) from exc
        if not stopped:
            typer.echo(f"Error: no SSH deployment record found for '{route.alias}'.", err=True)
            raise typer.Exit(code=1)
    elif route.provider == "external":
        store.remove_route(route.alias)
        typer.echo(f"Removed external upstream route '{route.alias}'.")
        return
    elif route.provider == "prime-inference":
        from ..core.prime_inference import PrimeInference

        try:
            PrimeInference().delete(route.resource_id)
        except (ValueError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    else:
        provider = ComputeProvider(route.provider)
        backend = BackendType(route.backend)
        for event in Orchestrator().stop_app(
            backend,
            app_name=route.app_name or route.alias,
            app_id=route.resource_id or None,
            provider=provider,
            delete_disk=delete_disk,
        ):
            if isinstance(event, LogEvent):
                typer.echo(event.line)
            elif isinstance(event, ErrorEvent):
                typer.echo(f"Error: {event.message}", err=True)
            elif isinstance(event, OperationCompleteEvent) and not event.success:
                raise typer.Exit(code=event.exit_code or 1)

    store.mark_stopped(route.alias)
    if route.app_name:
        remove_connection(route.app_name)
    spent_str = f"${tel.accrued_usd:.2f}" if tel.accrued_usd is not None else "n/a"
    c1m_str = f" (${tel.effective_cost_per_million_tokens:.2f}/1M tok)" if tel.effective_cost_per_million_tokens else ""
    typer.echo(f"Stopped '{route.alias}'. Session spend: {spent_str}{c1m_str}, tokens: {tel.prompt_tokens + tel.completion_tokens:,}.")


def run_discover_command(*, limit: int = 10, as_json: bool = False) -> None:
    """Optional catalog discovery of top open-weight models ranked by AA score."""
    from ..core.openrouter_catalog import load_openrouter_rankings

    rows = load_openrouter_rankings() or ()
    top = list(rows[: max(1, limit)])
    if as_json:
        typer.echo(
            json.dumps(
                [
                    {
                        "rank": row.rank,
                        "name": row.name,
                        "repo_id": row.base_repo_id,
                        "score": row.intelligence_score,
                        "params_b": row.parameter_count_b,
                    }
                    for row in top
                ],
                indent=2,
            )
        )
        return
    if not top:
        typer.echo("No ranked open-weight models available right now (OpenRouter feed unreachable).")
        return
    typer.echo(f"{'RANK':<6} {'SCORE':<7} {'PARAMS':<9} HUGGING FACE REPO")
    for row in top:
        params = f"{row.parameter_count_b:.0f}B" if row.parameter_count_b else "?"
        typer.echo(f"#{row.rank:<5} {row.intelligence_score:<7.1f} {params:<9} {row.base_repo_id}")
    typer.echo("\nDeploy any model directly with: launchpad up <repo_id> --dry-run")


def gateway_health_summary() -> dict[str, Any]:
    """Quick helper for TUI/CLI status surfaces."""
    try:
        cfg = ensure_gateway_config()
    except GatewayConfigError as exc:
        return {
            "running": False,
            "base_url": "",
            "openai_base_url": "",
            "error": str(exc),
        }
    health = probe_gateway_health(cfg)
    return {"running": health is not None, "base_url": cfg.base_url, "openai_base_url": cfg.openai_base_url}


def resolve_gateway_target(target: str) -> tuple[GatewayRoute, str, str | None, str, bool] | None:
    """Resolve a gateway alias into ``(route, base_url, api_key, model_id, via_gateway)``."""
    store = GatewayStore()
    store.sync_from_connection_store()
    try:
        store.sync_from_manifest(load_launchpad_manifest())
    except Exception:
        pass
    route = store.resolve_route(target)
    if route is None:
        return None
    try:
        cfg = load_gateway_config()
    except GatewayConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if cfg is not None and probe_gateway_health(cfg) is not None:
        return route, cfg.base_url, cfg.api_key, route.alias, True
    if route.provider == "prime-inference":
        raise typer.BadParameter("Dedicated Prime inference requires a running Launchpad gateway.")
    return route, route.upstream_url, route.upstream_api_key or None, route.model_id, False


def run_exec_command(
    target: str,
    command: Sequence[str],
    *,
    alias: str | None = None,
    engine: str | None = None,
    quant: str | None = None,
    provider: str | None = None,
    spot: bool | None = None,
    prime_volume: str | None = None,
    max_hourly_usd: float | None = None,
    max_spend_usd: float | None = None,
    keep: bool = False,
    delete_disk: bool = False,
    manifest_path: Path | None = None,
) -> None:
    """Run a command with OPENAI_*/ANTHROPIC_* wired to a model, tearing down on exit."""
    cmd_list = list(command)
    if cmd_list and cmd_list[0] == "--":
        cmd_list = cmd_list[1:]
    if not cmd_list:
        typer.echo("Error: pass a command to execute after the model target (e.g. `launchpad run coder -- pytest`).", err=True)
        raise typer.Exit(code=2)
    lp = Launchpad()
    try:
        with lp.serve(
            target,
            alias=alias,
            engine=engine,
            quant=quant,
            providers=provider,
            spot=spot, prime_volume=prime_volume,
            max_hourly_usd=max_hourly_usd,
            max_spend_usd=max_spend_usd,
            manifest_path=manifest_path,
            reuse_existing=True,
            teardown_on_exit=not keep,
            delete_disk=delete_disk,
            on_log=lambda line: typer.echo(line, err=True),
        ) as ep:
            typer.echo(f"Running with '{ep.alias}' ({ep.openai_base_url})...", err=True)
            exit_code = run_command_with_env(cmd_list, extra_env=ep.env())
            tel = ep.telemetry()
            spent = f"${tel.accrued_usd:.3f}" if tel.accrued_usd is not None else "$0.00"
            c1m = f" (${tel.effective_cost_per_million_tokens:.2f}/1M)" if tel.effective_cost_per_million_tokens else ""
            typer.echo(
                f"Session '{ep.alias}': exit={exit_code}, spend={spent}{c1m}, "
                f"tokens={tel.prompt_tokens + tel.completion_tokens:,}",
                err=True,
            )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


def run_smoke_command(
    model: str | None = None,
    *,
    server_url: str | None = None,
    api_key: str | None = None,
    timeout: int = 60,
    as_json: bool = False,
) -> None:
    """Verify chat streaming, Anthropic translation, count_tokens, Responses API, and tool calling."""
    via_gateway = True
    if server_url:
        base_url = server_url.strip()
        resolved_key = (api_key or "").strip() or None
        resolved_model = (model or "default").strip()
    else:
        resolved = resolve_gateway_target(model or "default")
        if resolved is None:
            typer.echo(
                f"Error: no active model matches {model or 'default'!r}. Run `launchpad ps` or `launchpad up`.",
                err=True,
            )
            raise typer.Exit(code=1)
        _route, base_url, resolved_key, resolved_model, via_gateway = resolved

    results = run_gateway_smoke(
        base_url=base_url,
        api_key=resolved_key,
        model=resolved_model,
        via_gateway=via_gateway,
        timeout=timeout,
    )
    all_passed = all(r.passed for r in results)
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "model": resolved_model,
                    "base_url": base_url,
                    "passed": all_passed,
                    "checks": [
                        {"name": r.name, "passed": r.passed, "detail": r.detail, "latency_ms": r.latency_ms}
                        for r in results
                    ],
                },
                indent=2,
            )
        )
    else:
        typer.echo(f"Smoke test for '{resolved_model}' ({base_url}):")
        for r in results:
            tag = "[ok]" if r.passed else "[FAIL]"
            color = typer.colors.GREEN if r.passed else typer.colors.RED
            lat = f" ({r.latency_ms:.0f}ms)" if r.latency_ms is not None else ""
            typer.secho(f"  {tag:<6} {r.name:<24} {r.detail}{lat}", fg=color)
    if not all_passed:
        raise typer.Exit(code=1)


def run_compare_command(
    models: Sequence[str],
    *,
    prompt: str,
    system: str | None = None,
    max_tokens: int = 256,
    as_json: bool = False,
) -> None:
    """Compare two or more active gateway models side by side on the same prompt."""
    targets: list[tuple[str, str, str | None, str, float | None]] = []
    for name in models:
        resolved = resolve_gateway_target(name)
        if resolved is None:
            typer.echo(f"Error: no active model matches {name!r}. Run `launchpad ps` to inspect.", err=True)
            raise typer.Exit(code=1)
        route, base_url, api_key, model_id, _via_gw = resolved
        targets.append((name, base_url, api_key, model_id, route.hourly_cost_usd))

    entries = compare_endpoints(targets, prompt=prompt, system=system, max_tokens=max_tokens)
    if as_json:
        typer.echo(
            json.dumps(
                [
                    {
                        "alias": e.alias,
                        "ttft_ms": e.ttft_ms,
                        "latency_ms": e.latency_ms,
                        "tok_per_sec": e.tok_per_sec,
                        "output_tokens": e.output_tokens,
                        "est_cost_per_million_usd": e.est_cost_per_million_usd,
                        "reply": e.reply,
                        "error": e.error,
                    }
                    for e in entries
                ],
                indent=2,
            )
        )
        return

    typer.echo(f"{'MODEL':<18} {'TTFT':<10} {'TOK/S':<9} {'TOKENS':<8} {'$/1M':<9} STATUS")
    for e in entries:
        ttft = f"{e.ttft_ms:.0f}ms" if e.ttft_ms is not None else "-"
        tps = f"{e.tok_per_sec:.1f}" if e.tok_per_sec is not None else "-"
        ppm = f"${e.est_cost_per_million_usd:.2f}" if e.est_cost_per_million_usd is not None else "-"
        status = f"ERR: {e.error[:40]}" if e.error else "ok"
        typer.echo(f"{e.alias:<18} {ttft:<10} {tps:<9} {e.output_tokens:<8} {ppm:<9} {status}")
    for e in entries:
        if e.reply:
            typer.echo(f"\n--- {e.alias} ---")
            typer.echo(e.reply)


@alias_app.command("list")
def alias_list(
    as_json: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """List logical role aliases and their fallback chains."""
    store = GatewayStore()
    try:
        store.sync_from_manifest(load_launchpad_manifest())
    except Exception:
        pass
    aliases = store.list_aliases()
    if as_json:
        typer.echo(json.dumps([a.to_dict() for a in aliases], indent=2))
        return
    if not aliases:
        typer.echo("No logical aliases configured. Create one with `launchpad alias set coder <model>`.")
        return
    typer.echo(f"{'ALIAS':<18} {'TARGET':<22} FALLBACKS")
    for a in aliases:
        fb = ", ".join(a.fallback_aliases) if a.fallback_aliases else "-"
        typer.echo(f"{a.alias:<18} {a.target:<22} {fb}")


@alias_app.command("set")
def alias_set(
    alias: str = typer.Argument(..., help="Logical role name (e.g. coder, fast, vision)."),
    target: str = typer.Argument(..., help="Target deployed alias or external upstream name."),
    fallback: str | None = typer.Option(None, "--fallback", help="Comma-separated fallback aliases."),
) -> None:
    """Point a logical alias at a running model without reconnecting coding agents."""
    fallbacks = tuple(p.strip() for p in (fallback or "").split(",") if p.strip())
    store = GatewayStore()
    try:
        saved = store.set_alias(alias, target, fallback_aliases=fallbacks)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from None
    fb_str = f" (fallbacks: {', '.join(saved.fallback_aliases)})" if saved.fallback_aliases else ""
    typer.echo(f"Alias '{saved.alias}' -> '{saved.target}'{fb_str}")


@alias_app.command("rm")
def alias_rm(
    alias: str = typer.Argument(..., help="Logical alias name to remove."),
) -> None:
    """Remove a logical role alias."""
    store = GatewayStore()
    if store.remove_alias(alias):
        typer.echo(f"Removed alias '{alias}'.")
    else:
        typer.echo(f"Error: alias {alias!r} not found.", err=True)
        raise typer.Exit(code=1)

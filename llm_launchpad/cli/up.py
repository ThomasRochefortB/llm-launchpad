"""Developer-first ``launchpad up``, ``launchpad down``, and ``launchpad discover`` CLI flows."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
from typing import Any

import typer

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
from ..gateway.config import ensure_gateway_config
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
            if prime_cfg.api_key and prime_cfg.supports_pod_creation:
                prime_offers = PrimeBackend(prime_cfg).list_offers()
        except Exception:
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
    max_hourly_usd: float | None = None,
    max_spend_usd: float | None = None,
    idle_shutdown: str | None = None,
    runtime_image: str | None = None,
    strict_arch: bool = False,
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
        vision=vision,
        providers=providers_override,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        max_hourly_usd=max_hourly_usd,
        max_spend_usd=max_spend_usd,
        idle_shutdown_seconds=idle_override,
        runtime_image=runtime_image,
        strict_arch=strict_arch if strict_arch else None,
    )

    try:
        inspection = inspect_model(spec)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from None

    ssh_gpus, vast_offers, prime_offers, modal_prices = _probe_live_provider_supply(spec, inspection, manifest)
    placements = rank_placements(
        spec,
        inspection,
        manifest=manifest,
        modal_prices=modal_prices,
        vast_offers=vast_offers,
        prime_offers=prime_offers,
        ssh_host_gpus=ssh_gpus,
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
        gw_cfg = None
        if not no_proxy:
            try:
                gw_cfg = start_gateway_daemon()
            except Exception:
                gw_cfg = ensure_gateway_config()
        store = GatewayStore()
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
            )
        )
        _emit_ready_summary(spec, endpoint.web_url or "", gw_cfg, as_json=as_json)
        return

    # Cloud placements: build failover ladder across top 3 cloud placements
    cloud_placements = [p for p in placements if not p.provider.startswith("ssh://")][:3]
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
    gw_cfg = None
    if not no_proxy:
        try:
            gw_cfg = start_gateway_daemon()
        except Exception:
            gw_cfg = ensure_gateway_config()

    GatewayStore().upsert_route(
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
        typer.echo(f"  Test now:      launchpad chat {alias} --prompt \"Hello\"")
        typer.echo(f"  Benchmark:     launchpad bench --server-url {gw_cfg.base_url} --model {alias} --api-key {gw_cfg.api_key}")
    else:
        typer.echo(f"  Direct URL:    {upstream_url}")


def run_down_command(
    alias: str,
    *,
    delete_disk: bool = False,
    yes: bool = False,
) -> None:
    """Stop any deployment by gateway alias across SSH, Vast, Prime, or Modal."""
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

    if route.provider == "ssh":
        from ..providers.ssh_host import stop_ssh_host_deployment

        stop_ssh_host_deployment(route.alias)
    else:
        provider = ComputeProvider(route.provider)
        backend = BackendType(route.backend)
        for event in Orchestrator().stop_app(
            backend,
            app_name=route.app_name or route.alias,
            app_id=route.resource_id or None,
            provider=provider,
        ):
            if isinstance(event, LogEvent):
                typer.echo(event.line)
            elif isinstance(event, ErrorEvent):
                typer.echo(f"Error: {event.message}", err=True)
            elif isinstance(event, OperationCompleteEvent) and not event.success:
                raise typer.Exit(code=event.exit_code or 1)

        if provider == ComputeProvider.PRIME and delete_disk:
            from ..core.prime_disks import load_stored_prime_disks

            pb = PrimeBackend()
            for disk in load_stored_prime_disks():
                try:
                    pb.delete_disk(disk.id)
                    typer.echo(f"Deleted Prime cache disk {disk.id}.")
                except Exception as exc:
                    typer.echo(f"Warning: could not delete Prime disk {disk.id}: {exc}", err=True)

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
    cfg = ensure_gateway_config()
    health = probe_gateway_health(cfg)
    return {"running": health is not None, "base_url": cfg.base_url, "openai_base_url": cfg.openai_base_url}

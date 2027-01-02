"""CLI commands for the local OpenAI + Anthropic token gateway daemon."""

from __future__ import annotations

import asyncio
import json

import typer

from ..gateway.config import (
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_PORT,
    GatewayConfigError,
    ensure_gateway_config,
    load_gateway_config,
    validate_bind_host,
)
from ..gateway.daemon import (
    fetch_gateway_status,
    probe_gateway_health,
    render_launchd_plist,
    render_systemd_service,
    run_gateway_foreground,
    start_gateway_daemon,
    stop_gateway_daemon,
)
from ..gateway.store import GatewayStore

proxy_app = typer.Typer(help="Manage the local OpenAI & Anthropic token gateway daemon.")


@proxy_app.command("start")
def proxy_start(
    host: str = typer.Option(DEFAULT_GATEWAY_HOST, help="Bind address (loopback recommended)."),
    allow_remote: bool = typer.Option(False, "--allow-remote", help="Allow non-loopback HTTP on a trusted network."),
    port: int = typer.Option(DEFAULT_GATEWAY_PORT, min=1, max=65535, help="Local TCP port."),
    foreground: bool = typer.Option(False, "--foreground", "-f", help="Run in the foreground instead of detaching."),
) -> None:
    """Start the local token gateway daemon."""
    try:
        validate_bind_host(host, allow_remote=allow_remote)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--host") from None
    if foreground:
        try:
            cfg = ensure_gateway_config(host=host, port=port)
        except GatewayConfigError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from None
        typer.echo(f"Launchpad gateway listening on {cfg.base_url} (OpenAI: {cfg.openai_base_url}, Anthropic: {cfg.anthropic_base_url})")
        asyncio.run(run_gateway_foreground(host=cfg.host, port=cfg.port, allow_remote=allow_remote))
        return
    try:
        cfg = start_gateway_daemon(host=host, port=port, allow_remote=allow_remote)
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Gateway running on {cfg.base_url} (pid={cfg.pid or 'running'})")
    typer.echo(f"  OpenAI base URL:    {cfg.openai_base_url}")
    typer.echo(f"  Anthropic base URL: {cfg.anthropic_base_url}")
    typer.echo("Run `launchpad connect <client>` or `eval \"$(launchpad env)\"` to wire your tools.")


@proxy_app.command("stop")
def proxy_stop() -> None:
    """Stop the running local gateway daemon."""
    try:
        stopped = stop_gateway_daemon()
    except GatewayConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if stopped:
        typer.echo("Local gateway stopped.")
    else:
        typer.echo("Local gateway is not running.")


@proxy_app.command("status")
def proxy_status(
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON status."),
) -> None:
    """Show local gateway health, active routes, throughput, and spend."""
    try:
        cfg = load_gateway_config()
    except GatewayConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if cfg is None:
        if as_json:
            typer.echo(json.dumps({"running": False, "routes": []}))
        else:
            typer.echo("Local gateway is not configured. Start it with `launchpad proxy start`.")
        return
    health = probe_gateway_health(cfg)
    running = health is not None
    status_payload = fetch_gateway_status(cfg) if running else None
    if status_payload is None:
        store = GatewayStore()
        store.sync_from_connection_store()
        try:
            from ..engines.spec import load_launchpad_manifest

            store.sync_from_manifest(load_launchpad_manifest())
        except Exception:
            pass
        routes = [
            {**route.to_public_dict(), "telemetry": store.telemetry(route.alias).to_dict()}
            for route in store.list_routes(active_only=False)
        ]
        status_payload = {
            "running": False,
            "base_url": cfg.base_url,
            "openai_base_url": cfg.openai_base_url,
            "anthropic_base_url": cfg.anthropic_base_url,
            "routes": routes,
            "aliases": [a.to_dict() for a in store.list_aliases()],
        }
    else:
        status_payload["running"] = True

    if as_json:
        typer.echo(json.dumps(status_payload, indent=2))
        return

    state_label = "running" if running else "stopped"
    typer.echo(f"Local gateway: {state_label} ({cfg.base_url})")
    typer.echo(f"  OpenAI base URL:    {cfg.openai_base_url}")
    typer.echo(f"  Anthropic base URL: {cfg.anthropic_base_url}")
    raw_routes = status_payload.get("routes")
    routes: list[dict[str, object]] = (
        [item for item in raw_routes if isinstance(item, dict)]
        if isinstance(raw_routes, list)
        else []
    )
    active = [r for r in routes if r.get("active")]
    if not active:
        typer.echo("  Active models: none (deploy one with `launchpad up <model>`)")
        return
    typer.echo("")
    typer.echo(
        f"{'ALIAS':<18} {'PROVIDER':<9} {'ENGINE':<9} {'TOK/S':<8} {'TTFT':<9} {'CACHE':<7} {'SPENT':<9} {'$/1M TOK':<9} MODEL"
    )
    for row in active:
        raw_tel = row.get("telemetry")
        tel: dict[str, object] = raw_tel if isinstance(raw_tel, dict) else {}
        avg_tps = tel.get("avg_tok_per_sec")
        avg_ttft = tel.get("avg_ttft_ms")
        cache_rate = tel.get("cache_hit_rate")
        accrued = row.get("accrued_usd")
        cost_1m = tel.get("effective_cost_per_million_tokens")
        tps = f"{avg_tps:.1f}" if isinstance(avg_tps, (int, float)) else "-"
        ttft = f"{avg_ttft:.0f}ms" if isinstance(avg_ttft, (int, float)) else "-"
        cache_pct = f"{cache_rate * 100:.0f}%" if isinstance(cache_rate, (int, float)) else "-"
        spent = f"${accrued:.2f}" if isinstance(accrued, (int, float)) else "-"
        c1m = f"${cost_1m:.2f}" if isinstance(cost_1m, (int, float)) else "-"
        typer.echo(
            f"{str(row.get('alias') or ''):<18} {str(row.get('provider') or ''):<9} {str(row.get('backend') or ''):<9} "
            f"{tps:<8} {ttft:<9} {cache_pct:<7} {spent:<9} {c1m:<9} {row.get('model_id') or ''}"
        )
    raw_aliases = status_payload.get("aliases")
    if isinstance(raw_aliases, list) and raw_aliases:
        pairs = []
        for entry in raw_aliases:
            if isinstance(entry, dict) and entry.get("alias") and entry.get("target"):
                fb = entry.get("fallback_aliases")
                fb_txt = f" [fallback: {', '.join(fb)}]" if isinstance(fb, list) and fb else ""
                pairs.append(f"{entry['alias']}->{entry['target']}{fb_txt}")
        if pairs:
            typer.echo(f"\nAliases: {', '.join(pairs)}")


@proxy_app.command("service")
def proxy_service(
    target: str = typer.Option("systemd", "--format", help="Service template: systemd or launchd."),
) -> None:
    """Print a user service file (systemd or launchd) for keeping the gateway running."""
    try:
        cfg = ensure_gateway_config()
    except GatewayConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    try:
        validate_bind_host(cfg.host)
    except ValueError:
        raise typer.BadParameter("Gateway service templates require a loopback host.") from None
    fmt = target.strip().lower()
    if fmt == "systemd":
        typer.echo(render_systemd_service(cfg))
    elif fmt == "launchd":
        typer.echo(render_launchd_plist(cfg))
    else:
        typer.echo("Error: --format must be 'systemd' or 'launchd'.", err=True)
        raise typer.Exit(code=2)

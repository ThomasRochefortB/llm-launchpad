"""CLI dispatcher: the default command launches the TUI, with headless
commands available for automation.

This replaces the monolithic ``llm_launchpad.cli`` module while keeping
all non-interactive commands available for automation.
"""

from __future__ import annotations

from ..protocol.enums import VisionMode

import os
import sys
from dataclasses import asdict
import json
from typing import Annotated, Any

import typer

try:
    from rich.console import Console
except Exception:
    Console = None

from ..core.backend import ModalBackend
from ..core.benchmark import (
    benchmark_config_from_endpoint,
    parse_concurrency_values,
)
from ..core.config import ConfigStore
from ..core.connection_store import (
    merge_connections,
    remove_connection,
    rows_from_connection_cache,
    save_connection,
)
from ..core.diagnostics import log_debug, log_exception, setup_logging
from ..core.deploy_log_summary import DeployLogSummarizer, beautify_summary_line
from ..core.hf_models import fetch_gguf_quant_metadata
from ..core.modal_gpu import fetch_modal_gpu_types
from ..core.naming import (
    auto_instance_name_for_backend,
    build_deployment_name,
    legacy_app_name,
    random_function_slug,
    slugify_instance_name,
)
from ..core.providers import refuse as refuse_deployment
from ..core.vast_auth import resolve_vast_credentials
from ..core.prime_auth import get_prime_auth_status
from ..core.opencode import (
    resolve_connection_for_app,
    resolve_connections_for_rows,
    sync_opencode_config,
    visible_launchpad_rows,
)
from ..core.orchestrator import Orchestrator
from ..core.runtime_support import (
    evaluate_llamacpp_architecture,
    load_llamacpp_support_manifest,
)
from ..protocol.enums import BackendType, ComputeProvider, OfferProvider, OperationType
from ..protocol.events import (
    BaseEvent,
    ErrorEvent,
    LogEvent,
    OperationCompleteEvent,
    StateChangeEvent,
)
from ..protocol.models import DeploymentConfig, EndpointInfo, PrimeProviderOptions, VastProviderOptions
from .connect import run_chat_command, run_connect_command, run_env_command
from .jobs import jobs_app
from .prime import prime_auth_app, prime_disks_app, prime_inference_app
from .proxy import proxy_app, proxy_status
from .up import (
    alias_app,
    resolve_gateway_target,
    run_compare_command,
    run_discover_command,
    run_down_command,
    run_exec_command,
    run_smoke_command,
    run_up_command,
)
from .vast import vast_app, vast_auth_app, print_vast_offers

app = typer.Typer(help="llm-launchpad CLI - serve personal LLM endpoints via one local OpenAI & Anthropic gateway.", invoke_without_command=True)
opencode_app = typer.Typer(help="OpenCode integration commands.")
app.add_typer(opencode_app, name="opencode")
app.add_typer(vast_auth_app, name="vast-auth")
app.add_typer(vast_app, name="vast")
app.add_typer(prime_auth_app, name="prime-auth")
app.add_typer(prime_disks_app, name="prime-disks")
app.add_typer(prime_inference_app, name="prime-inference")
app.add_typer(jobs_app, name="jobs")
app.add_typer(proxy_app, name="proxy")
app.add_typer(alias_app, name="alias")


def _version_callback(value: bool) -> None:
    if not value:
        return
    try:
        from importlib.metadata import version as _package_version

        pkg_version = _package_version("llm-launchpad")
    except Exception:
        pkg_version = "unknown"
    typer.echo(f"llm-launchpad {pkg_version}")
    raise typer.Exit()


@app.callback()
def _default(
    ctx: typer.Context,
    version: Annotated[bool | None, typer.Option("--version", callback=_version_callback, is_eager=True, help="Show the installed version and exit.")] = None,
    demo: Annotated[bool, typer.Option("--demo", help="Launch the TUI with fake deployments for local UI iteration (no cloud calls).")] = False,
    manage: Annotated[bool, typer.Option("--manage", help="Open directly on the Manage screen (use with --demo).")] = False,
) -> None:
    """Launch the TUI when no subcommand is given."""
    if ctx.invoked_subcommand is None:
        tui(demo=demo, manage=manage)
    elif demo or manage:
        raise typer.BadParameter("--demo and --manage apply only when launching the TUI.")


def _print_event(
    event: object,
    summarizer: DeployLogSummarizer | None = None,
) -> None:
    """Print a protocol event to stdout/stderr for headless mode."""
    if summarizer is not None:
        if isinstance(event, LogEvent):
            for line in summarizer.transform(event.line, event.operation):
                typer.echo(beautify_summary_line(line))
            return
        if isinstance(event, StateChangeEvent):
            for line in summarizer.transform_state(event.detail, event.operation):
                typer.echo(beautify_summary_line(line))
            return
        if isinstance(event, ErrorEvent):
            typer.echo(beautify_summary_line(f"Error: {event.message}"), err=True)
            return
        if isinstance(event, OperationCompleteEvent):
            if event.success:
                typer.echo(beautify_summary_line(f"Done ({event.operation.value})."))
            else:
                typer.echo(beautify_summary_line(f"Failed ({event.operation.value}): {event.detail}"), err=True)
            return
    if isinstance(event, LogEvent):
        typer.echo(event.line)
    elif isinstance(event, StateChangeEvent):
        typer.echo(f"[{event.current.value}] {event.detail}")
    elif isinstance(event, ErrorEvent):
        typer.echo(f"Error: {event.message}", err=True)
    elif isinstance(event, OperationCompleteEvent):
        if event.success:
            typer.echo(f"Done ({event.operation.value}).")
        else:
            typer.echo(f"Failed ({event.operation.value}): {event.detail}", err=True)


def _ensure(ok: bool, msg: str) -> None:
    if not ok:
        typer.echo(msg, err=True)
        raise typer.Exit(code=1)


def _raise_on_failed_completion(event: object) -> None:
    """Exit when an operation-complete event reports failure."""
    if isinstance(event, OperationCompleteEvent) and not event.success:
        raise typer.Exit(code=event.exit_code or 1)


def _preflight(
    provider: ComputeProvider = ComputeProvider.MODAL,
) -> tuple[Orchestrator, str]:
    orch = Orchestrator()
    ok, username, err = orch.preflight(provider)
    _ensure(ok, err)
    return orch, username


def _ensure_tui_runtime() -> None:
    """Require a terminal before handing off to Textual."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        typer.echo("Error: llm-launchpad TUI requires an interactive terminal (TTY).", err=True)
        raise typer.Exit(code=1)


def _resolve_deploy_target(
    backend: BackendType,
    model_hint: str | None,
    instance_name: str | None,
    app_name: str | None,
    provider: ComputeProvider = ComputeProvider.MODAL,
) -> tuple[str, str]:
    """Resolve (instance_name, app_name) for deployment."""
    explicit_app = (app_name or "").strip()
    if explicit_app:
        explicit_instance = (instance_name or "").strip() or slugify_instance_name(explicit_app)
        return explicit_instance, explicit_app

    explicit_instance = (instance_name or "").strip()
    if explicit_instance:
        slug = slugify_instance_name(explicit_instance)
        return slug, build_deployment_name(provider, backend, slug)

    auto = auto_instance_name_for_backend(backend, model_hint)
    return auto, build_deployment_name(provider, backend, auto)


def _backend_instances(backend: BackendType) -> list[EndpointInfo]:
    # Modal keeps a row per stopped revision, so the raw list reports one
    # logical app many times and target resolution refused to pick a single
    # instance. visible_launchpad_rows collapses them, preferring a live row.
    rows = visible_launchpad_rows(ModalBackend.list_apps() or [])
    return [row for row in rows if row.backend == backend]


def _provider_instances(
    backend: BackendType,
    provider: ComputeProvider,
) -> list[EndpointInfo]:
    if provider == ComputeProvider.MODAL:
        return _backend_instances(backend)
    rows = _list_provider_deployments(provider) or []
    return [row for row in visible_launchpad_rows(rows) if row.backend == backend]


def _resolve_manage_app_name(
    backend: BackendType,
    app_name: str | None,
    instance_name: str | None,
    provider: ComputeProvider = ComputeProvider.MODAL,
) -> str:
    explicit_app = (app_name or "").strip()
    if explicit_app:
        return explicit_app
    explicit_instance = (instance_name or "").strip()
    if explicit_instance:
        return build_deployment_name(provider, backend, explicit_instance)

    matches = (
        _backend_instances(backend)
        if provider == ComputeProvider.MODAL
        else _provider_instances(backend, provider)
    )
    if len(matches) == 1:
        return matches[0].name
    if len(matches) > 1:
        typer.echo(
            f"Multiple '{backend.value}' instances found. "
            "Specify --instance-name or --app-name. Use `llm-launchpad list` to inspect instances.",
            err=True,
        )
        raise typer.Exit(code=1)
    if provider == ComputeProvider.MODAL:
        return legacy_app_name(backend)
    return build_deployment_name(provider, backend, "default")


def _resolve_manage_target(
    backend: BackendType,
    provider: ComputeProvider,
    app_name: str | None,
    instance_name: str | None,
) -> EndpointInfo:
    """Resolve a management target and hydrate its locally stored connection."""
    target_name = _resolve_manage_app_name(backend, app_name, instance_name, provider)
    rows = _provider_instances(backend, provider)
    merge_connections(rows)
    row = next((item for item in rows if item.name == target_name), None)
    if row is not None:
        return row
    fallback = EndpointInfo(name=target_name, backend=backend, provider=provider)
    merge_connections([fallback])
    return fallback


def _resolve_probe_url(
    target: EndpointInfo,
    provider: ComputeProvider,
    username: str,
    server_url: str | None,
    function_slug: str | None,
) -> str:
    """Resolve the endpoint URL in the same order for status and warmup."""
    url = server_url or os.environ.get("SERVER_URL")
    if url:
        return url
    if provider == ComputeProvider.MODAL:
        slug = function_slug or os.environ.get("MODAL_FUNCTION_SLUG")
        if slug or not target.web_url:
            url = ModalBackend.default_server_url(username, app_name=target.name, function_slug=slug)
    url = url or target.web_url
    if not url:
        typer.echo("Error: could not resolve the endpoint URL for this deployment.", err=True)
        raise typer.Exit(code=1)
    return url


def _probe_provider_options(provider: ComputeProvider, target: EndpointInfo) -> dict[str, Any]:
    if provider == ComputeProvider.MODAL and not target.endpoint_api_key:
        return {}
    return {"provider": provider, "api_key": target.endpoint_api_key, "pod_id": target.app_id}


def _print_banner() -> None:
    if Console is None:
        typer.echo("llm-launchpad")
        return
    try:
        from rich.panel import Panel
        from importlib.metadata import version
    except Exception:
        typer.echo("llm-launchpad")
        return
    try:
        v = version("llm-launchpad")
        subtitle = f"v{v}  ·  Modal LLM backends"
    except Exception:
        subtitle = "Modal LLM backends"
    console = Console()
    console.print(Panel.fit("llm-launchpad", subtitle=subtitle, border_style="cyan"))


def _connected_compute_providers() -> tuple[ComputeProvider, ...]:
    providers: list[ComputeProvider] = []
    if ModalBackend.is_cli_available():
        providers.append(ComputeProvider.MODAL)
    try:
        if get_prime_auth_status().authenticated:
            providers.append(ComputeProvider.PRIME)
    except Exception:
        log_exception("Prime auth probe failed while listing connected providers")
    try:
        if resolve_vast_credentials().api_key:
            providers.append(ComputeProvider.VAST)
    except ValueError:
        pass
    return tuple(providers)


def _load_visible_launchpad_rows(
    provider: ComputeProvider = ComputeProvider.MODAL,
) -> list[EndpointInfo] | None:
    rows = _list_provider_deployments(provider)
    if rows is None:
        return None
    return visible_launchpad_rows(merge_connections(rows))


def _list_provider_deployments(provider: ComputeProvider) -> list[EndpointInfo] | None:
    """List deployments for one provider; ``None`` when the listing is unavailable."""
    from ..core.provider_adapters import listing_adapter

    listing = listing_adapter(provider).list()
    if not listing.available:
        return None
    return list(listing.rows)


def _load_rows_for_opencode_sync(
    provider: ComputeProvider | None = None,
    *,
    persist_backfill: bool = True,
) -> tuple[list[EndpointInfo] | None, tuple[ComputeProvider, ...], list[str]]:
    """Load deployments for OpenCode sync and the providers that were listed.

    Returns ``(rows, live_listed_providers, fallback_notes)``. When a provider
    listing is unavailable its cached connection summaries are used instead so
    known deployments stay in scope; only successfully listed providers are
    returned as prune scope. ``None`` rows mean no deployment source was found.
    """
    connected = _connected_compute_providers()
    providers = (
        (provider,)
        if provider is not None
        else (connected or (ComputeProvider.MODAL, ComputeProvider.PRIME))
    )
    collected: list[EndpointInfo] = []
    listed: list[ComputeProvider] = []
    notes: list[str] = []
    for compute_provider in providers:
        rows = _list_provider_deployments(compute_provider)
        if rows is not None:
            collected.extend(rows)
            listed.append(compute_provider)
            continue
        cached_rows = [
            row
            for row in rows_from_connection_cache(persist_backfill=persist_backfill)
            if row.provider == compute_provider
        ]
        if cached_rows:
            collected.extend(cached_rows)
            notes.append(f"{compute_provider.value.title()} listing failed; using cached connection summaries.")
        else:
            notes.append(f"{compute_provider.value.title()} listing failed and no cached connections are available.")
    if not listed and not collected:
        return None, (), notes
    return (
        visible_launchpad_rows(merge_connections(collected, persist_backfill=persist_backfill)),
        tuple(listed),
        notes,
    )


def _sync_opencode_cli(
    *,
    target_app_name: str | None = None,
    target_url: str | None = None,
    target_config: DeploymentConfig | None = None,
    current_rows: list[EndpointInfo] | None = None,
    remove_app_names: list[str] | None = None,
    prune_providers: tuple[ComputeProvider, ...] | None = None,
    username: str = "",
    dry_run: bool = False,
    fail_on_error: bool = False,
) -> None:
    target = None
    targets = None
    if target_app_name:
        target = resolve_connection_for_app(
            target_app_name,
            rows=current_rows,
            username=username,
            fallback_config=target_config,
            fallback_server_url=target_url,
        )
    elif current_rows is not None:
        targets = resolve_connections_for_rows(current_rows, username=username)
    try:
        result = sync_opencode_config(
            target=target,
            targets=targets,
            current_rows=current_rows,
            remove_app_names=remove_app_names,
            prune_providers=prune_providers,
            dry_run=dry_run,
        )
    except Exception as exc:
        message = f"OpenCode sync failed: {exc}"
        if fail_on_error:
            typer.echo(message, err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(message, err=True)
        return

    for line in result.messages:
        typer.echo(line)


def _lifecycle_exit_code(outcome: object | None) -> int:
    """Map a failed lifecycle outcome to the CLI exit code."""
    code = getattr(outcome, "failure_exit_code", None) if outcome is not None else None
    if isinstance(code, int) and code > 0:
        return code
    return 1


def _deploy_and_maybe_warmup(
    orch: Orchestrator,
    *,
    username: str,
    backend: BackendType,
    config: DeploymentConfig,
    server_url: str | None,
    do_warmup: bool,
    timeout: int,
    tail_logs: bool,
    debug_logs: bool = False,
) -> None:
    """Run deploy, optional warmup, and OpenCode sync for CLI commands."""
    from ..core.deployment_lifecycle import (
        LifecycleAttempt,
        LifecycleCallbacks,
        LifecycleOptions,
        run_lifecycle,
    )
    from ..protocol.enums import AttemptDisposition

    summarizer = None if debug_logs else DeployLogSummarizer(backend)
    published_url: str | None = None
    published_endpoint: EndpointInfo | None = None
    published_config: DeploymentConfig = config
    synced_app: str | None = None

    def _publish(
        saved: DeploymentConfig,
        url: str | None,
        endpoint: EndpointInfo | None,
    ) -> None:
        nonlocal published_url, published_endpoint, published_config, synced_app
        published_config = saved
        # The lifecycle owns endpoint resolution and warmup: only endpoint
        # objects and warmup replacements publish here. Log-scraped Modal
        # URLs seed nothing; the lifecycle already resolves the serving URL
        # (including the deterministic Modal fallback) and hands it back.
        if endpoint is not None:
            published_endpoint = endpoint
            if endpoint.web_url:
                published_url = endpoint.web_url
        elif url and published_endpoint is not None and published_url is None:
            published_url = url
        if published_url:
            save_connection(
                published_config,
                published_endpoint
                or EndpointInfo(
                    name=published_config.app_name or "",
                    backend=published_config.backend,
                    web_url=published_url,
                ),
            )
        if published_url and not do_warmup:
            _sync_opencode_cli(
                target_app_name=published_config.app_name,
                target_url=published_url,
                target_config=published_config,
                current_rows=_load_visible_launchpad_rows(published_config.provider),
                prune_providers=(published_config.provider,),
                username=username,
            )
            synced_app = published_config.app_name

    def _on_event(event: BaseEvent) -> None:
        _print_event(event, summarizer=summarizer)
        # The lifecycle owns failure accounting and cleanup; raising here
        # would abort the run before it records the outcome, and the typed
        # result below already carries the provider's exit code.

    def _save_credentials(
        saved: DeploymentConfig, url: str | None, endpoint: EndpointInfo | None
    ) -> None:
        nonlocal published_config
        published_config = saved
        # Pre-certification save: persist the bearer key without publishing
        # the unverified URL or syncing OpenCode.
        target_url = (endpoint.web_url if endpoint and endpoint.web_url else None) or url
        if not target_url:
            return
        save_connection(
            saved,
            endpoint
            or EndpointInfo(name=saved.app_name or "", backend=saved.backend, web_url=target_url),
        )

    from ..core.deployment_preflight import lifecycle_attempts_for_configs

    attempt_specs = lifecycle_attempts_for_configs([config])
    spec = attempt_specs[0]
    result = run_lifecycle(
        orch,
        [LifecycleAttempt(config=config, retry_allowed=False, plan=spec.plan)],
        options=LifecycleOptions(
            warmup_timeout_seconds=timeout,
            tail_logs=tail_logs,
            server_url_override=server_url,
            warmup_enabled=do_warmup,
            modal_username=username,
        ),
        callbacks=LifecycleCallbacks(on_event=_on_event, on_connection=_publish, on_credentials=_save_credentials),
    )
    outcome = result.attempts[0] if result.attempts else None
    if outcome is not None and outcome.endpoint_url:
        published_url = outcome.endpoint_url
    if outcome is not None and outcome.endpoint is not None:
        published_endpoint = outcome.endpoint
    if not result.succeeded:
        if synced_app:
            remove_connection(config.app_name or "")
            _sync_opencode_cli(
                current_rows=_load_visible_launchpad_rows(config.provider),
                remove_app_names=[config.app_name or ""],
                prune_providers=(config.provider,),
                username=username,
            )
        # The lifecycle already emitted the failed completion; surface the
        # terminal state without re-raising a second completion event. The
        # provider's own exit code travels on the failure outcome.
        if outcome is not None and outcome.disposition == AttemptDisposition.CANCELLED:
            raise typer.Exit(code=130)
        raise typer.Exit(code=_lifecycle_exit_code(outcome))
    if not published_url and config.provider == ComputeProvider.MODAL:
        # A Modal deploy that emitted no URL still has a deterministic serving
        # address from its app name and function slug.
        published_url = ModalBackend.default_server_url(
            username,
            app_name=config.app_name,
            function_slug=config.function_slug,
        )
    if published_url and synced_app != published_config.app_name:
        endpoint = published_endpoint or EndpointInfo(
            name=published_config.app_name or "",
            backend=published_config.backend,
            instance_name=published_config.instance_name,
            provider=published_config.provider,
        )
        endpoint.web_url = published_url
        endpoint.endpoint_api_key = published_config.endpoint_api_key
        save_connection(published_config, endpoint)
        _sync_opencode_cli(
            target_app_name=published_config.app_name,
            target_url=published_url,
            target_config=published_config,
            current_rows=_load_visible_launchpad_rows(published_config.provider),
            prune_providers=(published_config.provider,),
            username=username,
        )


@app.command("tui")
def tui(
    mouse: Annotated[bool | None, typer.Option("--mouse/--no-mouse", hidden=True, help="Legacy option; terminal-native selection is always enabled.")] = None,
    demo: Annotated[bool, typer.Option("--demo", help="Launch the TUI with fake deployments for local UI iteration (no cloud calls).")] = False,
    manage: Annotated[bool, typer.Option("--manage", help="Open directly on the Manage screen (use with --demo).")] = False,
) -> None:
    """Interactive terminal UI for deploying and managing LLM backends."""
    if manage and not demo:
        raise typer.BadParameter("--manage currently requires --demo.")
    try:
        if demo:
            from ..tui.demo import DemoTuiApp

            app_cls: Any = DemoTuiApp
        else:
            from ..tui.app import TuiApp

            app_cls = TuiApp
    except ImportError as exc:
        typer.echo(f"Error: Textual is required for the TUI. Install with: pip install textual\n({exc})", err=True)
        raise typer.Exit(code=1) from exc

    _ensure_tui_runtime()
    app_instance = (
        app_cls(mouse_enabled=mouse, open_manage=manage)
        if demo
        else app_cls(mouse_enabled=mouse)
    )
    try:
        app_instance.run(mouse=False)
    finally:
        if not demo:
            from ..core.backend import ModalBackend
            ModalBackend.terminate_all()
    # Textual swallows unhandled exceptions: it prints the traceback, sets a
    # return code and lets run() return normally. Reporting success after that
    # hides a crash from anything scripting the CLI.
    return_code = getattr(app_instance, "return_code", None)
    if isinstance(return_code, int) and return_code:
        raise typer.Exit(code=return_code)


@app.command("doctor")
def doctor() -> None:
    """Check local prerequisites and print a fix hint for each failure."""
    from ..core.doctor import doctor_exit_code, run_doctor_checks

    checks = run_doctor_checks()
    for check in checks:
        if check.ok:
            marker = "ok"
        elif check.required:
            marker = "FAIL"
        else:
            marker = "warn"
        suffix = f": {check.detail}" if check.detail else ""
        typer.echo(f"[{marker}] {check.name}{suffix}")
        if not check.ok and check.hint:
            typer.echo(f"       fix: {check.hint}")
    failed = [check for check in checks if not check.ok and check.required]
    if failed:
        typer.echo(f"{len(failed)} required check(s) failed; see hints above.", err=True)
        raise typer.Exit(code=doctor_exit_code(checks))


@app.command("gpu-types")
def gpu_types(
    timeout: int = typer.Option(10, min=1, help="Modal docs request timeout in seconds"),
) -> None:
    """Fetch Modal GPU type values from the Modal docs page."""
    try:
        values = fetch_modal_gpu_types(timeout=float(timeout))
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for value in values:
        typer.echo(value)


@app.command("llamacpp-support")
def llamacpp_support(
    repo_id: str | None = typer.Option(None, help="Hugging Face GGUF repo to check against the pinned llama.cpp runtime"),
    revision: str | None = typer.Option(None, help="Optional Hugging Face revision"),
    architecture: str | None = typer.Option(None, help="GGUF general.architecture value to check directly"),
    output_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON"),
) -> None:
    """List supported llama.cpp architectures or preflight one GGUF repo."""

    resolved_architecture = architecture
    if repo_id:
        try:
            metadata = fetch_gguf_quant_metadata(repo_id, revision=revision)
        except Exception as exc:
            typer.echo(f"Error: could not inspect {repo_id}: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        resolved_architecture = metadata.architecture

    if repo_id or architecture:
        decision = evaluate_llamacpp_architecture(resolved_architecture)
        payload = {
            "repo_id": repo_id,
            "architecture": decision.architecture,
            "status": decision.status.value,
            "runtime_id": decision.runtime_id,
            "image_ref": decision.image_ref,
            "message": decision.message,
        }
        if output_json:
            typer.echo(json.dumps(payload, indent=2))
        else:
            if repo_id:
                typer.echo(f"repo: {repo_id}")
            typer.echo(f"architecture: {decision.architecture or 'unknown'}")
            typer.echo(f"status: {decision.status.value}")
            typer.echo(f"runtime: {decision.runtime_id}")
            typer.echo(decision.message)
        return

    manifest = load_llamacpp_support_manifest()

    payload = {
        "runtime_id": manifest.runtime_id,
        "runtime_build": manifest.runtime_build,
        "image_ref": manifest.image_ref,
        "image_digest": manifest.image_digest,
        "source_revision": manifest.source_revision,
        "architectures": sorted(manifest.architectures),
    }
    if output_json:
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo(f"runtime: {manifest.runtime_id}")
    typer.echo(f"image: {manifest.image_ref}@{manifest.image_digest}")
    typer.echo("supported general.architecture values:")
    for value in sorted(manifest.architectures):
        typer.echo(value)


@app.command("offers")
def offers(
    gpu_type: str | None = typer.Option(None, help="GPU type filter"),
    gpu_count: int | None = typer.Option(None, min=1, help="GPU count filter"),
    region: str | None = typer.Option(None, help="Region or country filter"),
    disk_id: str | None = typer.Option(None, help="Only offers compatible with a Prime disk"),
    secure_only: bool | None = typer.Option(None, help="Datacenter offers only. Default: on for Prime, off for Vast."),
    on_demand_only: bool = typer.Option(True, help="Hide spot offers"),
    spot: bool = typer.Option(False, "--spot", help="Show only interruptible Prime GPU sandboxes."),
    output_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON"),
    provider: OfferProvider = typer.Option(OfferProvider.PRIME, help="Marketplace: prime or vast."),
    disk_gb: int | None = typer.Option(None, min=1, help="Vast disk allocation for pricing in GiB (default 100)."),
    min_reliability: float | None = typer.Option(None, min=0, max=1, help="Vast minimum reliability score (default 0.99)."),
    limit: int | None = typer.Option(None, min=1, max=500, help="Vast maximum search results (default 100)."),
) -> None:
    """List Prime availability or verified on-demand Vast rentals."""
    if provider == OfferProvider.VAST:
        from ..protocol.models import VastOfferQuery

        if disk_id is not None or not on_demand_only or spot:
            raise typer.BadParameter("Vast supports on-demand instances without a Prime disk ID.")
        print_vast_offers(VastOfferQuery(
            gpu_type=gpu_type, gpu_count=gpu_count or 1, country=region,
            disk_gb=disk_gb if disk_gb is not None else 100,
            min_reliability=min_reliability if min_reliability is not None else 0.99,
            datacenter_only=bool(secure_only), limit=limit if limit is not None else 100,
        ), output_json=output_json)
        return
    if provider != OfferProvider.PRIME:
        raise typer.BadParameter("Unsupported offer provider.")
    if any(value is not None for value in (disk_gb, min_reliability, limit)):
        raise typer.BadParameter("--disk-gb, --min-reliability, and --limit require --provider vast.")
    orch, _ = _preflight(ComputeProvider.PRIME)
    try:
        filters: dict[str, Any] = {"gpu_type": gpu_type, "gpu_count": gpu_count, "region": region, "disk_id": disk_id}
        rows = [] if spot else orch.prime_backend.list_offers(**filters)
        if spot or (not on_demand_only and orch.prime_backend.sandboxes):
            rows.extend(orch.prime_backend.list_offers(**filters, spot=True))
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if secure_only is not False:
        from ..core.prime_offers import prime_offer_is_isolated

        rows = [row for row in rows if prime_offer_is_isolated(row)]
    if on_demand_only and not spot:
        rows = [row for row in rows if not row.is_spot]
    rows.sort(
        key=lambda row: (
            row.price_per_hour is None,
            row.price_per_hour if row.price_per_hour is not None else float("inf"),
            row.id,
        )
    )
    if output_json:
        typer.echo(json.dumps([asdict(row) for row in rows], indent=2))
        return
    if not rows:
        typer.echo("No Prime GPU offers matched the requested filters.")
        return
    if any(row.id.startswith("sandbox-") for row in rows):
        typer.echo("Sandbox estimates include CPU, RAM and root disk. Spot is interruptible; on-demand requires beta access.")
    typer.echo("ID      GPU                 Location              Security       Price/hr")
    for row in rows:
        gpu = f"{row.gpu_count}x {row.gpu_type}"
        location = row.country or row.region or row.data_center or "-"
        price = f"${row.price_per_hour:.3f}" if row.price_per_hour is not None else "-"
        typer.echo(f"{row.id:<7} {gpu:<19} {location:<21} {(row.security or '-'):<14} {price}")


def _parse_idle_shutdown(value: str | None) -> int | None:
    """``None`` defers to Settings; ``off`` disables; otherwise a duration."""
    if value is None:
        return None
    if value.strip().casefold() in {"off", "never", "0"}:
        return 0
    from ..tui.screens.settings import parse_scaledown_window

    try:
        return parse_scaledown_window(value)
    except ValueError as exc:
        raise typer.BadParameter("--idle-shutdown must be a duration like 1h or 30m, or off.") from exc


def _build_cli_deployment_config(
    *,
    provider: ComputeProvider,
    backend: BackendType,
    do_deploy: bool,
    preload: bool = True,
    vision: VisionMode = VisionMode.AUTO,
    projector_repo: str | None = None,
    projector_revision: str | None = None,
    projector_file: str | None = None,
    image_limit: int = 1,
    mm_processor_kwargs: str | None = None,
    preset: str | None = None,
    repo_id: str | None = None,
    quant: str | None = None,
    revision: str | None = None,
    server_args: str | None = None,
    n_gpu_layers: int | None = None,
    mtp: bool = True,
    dspark: bool = False,
    dspark_repo: str | None = None,
    dspark_file: str | None = None,
    model_name: str | None = None,
    model_revision: str | None = None,
    served_model_name: str | None = None,
    fast_boot: bool | None = None,
    n_gpu: int | None = None,
    gpu_type: str | None = None,
    gpu_count: int | None = None,
    trust_remote_code: bool | None = None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    reasoning_parser: str | None = None,
    tool_call_parser: str | None = None,
    default_chat_template_kwargs: str | None = None,
    instance_name: str | None = None,
    app_name: str | None = None,
    idle_shutdown_seconds: int | None = None,
    prime_offer_id: str | None = None,
    spot: bool = False,
    prime_volume: str | None = None,
    prime_region: str | None = None,
    prime_disk_id: str | None = None,
    prime_disk: bool = True,
    keep_failed_pod: bool = False,
    allow_insecure_http: bool = False,
    vast_offer_id: str | None = None,
    vast_disk_gb: int = 100,
    max_hourly_cost: float | None = None,
) -> tuple[DeploymentConfig, str, str]:
    """Build a normalized ``DeploymentConfig`` and resolved target names for CLI commands."""
    model_hint = model_name if backend == BackendType.VLLM else (repo_id or preset)
    resolved_instance, resolved_app_name = _resolve_deploy_target(
        backend,
        model_hint=model_hint,
        instance_name=instance_name,
        app_name=app_name,
        provider=provider,
    )
    provider_options: PrimeProviderOptions | VastProviderOptions | None = None
    if (spot or prime_volume) and provider != ComputeProvider.PRIME:
        raise typer.BadParameter("--spot and --prime-volume require --provider prime.")
    if provider == ComputeProvider.PRIME:
        provider_options = PrimeProviderOptions(
            offer_id=prime_offer_id,
            region=prime_region,
            disk_id=prime_disk_id,
            keep_failed_resource=keep_failed_pod,
            allow_insecure_http=allow_insecure_http,
            auto_disk=prime_disk,
            spot=spot, volume=prime_volume, max_hourly_cost_usd=max_hourly_cost,
        )
    elif provider == ComputeProvider.VAST:
        provider_options = VastProviderOptions(vast_offer_id or "", vast_disk_gb, max_hourly_cost or 0)
    config = DeploymentConfig(
        vision_mode=vision,
        projector_repo=projector_repo,
        projector_revision=projector_revision,
        projector_file=projector_file,
        image_limit=image_limit,
        mm_processor_kwargs=mm_processor_kwargs,
        backend=backend,
        provider=provider,
        do_deploy=do_deploy,
        preload=preload,
        preset=preset,
        repo_id=repo_id,
        quant=quant,
        revision=revision,
        server_args=server_args,
        n_gpu_layers=n_gpu_layers,
        allow_speculative_decoding=mtp,
        dspark=dspark,
        dspark_repo=dspark_repo,
        dspark_file=dspark_file,
        model_name=model_name,
        model_revision=model_revision,
        served_model_name=served_model_name,
        fast_boot=fast_boot,
        n_gpu=n_gpu,
        gpu_type=gpu_type,
        gpu_count=(gpu_count or 1) if provider == ComputeProvider.VAST else gpu_count,
        trust_remote_code=trust_remote_code,
        max_context_tokens=max_model_len,
        max_concurrent_sequences=max_num_seqs,
        reasoning_parser=reasoning_parser,
        tool_call_parser=tool_call_parser,
        default_chat_template_kwargs=default_chat_template_kwargs,
        instance_name=resolved_instance,
        app_name=resolved_app_name,
        idle_shutdown_seconds=idle_shutdown_seconds,
        provider_options=provider_options,
    )
    return config, resolved_instance, resolved_app_name


_ComputeProviderOption = Annotated[ComputeProvider, typer.Option(help="Compute provider: modal, prime, or vast")]
_BackendOption = Annotated[BackendType, typer.Option(help="Backend: llamacpp or vllm")]
_TargetInstanceOption = Annotated[str | None, typer.Option(help="Target instance name")]
_TargetAppOption = Annotated[str | None, typer.Option(help="Target deployment name")]
_ProbeUrlOption = Annotated[str | None, typer.Option(help="Deployed web URL")]
_ProbeModelOption = Annotated[str | None, typer.Option(help="Served model name for llama.cpp probes")]
_ProbeFunctionSlugOption = Annotated[str | None, typer.Option(help="Modal function slug suffix used in endpoint URL")]

_MtpOption = Annotated[bool, typer.Option("--mtp/--no-mtp", help=("Use native MTP speculative decoding when the GGUF carries NextN " "heads and the pinned llama.cpp runtime supports the architecture"))]
_PrimeDiskOption = Annotated[bool, typer.Option("--prime-disk/--no-prime-disk", help="Auto-attach a persistent cache disk on legacy Prime pods only.")]
_MaxNumSeqsOption = Annotated[int | None, typer.Option("--max-num-seqs", help=("vLLM concurrent sequences; omitted, every provider serves the " "same portable default instead of its image's"))]
_MaxModelLenOption = Annotated[int | None, typer.Option("--max-model-len", help=("vLLM served context length; omitted, vLLM serves the model's own " "maximum and refuses to start when that KV cache does not fit"))]
_TrustRemoteCodeOption = Annotated[bool | None, typer.Option(help="vLLM TRUST_REMOTE_CODE (allow model custom code from Hugging Face)")]
_ReasoningParserOption = Annotated[str | None, typer.Option(help="vLLM reasoning parser (e.g. qwen3, deepseek_r1, granite)")]
_ToolCallParserOption = Annotated[str | None, typer.Option(help="vLLM tool call parser (e.g. hermes, qwen3_xml, llama3_json)")]
_ChatTemplateOption = Annotated[str | None, typer.Option(help=("vLLM default chat template kwargs JSON " "(e.g. '{\"enable_thinking\": false}' or '{\"thinking\": true}')"))]


@app.command()
def deploy(
    vast_offer_id: str | None = typer.Option(None, help="Exact Vast offer to rent."),
    vast_disk_gb: int = typer.Option(100, min=1, help="Vast disk allocation in GB."),
    max_hourly_cost: float | None = typer.Option(None, min=0.001, help="Maximum Prime or Vast hourly total including root disk; required for Vast."),
    idle_shutdown: str | None = typer.Option(None, help="Delete a Vast rental or Prime pod after this long without requests (e.g. 1h, 30m, off). Defaults to the Settings value."),
    vision: VisionMode = typer.Option(VisionMode.AUTO, help="Image input: auto, on, or off"),
    projector_repo: str | None = typer.Option(None, help="llama.cpp projector HF repository override"),
    projector_revision: str | None = typer.Option(None, help="llama.cpp projector HF revision override"),
    projector_file: str | None = typer.Option(None, help="Exact llama.cpp projector filename"),
    image_limit: int = typer.Option(1, min=1, help="vLLM images per prompt"),
    mm_processor_kwargs: str | None = typer.Option(None, help="vLLM image processor kwargs JSON"),
    provider: _ComputeProviderOption = ComputeProvider.MODAL,
    backend: _BackendOption = BackendType.LLAMACPP,
    do_warmup: bool = typer.Option(False, help="Verify readiness after deploy"),
    preset: str | None = typer.Option(None, help="llama.cpp preset name (Modal only)"),
    repo_id: str | None = typer.Option(None, help="llama.cpp Hugging Face GGUF repo ID"),
    quant: str | None = typer.Option(None, help="llama.cpp GGUF quantization"),
    revision: str | None = typer.Option(None, help="llama.cpp HF revision (Modal only)"),
    server_args: str | None = typer.Option(None, help="Additional llama-server arguments"),
    n_gpu_layers: int | None = typer.Option(None, help="llama.cpp GPU layers (default: auto)"),
    dspark: bool = typer.Option(False, "--dspark", help="Attach a DSpark draft to a Modal llama.cpp deployment"),
    dspark_repo: str | None = typer.Option(None, help="Hugging Face DSpark draft repository override"),
    dspark_file: str | None = typer.Option(None, help="Exact DSpark draft GGUF filename"),
    mtp: _MtpOption = True,
    model_name: str | None = typer.Option(None, help="vLLM MODEL_NAME"),
    model_revision: str | None = typer.Option(None, help="vLLM MODEL_REVISION"),
    served_model_name: str | None = typer.Option(None, help="vLLM SERVED_MODEL_NAME"),
    fast_boot: bool | None = typer.Option(None, help="vLLM FAST_BOOT"),
    n_gpu: int | None = typer.Option(None, help="vLLM N_GPU"),
    gpu_type: str | None = typer.Option(None, help="Prime GPU type filter"),
    gpu_count: int | None = typer.Option(None, min=1, help="Prime GPU count filter"),
    prime_offer_id: str | None = typer.Option(None, help="Exact Prime availability offer ID"),
    spot: bool = typer.Option(False, "--spot", help="Use interruptible Prime GPU sandboxes."),
    prime_volume: str | None = typer.Option(None, help="Existing private Prime sandbox volume for model caching."),
    prime_region: str | None = typer.Option(None, help="Legacy Prime pod region or country filter"),
    prime_disk_id: str | None = typer.Option(None, help="Existing disk ID for a legacy Prime pod"),
    prime_disk: _PrimeDiskOption = True,
    keep_failed_pod: bool = typer.Option(False, help="Retain failed Prime compute for inspection. Billing may continue."),
    allow_insecure_http: bool = typer.Option(False, help="Use direct HTTP on legacy Prime pods only."),
    max_num_seqs: _MaxNumSeqsOption = None,
    max_model_len: _MaxModelLenOption = None,
    trust_remote_code: _TrustRemoteCodeOption = None,
    reasoning_parser: _ReasoningParserOption = None,
    tool_call_parser: _ToolCallParserOption = None,
    default_chat_template_kwargs: _ChatTemplateOption = None,
    instance_name: str | None = typer.Option(None, help="Instance name (auto-generated from model when omitted)"),
    app_name: str | None = typer.Option(None, help="Explicit deployment name override"),
    server_url: str | None = typer.Option(None, help="Deployed web URL"),
    timeout: int = typer.Option(1800, help="Warmup timeout seconds"),
    tail_logs: bool = typer.Option(True, help="Tail logs during warmup"),
    debug_logs: bool = typer.Option(False, "--debug-logs/--summary-logs", help="Show raw backend logs instead of the concise progress view"),
) -> None:
    """Deploy a server to Modal, Prime Intellect, or Vast.ai."""
    compute_provider = ComputeProvider(provider)
    if compute_provider == ComputeProvider.VAST and (not vast_offer_id or max_hourly_cost is None):
        raise typer.BadParameter("Vast requires --vast-offer-id and --max-hourly-cost.")
    idle_shutdown_seconds = _parse_idle_shutdown(idle_shutdown)
    orch, username = _preflight(compute_provider)
    _print_banner()

    bt = BackendType(backend)
    if compute_provider == ComputeProvider.PRIME and bt == BackendType.LLAMACPP and not repo_id:
        typer.echo("Error: Prime llama.cpp requires --repo-id.", err=True)
        raise typer.Exit(code=2)
    config, resolved_instance, resolved_app_name = _build_cli_deployment_config(
        provider=compute_provider,
        backend=bt,
        do_deploy=True,
        vision=vision,
        projector_repo=projector_repo,
        projector_revision=projector_revision,
        projector_file=projector_file,
        image_limit=image_limit,
        mm_processor_kwargs=mm_processor_kwargs,
        preset=preset,
        repo_id=repo_id,
        quant=quant,
        revision=revision,
        server_args=server_args,
        n_gpu_layers=n_gpu_layers,
        mtp=mtp,
        dspark=dspark,
        dspark_repo=dspark_repo,
        dspark_file=dspark_file,
        model_name=model_name,
        model_revision=model_revision,
        served_model_name=served_model_name,
        fast_boot=fast_boot,
        n_gpu=n_gpu,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        trust_remote_code=trust_remote_code,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        reasoning_parser=reasoning_parser,
        tool_call_parser=tool_call_parser,
        default_chat_template_kwargs=default_chat_template_kwargs,
        instance_name=instance_name,
        app_name=app_name,
        idle_shutdown_seconds=idle_shutdown_seconds,
        prime_offer_id=prime_offer_id,
        spot=spot, prime_volume=prime_volume,
        prime_region=prime_region,
        prime_disk_id=prime_disk_id,
        prime_disk=prime_disk,
        keep_failed_pod=keep_failed_pod,
        allow_insecure_http=allow_insecure_http,
        vast_offer_id=vast_offer_id,
        vast_disk_gb=vast_disk_gb,
        max_hourly_cost=max_hourly_cost,
    )
    typer.echo(
        f"Deploy target: backend={bt.value} provider={compute_provider.value} "
        f"instance={resolved_instance} app={resolved_app_name}"
    )

    # Refuse before preflight spends anything, with the same sentence the TUI shows.
    reason = refuse_deployment(config)
    if reason:
        typer.secho(reason, fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    _deploy_and_maybe_warmup(
        orch,
        username=username,
        backend=bt,
        config=config,
        server_url=server_url,
        do_warmup=do_warmup,
        timeout=timeout,
        tail_logs=tail_logs,
        debug_logs=debug_logs,
    )
    raise typer.Exit(code=0)


@app.command()
def warmup(
    provider: _ComputeProviderOption = ComputeProvider.MODAL,
    backend: _BackendOption = BackendType.LLAMACPP,
    image_test: bool = typer.Option(False, help="Explicitly verify an image request"),
    server_url: _ProbeUrlOption = None,
    served_model_name: _ProbeModelOption = None,
    function_slug: _ProbeFunctionSlugOption = None,
    timeout: int = typer.Option(1800, help="Seconds to wait"),
    tail_logs: bool = typer.Option(True, help="Tail logs during warmup"),
    debug_logs: bool = typer.Option(False, "--debug-logs/--summary-logs", help="Show raw backend logs instead of the concise progress view"),
    instance_name: _TargetInstanceOption = None,
    app_name: _TargetAppOption = None,
) -> None:
    """Cold start the container by probing the server."""
    compute_provider = ComputeProvider(provider)
    orch, username = _preflight(compute_provider)
    _print_banner()
    bt = BackendType(backend)
    target = _resolve_manage_target(bt, compute_provider, app_name, instance_name)
    url = _resolve_probe_url(target, compute_provider, username, server_url, function_slug)
    probe_options = _probe_provider_options(compute_provider, target)
    if image_test:
        # Probing an endpoint whose image support was never resolved would
        # record a verification against an identity that does not exist, so
        # only a deployment that already enabled images can be tested.
        state = target.vision
        if state is None or not state.enabled or not state.fingerprint:
            typer.echo(
                "Error: --image-test needs a deployment with image input enabled. "
                "Redeploy with --vision auto or --vision on first.",
                err=True,
            )
            raise typer.Exit(code=2)
        probe_options["vision"] = state
    warmup_events = orch.warmup(
        bt, url, timeout, tail_logs,
        app_name=target.name,
        served_model_name=served_model_name or target.served_model_name,
        **probe_options,
    )
    summarizer = None if debug_logs else DeployLogSummarizer(bt)
    for event in warmup_events:
        _print_event(event, summarizer=summarizer)
        if (
            image_test
            and isinstance(event, OperationCompleteEvent)
            and event.success
            and event.operation == OperationType.WARMUP
        ):
            # Verification is what unlocks image input for clients, so publish
            # the updated capability instead of waiting for the next deploy.
            _sync_opencode_cli(
                target_app_name=target.name,
                target_url=url,
                current_rows=_load_visible_launchpad_rows(compute_provider),
                prune_providers=(compute_provider,),
                username=username,
            )
        _raise_on_failed_completion(event)


@app.command("up")
def up_command(
    target: str = typer.Argument(..., help="Hugging Face repo ID, built-in preset, or launchpad.toml model alias."),
    alias: str | None = typer.Option(None, "--alias", "-a", help="Local gateway model alias (defaults to repo slug)."),
    engine: str | None = typer.Option(None, "--engine", "-e", help="Serving engine: auto, llamacpp, or vllm."),
    quant: str | None = typer.Option(None, "--quant", "-q", help="GGUF quantization (e.g. Q4_K_M, UD-Q4_K_XL)."),
    revision: str | None = typer.Option(None, "--revision", help="Optional Hugging Face commit/branch revision."),
    ctx: int | None = typer.Option(None, "--ctx", min=1024, help="Served context length in tokens (default: 65536)."),
    concurrency: int | None = typer.Option(None, "--concurrency", min=1, help="Target concurrent request slots (default: 4)."),
    vision: VisionMode | None = typer.Option(None, "--vision", help="Image input: auto, on, or off."),
    provider: str | None = typer.Option(None, "--provider", "-p", help="Provider preference: any, local, ssh://host, vast, prime, modal (comma-separated), or prime-inference alone."),
    gpu: str | None = typer.Option(None, "--gpu", help="Optional GPU type filter (e.g. H100, RTX_4090, A100)."),
    gpu_count: int | None = typer.Option(None, "--gpu-count", min=1, help="Optional GPU count filter."),
    spot: bool | None = typer.Option(None, "--spot", help="Use interruptible GPU sandboxes with --provider prime."),
    prime_volume: str | None = typer.Option(None, help="Existing private Prime sandbox volume for model caching."),
    gpu_ids: str | None = typer.Option(None, "--gpu-ids", help="Comma-separated GPU device indices for local/BYO-SSH hosts (e.g. 0,1)."),
    fallback: str | None = typer.Option(None, "--fallback", help="Comma-separated fallback aliases if this route fails or hits max-spend."),
    max_hourly: float | None = typer.Option(None, "--max-hourly", min=0.01, help="Maximum hourly compute rate (USD)."),
    max_spend: float | None = typer.Option(None, "--max-spend", min=0.05, help="Auto-stop at the compute budget (USD). Prime sandbox lifetime uses estimated rates."),
    idle_shutdown: str | None = typer.Option(None, "--idle", help="Idle shutdown window (e.g. 45m, 1h, off)."),
    runtime_image: str | None = typer.Option(None, "--runtime-image", help="Custom container image or :latest tag for day-0 models."),
    strict_arch: bool = typer.Option(False, "--strict-arch", help="Refuse GGUF architectures outside the bundled manifest."),
    manifest: str | None = typer.Option(None, "--manifest", "-f", help="Load a trusted project manifest. May use environment credentials."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Inspect model and rank live placements without deploying."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
    no_proxy: bool = typer.Option(False, "--no-proxy", help="Do not start the local gateway daemon automatically."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output."),
    debug_logs: bool = typer.Option(False, "--debug-logs", help="Show raw provider logs instead of summarized progress."),
) -> None:
    """Plan, deploy, verify, and attach ANY Hugging Face model to the local gateway."""
    from pathlib import Path

    run_up_command(
        target,
        alias=alias,
        engine=engine,
        quant=quant,
        revision=revision,
        context_tokens=ctx,
        concurrency=concurrency,
        vision=vision,
        provider=provider,
        gpu_type=gpu,
        gpu_count=gpu_count,
        gpu_ids=gpu_ids,
        spot=spot, prime_volume=prime_volume,
        fallback=fallback,
        max_hourly_usd=max_hourly,
        max_spend_usd=max_spend,
        idle_shutdown=idle_shutdown,
        runtime_image=runtime_image,
        strict_arch=strict_arch,
        manifest_path=Path(manifest) if manifest else None,
        dry_run=dry_run,
        yes=yes,
        no_proxy=no_proxy,
        as_json=as_json,
        debug_logs=debug_logs,
    )


@app.command("run", context_settings={"allow_interspersed_args": False})
def run_command(
    target: str = typer.Argument(..., help="Active alias, launchpad.toml profile, or Hugging Face repo ID."),
    command: list[str] = typer.Argument(..., help="Command to execute with OPENAI_* & ANTHROPIC_* pointed at the model."),
    alias: str | None = typer.Option(None, "--alias", "-a", help="Optional gateway alias when provisioning a new model."),
    engine: str | None = typer.Option(None, "--engine", "-e", help="Serving engine: auto, llamacpp, or vllm."),
    quant: str | None = typer.Option(None, "--quant", "-q", help="Optional GGUF quantization."),
    provider: str | None = typer.Option(None, "--provider", "-p", help="Provider preference (local, ssh://host, vast, prime, modal)."),
    spot: bool | None = typer.Option(None, "--spot", help="Use interruptible GPU sandboxes with --provider prime."),
    prime_volume: str | None = typer.Option(None, help="Existing private Prime sandbox volume for model caching."),
    max_hourly: float | None = typer.Option(None, "--max-hourly", min=0.01, help="Maximum hourly rate (USD)."),
    max_spend: float | None = typer.Option(None, "--max-spend", min=0.05, help="Compute budget (USD). Prime sandbox lifetime uses estimated rates."),
    keep: bool = typer.Option(False, "--keep", help="Leave a newly provisioned model running after the command exits."),
    delete_disk: bool = typer.Option(False, "--delete-disk", help="Delete managed cache disks attached to this legacy Prime pod."),
    manifest: str | None = typer.Option(None, "--manifest", "-f", help="Load a trusted project manifest. May use environment credentials."),
) -> None:
    """Run a command against a model (reusing active or ephemeral deploy with guaranteed teardown)."""
    from pathlib import Path

    run_exec_command(
        target,
        command,
        alias=alias,
        engine=engine,
        quant=quant,
        provider=provider,
        spot=spot, prime_volume=prime_volume,
        max_hourly_usd=max_hourly,
        max_spend_usd=max_spend,
        keep=keep,
        delete_disk=delete_disk,
        manifest_path=Path(manifest) if manifest else None,
    )


@app.command("smoke")
def smoke_command(
    model: str | None = typer.Argument(None, help="Gateway alias or model ID (defaults to sole active endpoint)."),
    server_url: str | None = typer.Option(None, "--server-url", help="Override gateway or endpoint URL."),
    api_key: str | None = typer.Option(None, "--api-key", help="Bearer API key when using --server-url."),
    timeout: int = typer.Option(60, min=5, help="Per-check timeout in seconds."),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON results."),
) -> None:
    """Verify chat streaming, Anthropic translation, count_tokens, Responses API, and tool calling."""
    run_smoke_command(model, server_url=server_url, api_key=api_key, timeout=timeout, as_json=as_json)


@app.command("compare")
def compare_command(
    models: list[str] = typer.Argument(..., help="Two or more active gateway aliases to compare side by side."),
    prompt: str = typer.Option("Write a Python function to check if a string is a palindrome and explain its complexity.", "--prompt", "-p", help="Shared prompt sent to every model."),
    system: str | None = typer.Option(None, "--system", "-s", help="Optional shared system prompt."),
    max_tokens: int = typer.Option(256, min=1, help="Max completion tokens per model."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON results."),
) -> None:
    """Compare two or more active gateway models side by side on speed, $/1M, and output."""
    if len(models) < 2:
        typer.echo("Error: pass at least two model aliases to compare.", err=True)
        raise typer.Exit(code=2)
    run_compare_command(models, prompt=prompt, system=system, max_tokens=max_tokens, as_json=as_json)


@app.command("down")
def down_command(
    alias: str = typer.Argument(..., help="Gateway model alias or app name to stop."),
    delete_disk: bool = typer.Option(False, "--delete-disk", help="Delete managed cache disks attached to this legacy Prime pod."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
) -> None:
    """Stop a deployment by alias, report session spend, and optionally delete storage."""
    run_down_command(alias, delete_disk=delete_disk, yes=yes)


@app.command("discover")
def discover_command(
    limit: int = typer.Option(10, min=1, max=50, help="Number of ranked open-weight models to display."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Browse top open-weight models ranked by the Artificial Analysis Intelligence Index."""
    run_discover_command(limit=limit, as_json=as_json)


@app.command("connect")
def connect_command(
    client: str | None = typer.Argument(None, help="Client to configure: claude-code, opencode, codex, aider, cursor, cline, env."),
    model: str | None = typer.Option(None, "--model", "-m", help="Default model alias to bind."),
    apply: bool = typer.Option(False, "--apply", help="Write the permanent local gateway configuration into the client's config file."),
) -> None:
    """Connect Claude Code, OpenCode, Codex, Cursor, Cline, or Aider once to the local gateway."""
    run_connect_command(client, model=model, apply=apply)


@app.command("env")
def env_command(
    model: str | None = typer.Option(None, "--model", "-m", help="Optional default model alias to export."),
    fish: bool = typer.Option(False, "--fish", help="Emit fish shell `set -gx` syntax instead of POSIX `export`."),
) -> None:
    """Print shell exports (`eval \"$(launchpad env)\"`) pointing SDKs at the local gateway."""
    run_env_command(model=model, fish=fish)


@app.command("chat")
def chat_command(
    model: str | None = typer.Argument(None, help="Gateway alias or model ID (defaults to sole active endpoint)."),
    prompt: str | None = typer.Option(None, "--prompt", "-p", help="Send one prompt and exit instead of starting an interactive REPL."),
    system: str | None = typer.Option(None, "--system", "-s", help="Optional system prompt."),
    image: str | None = typer.Option(None, "--image", help="Attach a local image file to the first message."),
    server_url: str | None = typer.Option(None, "--server-url", help="Override endpoint URL instead of using the local gateway."),
    api_key: str | None = typer.Option(None, "--api-key", help="Bearer API key when using --server-url."),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream tokens as they arrive."),
    show_thinking: bool = typer.Option(False, "--show-thinking", help="Display model reasoning_content blocks."),
    max_tokens: int | None = typer.Option(None, "--max-tokens", min=1, help="Cap response tokens."),
) -> None:
    """Chat with or smoke-test any served model directly from your terminal."""
    from pathlib import Path

    run_chat_command(
        model,
        prompt=prompt,
        system=system,
        image=Path(image) if image else None,
        server_url=server_url,
        api_key=api_key,
        stream=stream,
        show_thinking=show_thinking,
        max_tokens=max_tokens,
    )


@app.command("ps")
def ps_command(
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON status."),
) -> None:
    """Show active endpoints registered on the local gateway with live tok/s and spend."""
    proxy_status(as_json=as_json)


@app.command("list")
def list_apps(
    provider: _ComputeProviderOption = ComputeProvider.MODAL,
) -> None:
    """List launchpad deployments for a compute provider."""
    compute_provider = ComputeProvider(provider)
    orch, username = _preflight(compute_provider)
    _print_banner()
    visible_rows: list[EndpointInfo] | None = None
    list_events = (
        orch.list_deployments()
        if compute_provider == ComputeProvider.MODAL
        else orch.list_deployments(compute_provider)
    )
    for event in list_events:
        if (
            isinstance(event, OperationCompleteEvent)
            and event.success
            and isinstance(event.data, list)
        ):
            visible_rows = merge_connections([row for row in event.data if isinstance(row, EndpointInfo)])
        _print_event(event)
        _raise_on_failed_completion(event)
    if visible_rows is not None:
        _sync_opencode_cli(current_rows=visible_rows, username=username, prune_providers=(compute_provider,))


@app.command()
def status(
    target_alias: str | None = typer.Argument(None, help="Optional gateway alias to check readiness for (any provider)."),
    provider: _ComputeProviderOption = ComputeProvider.MODAL,
    backend: _BackendOption = BackendType.LLAMACPP,
    server_url: _ProbeUrlOption = None,
    served_model_name: _ProbeModelOption = None,
    function_slug: _ProbeFunctionSlugOption = None,
    timeout: int = typer.Option(60, help="Timeout seconds"),
    instance_name: _TargetInstanceOption = None,
    app_name: _TargetAppOption = None,
) -> None:
    """Check endpoint readiness."""
    if target_alias and not server_url:
        resolved = resolve_gateway_target(target_alias)
        if resolved is None:
            typer.echo(f"Error: no active gateway route matches {target_alias!r}. Run `launchpad ps`.", err=True)
            raise typer.Exit(code=1)
        route, base_url, api_key, model_id, _via_gw = resolved
        bt = BackendType.VLLM if route.backend == "vllm" else BackendType.LLAMACPP
        orch = Orchestrator()
        for event in orch.check_status(
            bt,
            base_url,
            timeout,
            served_model_name=served_model_name or model_id,
            api_key=api_key,
        ):
            _print_event(event)
            if isinstance(event, OperationCompleteEvent) and not event.success:
                raise typer.Exit(code=1)
        return

    compute_provider = ComputeProvider(provider)
    orch, username = _preflight(compute_provider)
    _print_banner()
    bt = BackendType(backend)
    target = _resolve_manage_target(bt, compute_provider, app_name, instance_name)
    url = _resolve_probe_url(target, compute_provider, username, server_url, function_slug)
    status_events = orch.check_status(
        bt, url, timeout,
        served_model_name=served_model_name or target.served_model_name,
        **_probe_provider_options(compute_provider, target),
    )
    for event in status_events:
        _print_event(event)
        if isinstance(event, OperationCompleteEvent) and not event.success:
            raise typer.Exit(code=1)


def _run_cli_benchmark(
    *,
    provider: ComputeProvider,
    backend: BackendType,
    server_url: str | None,
    model: str | None,
    function_slug: str | None,
    instance_name: str | None,
    app_name: str | None,
    concurrency: str,
    request_count: int | None,
    input_tokens: int,
    output_tokens: int,
    tokenizer: str,
    request_timeout_seconds: int,
    output_dir: str | None,
    api_key: str | None = None,
    hourly_cost_usd: float | None = None,
) -> None:
    try:
        parsed_concurrency = parse_concurrency_values(concurrency)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from None

    if server_url and model:
        orch = Orchestrator()
        config = benchmark_config_from_endpoint(
            None,
            backend=backend,
            app_name=app_name or instance_name or "endpoint",
            instance_name=instance_name,
            server_url=server_url,
            model_name=model,
            concurrency=parsed_concurrency,
            request_count=request_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokenizer=tokenizer,
            request_timeout_seconds=request_timeout_seconds,
            output_dir=output_dir,
            provider=provider,
            api_key=api_key,
        )
        if hourly_cost_usd is not None:
            config.hourly_cost_usd = hourly_cost_usd
    else:
        orch, username = _preflight(provider)
        _print_banner()
        target = _resolve_manage_target(backend, provider, app_name, instance_name)
        url = _resolve_probe_url(target, provider, username, server_url, function_slug)
        config = benchmark_config_from_endpoint(
            target,
            backend=backend,
            username=username,
            app_name=target.name,
            instance_name=target.instance_name,
            server_url=url,
            model_name=model or target.served_model_name,
            concurrency=parsed_concurrency,
            request_count=request_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokenizer=tokenizer,
            request_timeout_seconds=request_timeout_seconds,
            output_dir=output_dir,
            provider=provider,
            api_key=api_key or target.endpoint_api_key,
        )
        if hourly_cost_usd is not None:
            config.hourly_cost_usd = hourly_cost_usd

    for event in orch.benchmark(config):
        _print_event(event)
        _raise_on_failed_completion(event)


@app.command()
@app.command("bench")
def benchmark(
    target_alias: str | None = typer.Argument(None, help="Optional gateway alias to benchmark (resolves URL, key, and hourly cost automatically)."),
    provider: _ComputeProviderOption = ComputeProvider.MODAL,
    backend: _BackendOption = BackendType.LLAMACPP,
    server_url: _ProbeUrlOption = None,
    model: str | None = typer.Option(None, "--model", help="Served model name to benchmark"),
    function_slug: str | None = typer.Option(None, help="Modal function slug suffix used in endpoint URL fallback"),
    instance_name: _TargetInstanceOption = None,
    app_name: _TargetAppOption = None,
    concurrency: str = typer.Option("1,2,4,8", help="Comma or space separated concurrency sweep values"),
    request_count: int | None = typer.Option(None, min=1, help="Requests per concurrency run"),
    input_tokens: int = typer.Option(550, min=1, help="Approximate input prompt token count"),
    output_tokens: int = typer.Option(128, min=1, help="Maximum completion tokens per request"),
    tokenizer: str = typer.Option("gpt2", help="Tokenizer label stored in benchmark metadata"),
    request_timeout_seconds: int = typer.Option(300, min=1, help="Per-request timeout in seconds"),
    output_dir: str | None = typer.Option(None, help="Benchmark run output directory"),
    api_key: str | None = typer.Option(None, "--api-key", help="Bearer API key for direct --server-url benchmarks"),
    hourly_cost_usd: float | None = typer.Option(None, "--hourly-cost", help="Hourly GPU cost (USD) for $/1M token reporting"),
    aiperf_arg: Annotated[list[str] | None, typer.Option("--aiperf-arg", hidden=True)] = None,
) -> None:
    """Run the built-in concurrent streaming benchmark against an endpoint."""
    del aiperf_arg
    resolved_provider = ComputeProvider(provider)
    resolved_backend = BackendType(backend)
    resolved_url = server_url
    resolved_model = model
    resolved_key = api_key
    resolved_hourly = hourly_cost_usd
    resolved_instance = instance_name
    resolved_app = app_name

    if target_alias and not resolved_url:
        resolved = resolve_gateway_target(target_alias)
        if resolved is None:
            typer.echo(f"Error: no active gateway route matches {target_alias!r}. Run `launchpad ps`.", err=True)
            raise typer.Exit(code=1)
        route, gw_url, gw_key, gw_model, _via_gw = resolved
        resolved_url = gw_url
        resolved_model = resolved_model or gw_model
        resolved_key = resolved_key or gw_key
        resolved_hourly = resolved_hourly if resolved_hourly is not None else route.hourly_cost_usd
        resolved_instance = resolved_instance or route.alias
        resolved_app = resolved_app or route.app_name or route.alias
        resolved_backend = BackendType.VLLM if route.backend == "vllm" else BackendType.LLAMACPP
        try:
            resolved_provider = ComputeProvider(route.provider)
        except ValueError:
            resolved_provider = ComputeProvider.MODAL

    _run_cli_benchmark(
        provider=resolved_provider,
        backend=resolved_backend,
        server_url=resolved_url,
        model=resolved_model,
        function_slug=function_slug,
        instance_name=resolved_instance,
        app_name=resolved_app,
        concurrency=concurrency,
        request_count=request_count,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tokenizer=tokenizer,
        request_timeout_seconds=request_timeout_seconds,
        output_dir=output_dir,
        api_key=resolved_key,
        hourly_cost_usd=resolved_hourly,
    )


@app.command()
def logs(
    target_alias: str | None = typer.Argument(None, help="Optional gateway alias to show logs for (local, SSH, Vast, Prime, or Modal)."),
    provider: _ComputeProviderOption = ComputeProvider.MODAL,
    backend: _BackendOption = BackendType.LLAMACPP,
    follow: bool = typer.Option(True, help="Follow log stream"),
    tail: int = typer.Option(80, min=1, help="Number of recent lines for local/SSH deployments."),
    instance_name: _TargetInstanceOption = None,
    app_name: _TargetAppOption = None,
) -> None:
    """Show logs for a deployed backend."""
    if target_alias:
        resolved = resolve_gateway_target(target_alias)
        if resolved is None:
            typer.echo(f"Error: no active gateway route matches {target_alias!r}. Run `launchpad ps`.", err=True)
            raise typer.Exit(code=1)
        route, _url, _key, _model, _via_gw = resolved
        if route.provider == "local":
            from ..providers.local_host import logs_local_deployment

            text = logs_local_deployment(route.alias, tail=tail)
            typer.echo(text or "(no local logs available yet)")
            return
        if route.provider == "ssh":
            from ..providers.ssh_host import logs_ssh_host_deployment

            text = logs_ssh_host_deployment(route.alias, tail=tail)
            typer.echo(text or "(no SSH container logs available)")
            return
        if route.provider == "prime-inference":
            from ..core.prime_inference import PrimeInference

            typer.echo(json.dumps(PrimeInference().get(route.resource_id), indent=2))
            return
        if route.provider == "external":
            typer.echo(f"'{route.alias}' is an external upstream ({route.upstream_url}); logs are managed by that server.")
            return
        compute_provider = ComputeProvider(route.provider)
        bt = BackendType.VLLM if route.backend == "vllm" else BackendType.LLAMACPP
        orch, _ = _preflight(compute_provider)
        log_events = (
            orch.tail_logs(bt, follow, app_name=route.app_name or route.alias)
            if compute_provider == ComputeProvider.MODAL
            else orch.tail_logs(
                bt,
                follow,
                app_name=route.app_name or route.alias,
                provider=compute_provider,
                app_id=route.resource_id or None,
            )
        )
        for event in log_events:
            _print_event(event)
            _raise_on_failed_completion(event)
        return

    compute_provider = ComputeProvider(provider)
    orch, _ = _preflight(compute_provider)
    _print_banner()
    bt = BackendType(backend)
    target = _resolve_manage_target(bt, compute_provider, app_name, instance_name)
    log_events = (
        orch.tail_logs(bt, follow, app_name=target.name)
        if compute_provider == ComputeProvider.MODAL
        else orch.tail_logs(bt, follow, app_name=target.name, provider=compute_provider, app_id=target.app_id)
    )
    for event in log_events:
        _print_event(event)
        _raise_on_failed_completion(event)


@app.command()
def stop(
    provider: _ComputeProviderOption = ComputeProvider.MODAL,
    backend: _BackendOption = BackendType.LLAMACPP,
    yes: bool = typer.Option(False, "--yes", help="Skip confirmation"),
    instance_name: _TargetInstanceOption = None,
    app_name: _TargetAppOption = None,
) -> None:
    """Stop a deployed backend app. Storage consequences differ by provider."""
    from ..core.storage_resources import format_stop_preview

    compute_provider = ComputeProvider(provider)
    orch, username = _preflight(compute_provider)
    _print_banner()
    bt = BackendType(backend)
    target = _resolve_manage_target(bt, compute_provider, app_name, instance_name)
    target_app_name = target.name
    if not yes:
        typer.echo(format_stop_preview(compute_provider, target_app_name, target.app_id))
        confirmed = typer.confirm("Proceed?")
        if not confirmed:
            typer.echo("Aborted.")
            raise typer.Exit(code=1)
    stop_succeeded = False
    stop_events = (
        orch.stop_app(bt, app_name=target_app_name)
        if compute_provider == ComputeProvider.MODAL
        else orch.stop_app(bt, app_name=target_app_name, provider=compute_provider, app_id=target.app_id)
    )
    for event in stop_events:
        if isinstance(event, OperationCompleteEvent) and event.operation == OperationType.STOP:
            stop_succeeded = event.success
        _print_event(event)
        _raise_on_failed_completion(event)
    if stop_succeeded:
        remove_connection(target_app_name)
        _sync_opencode_cli(
            current_rows=_load_visible_launchpad_rows(compute_provider),
            remove_app_names=[target_app_name],
            prune_providers=(compute_provider,),
            username=username,
        )


def _redeploy_or_explain(
    orch: Orchestrator,
    *,
    username: str,
    backend: BackendType,
    config: DeploymentConfig,
    redeploy: bool,
    server_url: str | None,
    do_warmup: bool,
    timeout: int,
    tail_logs: bool,
    skip_message: str,
) -> None:
    """Redeploy the switched config, or explain why nothing was deployed."""
    if redeploy:
        config.do_deploy = True
        _deploy_and_maybe_warmup(
            orch,
            username=username,
            backend=backend,
            config=config,
            server_url=server_url,
            do_warmup=do_warmup,
            timeout=timeout,
            tail_logs=tail_logs,
        )
    else:
        typer.echo(skip_message)
    raise typer.Exit(code=0)


def _redeploy_modal_llamacpp(
    orch: Orchestrator,
    *,
    username: str,
    backend: BackendType,
    config: DeploymentConfig,
    instance_name: str,
    app_name: str,
    provider: ComputeProvider,
    server_url: str | None,
    do_warmup: bool,
    timeout: int,
    tail_logs: bool,
) -> None:
    """Redeploy a switched llama.cpp app on Modal, then warm it and sync OpenCode."""

    bt = backend
    resolved_instance = instance_name
    resolved_app_name = app_name
    compute_provider = provider
    deploy_config = config
    deploy_config.do_deploy = True
    deploy_config.function_slug = random_function_slug()
    deploy_config.instance_name = resolved_instance
    settings = ConfigStore().load()
    deploy_config.app_name = resolved_app_name
    env = ModalBackend.build_full_env(settings, deploy_config)
    code = ModalBackend.run_blocking(ModalBackend.build_deploy_command(bt, app_name=resolved_app_name), env=env)
    if code != 0:
        raise typer.Exit(code=code)
    final_sync_url = server_url or ModalBackend.default_server_url(
        username,
        app_name=resolved_app_name,
        function_slug=deploy_config.function_slug,
    )
    warmup_succeeded = False
    if do_warmup:
        for event in orch.warmup(
            bt,
            final_sync_url,
            timeout,
            tail_logs,
            app_name=resolved_app_name,
            served_model_name=config.served_model_name,
            vision=config.vision,
        ):
            if (
                isinstance(event, OperationCompleteEvent)
                and event.success
                and event.operation == OperationType.WARMUP
            ):
                warmup_succeeded = True
                if isinstance(event.data, dict):
                    maybe_url = event.data.get("url")
                    if isinstance(maybe_url, str) and maybe_url.strip():
                        final_sync_url = maybe_url.strip()
            _print_event(event)
            _raise_on_failed_completion(event)
    if (do_warmup and warmup_succeeded) or not do_warmup:
        # This path does not go through _deploy_and_maybe_warmup, so it has to
        # persist the connection itself. Syncing OpenCode alone left the local
        # cache describing the model the switch just replaced, which is what
        # status/benchmark/logs hydrate from.
        save_connection(
            config,
            EndpointInfo(
                name=resolved_app_name,
                backend=bt,
                instance_name=resolved_instance,
                provider=compute_provider,
                web_url=final_sync_url,
                endpoint_api_key=config.endpoint_api_key,
            ),
        )
        _sync_opencode_cli(
            target_app_name=resolved_app_name,
            target_url=final_sync_url,
            target_config=config,
            current_rows=_load_visible_launchpad_rows(compute_provider),
            prune_providers=(compute_provider,),
            username=username,
        )


@app.command()
def switch(
    vision: VisionMode = typer.Option(VisionMode.AUTO, help="Image input: auto, on, or off"),
    projector_repo: str | None = typer.Option(None, help="llama.cpp projector HF repository override"),
    projector_revision: str | None = typer.Option(None, help="llama.cpp projector HF revision override"),
    projector_file: str | None = typer.Option(None, help="Exact llama.cpp projector filename"),
    image_limit: int = typer.Option(1, min=1, help="vLLM images per prompt"),
    mm_processor_kwargs: str | None = typer.Option(None, help="vLLM image processor kwargs JSON"),
    provider: _ComputeProviderOption = ComputeProvider.MODAL,
    backend: _BackendOption = BackendType.LLAMACPP,
    preset: str | None = typer.Option(None, help="Preset name"),
    repo_id: str | None = typer.Option(None, help="HF repo id"),
    quant: str | None = typer.Option(None, help="Quant pattern"),
    revision: str | None = typer.Option(None, help="HF revision"),
    mtp: _MtpOption = True,
    model_name: str | None = typer.Option(None, help="vLLM MODEL_NAME"),
    model_revision: str | None = typer.Option(None, help="vLLM MODEL_REVISION"),
    served_model_name: str | None = typer.Option(None, help="vLLM SERVED_MODEL_NAME"),
    fast_boot: bool | None = typer.Option(None, help="vLLM FAST_BOOT"),
    n_gpu: int | None = typer.Option(None, help="vLLM N_GPU"),
    gpu_type: str | None = typer.Option(None, help="Prime GPU type filter"),
    gpu_count: int | None = typer.Option(None, min=1, help="Prime GPU count filter"),
    prime_offer_id: str | None = typer.Option(None, help="Exact Prime availability offer ID"),
    spot: bool = typer.Option(False, "--spot", help="Use interruptible Prime GPU sandboxes."),
    prime_volume: str | None = typer.Option(None, help="Existing private Prime sandbox volume for model caching."),
    prime_region: str | None = typer.Option(None, help="Legacy Prime pod region or country filter"),
    prime_disk_id: str | None = typer.Option(None, help="Existing disk ID for a legacy Prime pod"),
    prime_disk: _PrimeDiskOption = True,
    keep_failed_pod: bool = typer.Option(False, help="Retain failed Prime compute for inspection. Billing may continue."),
    allow_insecure_http: bool = typer.Option(False, help="Use direct HTTP on legacy Prime pods only."),
    max_num_seqs: _MaxNumSeqsOption = None,
    max_model_len: _MaxModelLenOption = None,
    trust_remote_code: _TrustRemoteCodeOption = None,
    reasoning_parser: _ReasoningParserOption = None,
    tool_call_parser: _ToolCallParserOption = None,
    default_chat_template_kwargs: _ChatTemplateOption = None,
    instance_name: str | None = typer.Option(None, help="Instance name (auto-generated from model when omitted)"),
    app_name: str | None = typer.Option(None, help="Explicit deployment name override"),
    preload: bool = typer.Option(True, help="Preload weights"),
    redeploy: bool = typer.Option(True, help="Redeploy after switching"),
    do_warmup: bool = typer.Option(True, help="Verify readiness after redeploy"),
    server_url: str | None = typer.Option(None, help="Deployed web URL"),
    timeout: int = typer.Option(1800, help="Warmup timeout"),
    tail_logs: bool = typer.Option(True, help="Tail logs during warmup"),
) -> None:
    """Switch model and optionally redeploy."""
    compute_provider = ComputeProvider(provider)
    if compute_provider == ComputeProvider.VAST:
        raise typer.BadParameter("Vast model switching is not supported. Stop the old rental and deploy a new selected offer.")
    orch, username = _preflight(compute_provider)
    _print_banner()
    bt = BackendType(backend)

    config, resolved_instance, resolved_app_name = _build_cli_deployment_config(
        provider=compute_provider,
        backend=bt,
        do_deploy=False,  # first run just switches model
        preload=preload,
        vision=vision,
        projector_repo=projector_repo,
        projector_revision=projector_revision,
        projector_file=projector_file,
        image_limit=image_limit,
        mm_processor_kwargs=mm_processor_kwargs,
        preset=preset,
        repo_id=repo_id,
        quant=quant,
        revision=revision,
        mtp=mtp,
        model_name=model_name,
        model_revision=model_revision,
        served_model_name=served_model_name,
        fast_boot=fast_boot,
        n_gpu=n_gpu,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        trust_remote_code=trust_remote_code,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        reasoning_parser=reasoning_parser,
        tool_call_parser=tool_call_parser,
        default_chat_template_kwargs=default_chat_template_kwargs,
        instance_name=instance_name,
        app_name=app_name,
        prime_offer_id=prime_offer_id,
        spot=spot, prime_volume=prime_volume,
        prime_region=prime_region,
        prime_disk_id=prime_disk_id,
        prime_disk=prime_disk,
        keep_failed_pod=keep_failed_pod,
        allow_insecure_http=allow_insecure_http,
    )

    if compute_provider == ComputeProvider.PRIME:
        if bt == BackendType.LLAMACPP and not repo_id:
            typer.echo("Prime llama.cpp requires --repo-id.", err=True)
            raise typer.Exit(code=2)
        skip_message = "No deploy performed. Prime model changes require --redeploy."
    elif bt == BackendType.VLLM:
        if preload:
            typer.echo("Note: --preload is only used by llama.cpp and is ignored for vLLM.")
        skip_message = "No deploy performed. Use --redeploy to apply vLLM model changes."
    elif not preset and not repo_id:
        typer.echo("Provide --preset or --repo-id to switch.", err=True)
        raise typer.Exit(code=1)
    else:
        skip_message = ""

    if skip_message or (not preload and redeploy):
        _redeploy_or_explain(
            orch,
            username=username,
            backend=bt,
            config=config,
            redeploy=redeploy,
            server_url=server_url,
            do_warmup=do_warmup,
            timeout=timeout,
            tail_logs=tail_logs,
            skip_message=skip_message,
        )

    # Run model switch (no deploy). When --no-preload and --no-redeploy are both
    # passed, persist the updated Modal config directly without triggering
    # serve/smoke/preload intent rejection.
    switch_events = (
        orch.deploy(config)
        if preload
        else orch.deploy_modal_only(config)
    )
    for event in switch_events:
        _print_event(event)
        _raise_on_failed_completion(event)

    if redeploy:
        _redeploy_modal_llamacpp(
            orch,
            username=username,
            backend=bt,
            config=config,
            instance_name=resolved_instance,
            app_name=resolved_app_name,
            provider=compute_provider,
            server_url=server_url,
            do_warmup=do_warmup,
            timeout=timeout,
            tail_logs=tail_logs,
        )

    raise typer.Exit(code=0)


@opencode_app.command("sync")
def opencode_sync(
    provider: ComputeProvider | None = typer.Option(None, help="Limit to modal, prime, or vast. Default: every connected compute provider."),
    backend: BackendType | None = typer.Option(None, help="Backend: llamacpp or vllm"),
    instance_name: str | None = typer.Option(None, help="Target instance name"),
    app_name: str | None = typer.Option(None, help="Target deployment name"),
    dry_run: bool = typer.Option(False, help="Print the intended sync changes without writing files"),
) -> None:
    """Sync Launchpad-managed deployments into OpenCode config."""
    compute_provider = ComputeProvider(provider) if provider else None
    if compute_provider is not None:
        _, username = _preflight(compute_provider)
    else:
        try:
            username = ModalBackend.get_username() or ""
        except Exception:
            username = ""
    _print_banner()

    current_rows, listed_providers, fallback_notes = _load_rows_for_opencode_sync(
        compute_provider,
        persist_backfill=not dry_run,
    )
    for note in fallback_notes:
        typer.echo(note)
    target_app_name = (app_name or "").strip() or None
    if target_app_name is None and instance_name:
        if not backend:
            typer.echo("Specify --backend when using --instance-name.", err=True)
            raise typer.Exit(code=1)
        backend_type = BackendType(backend)
        wanted_instance = instance_name.strip()
        if compute_provider is not None:
            target_app_name = _resolve_manage_app_name(backend_type, None, wanted_instance, compute_provider)
        else:
            matches = [
                row
                for row in (current_rows or [])
                if row.backend == backend_type
                and (row.instance_name or "").strip() == wanted_instance
            ]
            if len(matches) == 1:
                target_app_name = matches[0].name
            elif len(matches) > 1:
                typer.echo("Multiple matching instances found. Specify --provider or --app-name.", err=True)
                raise typer.Exit(code=1)
            else:
                typer.echo(f"OpenCode sync target instance '{wanted_instance}' was not found.", err=True)
                raise typer.Exit(code=1)

    if target_app_name:
        if current_rows is None:
            typer.echo("Could not load deployments to resolve the requested sync target.", err=True)
            raise typer.Exit(code=1)
        if not any((row.name or "").strip() == target_app_name for row in current_rows):
            typer.echo(f"OpenCode sync target '{target_app_name}' was not found.", err=True)
            raise typer.Exit(code=1)
    elif current_rows is None:
        typer.echo(
            "Could not load deployments for OpenCode sync. Check provider auth (`modal setup`, `llm-launchpad prime-auth login`) and retry.",
            err=True,
        )
        raise typer.Exit(code=1)

    _sync_opencode_cli(
        target_app_name=target_app_name,
        current_rows=current_rows,
        # An empty tuple is meaningful here: cached rows are useful for
        # upserting connections, but they are not evidence that a provider's
        # live deployment list was successfully queried. Passing ``None``
        # would make sync_opencode_config infer a prune scope from those
        # cached rows and could remove valid entries while the provider is
        # temporarily unavailable.
        prune_providers=listed_providers,
        username=username,
        dry_run=dry_run,
        fail_on_error=True,
    )


def main() -> None:
    """Console script entrypoint."""
    setup_logging()
    if len(sys.argv) == 1:
        sys.argv.append("tui")
    # One line per session so the log says which run a later failure belongs
    # to, and so an empty file means "nothing failed" rather than "logging is
    # broken". Only the subcommand is recorded: the rest of argv can carry
    # things worth not writing down.
    log_debug(f"llm-launchpad starting: {sys.argv[1]}")
    app()


if __name__ == "__main__":
    main()

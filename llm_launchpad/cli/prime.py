"""Prime persistent-disk commands.

A Prime cache disk deliberately outlives the pod it was attached to, so the
next deploy of the same model skips re-downloading the weights. Stopping a
deployment therefore halves the spend rather than ending it, and until now
nothing in the product could see or remove what was left: ``delete_disk``
existed on the backend, and no command reached it.
"""

from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from ..core.prime_backend import PrimeBackend

prime_auth_app = typer.Typer(help="Manage Prime Intellect credentials.")
prime_disks_app = typer.Typer(help="Inspect and remove persistent Prime cache disks.")
prime_inference_app = typer.Typer(help="Manage dedicated Prime inference endpoints.")


@prime_inference_app.command("catalog")
def inference_catalog() -> None:
    """List models available for dedicated on-demand inference."""
    from ..core.prime_inference import PrimeInference

    try:
        typer.echo(json.dumps(PrimeInference().catalog(), indent=2))
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc


@prime_inference_app.command("list")
def inference_list() -> None:
    """List dedicated deployments and their current states."""
    from ..core.prime_inference import PrimeInference

    try:
        typer.echo(json.dumps(PrimeInference().deployments(), indent=2))
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc


@prime_inference_app.command("scale")
def inference_scale(
    deployment_id: str,
    replicas: int = typer.Argument(..., min=1, max=32),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Request a replica count change. More replicas reserve additional GPUs."""
    from ..core.prime_inference import PrimeInference

    if not yes:
        typer.confirm(f"Set {deployment_id} to {replicas} replicas? GPU charges may increase.", abort=True)
    try:
        typer.echo(json.dumps(PrimeInference().scale(deployment_id, replicas), indent=2))
    except (RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@prime_inference_app.command("delete")
def inference_delete(deployment_id: str, yes: bool = typer.Option(False, "--yes", "-y")) -> None:
    """Stop a dedicated endpoint by ID, including endpoints without a local alias."""
    from ..core.prime_inference import PrimeInference
    from ..gateway.store import GatewayStore

    if not yes:
        typer.confirm(f"Delete Prime inference deployment {deployment_id}?", abort=True)
    try:
        PrimeInference().delete(deployment_id)
    except (RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    store = GatewayStore()
    for route in store.list_routes():
        if route.provider == "prime-inference" and route.resource_id == deployment_id:
            store.mark_stopped(route.alias)
    typer.echo(f"Deleted {deployment_id}.")


@prime_auth_app.command("login")
def prime_login(
    key_stdin: bool = typer.Option(False, "--key-stdin", help="Read the key from standard input."),
) -> None:
    """Store a Prime API key in ~/.prime/config.json; prompt with hidden input by default."""
    from ..core.prime_auth import normalize_prime_api_key, save_prime_api_key

    key = sys.stdin.read() if key_stdin else typer.prompt("Prime API key", hide_input=True)
    try:
        path = save_prime_api_key(normalize_prime_api_key(key))
    except (ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Prime API key stored at {path}.")
    if os.getenv("PRIME_API_KEY", "").strip():
        typer.echo("PRIME_API_KEY takes precedence over the stored key.")


@prime_auth_app.command("status")
def prime_status(
    local: bool = typer.Option(False, "--local", help="Show credential presence without contacting Prime."),
) -> None:
    """Show whether a Prime API key is configured, verifying it unless --local is given."""
    from ..core.prime_auth import get_prime_auth_status, load_prime_config

    status = get_prime_auth_status()
    if not status.authenticated:
        typer.echo("No Prime API key configured. Run llm-launchpad prime-auth login.", err=True)
        raise typer.Exit(code=1)
    if local:
        source = "PRIME_API_KEY" if os.getenv("PRIME_API_KEY", "").strip() else "stored"
        typer.echo(f"Prime API key configured ({source}); not verified.")
        return
    from ..core.prime_backend import PrimeBackend

    try:
        ok, message = PrimeBackend(config=load_prime_config()).preflight()
    except Exception as exc:
        typer.echo(f"Error: Prime verification failed: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if not ok:
        typer.echo(f"Error: Prime verification failed: {message or 'unknown error'}", err=True)
        raise typer.Exit(code=1)
    typer.echo("Prime API key verified.")


@prime_auth_app.command("logout")
def prime_logout() -> None:
    """Remove the stored Prime API key; environment keys and other config stay intact."""
    from ..core.prime_auth import clear_prime_api_key, get_prime_auth_status

    try:
        removed = clear_prime_api_key()
    except (ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo("Removed stored Prime API key." if removed else "No stored Prime API key to remove.")
    if get_prime_auth_status().authenticated:
        typer.echo("A key remains configured via PRIME_API_KEY.")


def _backend() -> PrimeBackend:
    from ..core.prime_backend import PrimeBackend

    return PrimeBackend()


@prime_disks_app.command("list")
def list_disks() -> None:
    """Show every persistent disk on the Prime account that is still billing."""
    from ..core.prime_disks import list_retained_prime_disks

    try:
        disks = list_retained_prime_disks(_backend())
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if not disks:
        typer.echo("No Prime disks; nothing is billing.")
        return
    typer.echo(f"{len(disks)} Prime disk(s) billing:")
    for disk in disks:
        typer.echo(f"  {disk.describe()}")
    typer.echo("")
    typer.echo("Remove one with: llm-launchpad prime-disks delete <id>")


@prime_disks_app.command("delete")
def delete_disk(
    disk_id: str = typer.Argument(..., help="Disk id from 'prime-disks list'."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Permanently terminate one Prime disk and its cached model weights."""
    from ..core.prime_disks import delete_retained_prime_disk, list_retained_prime_disks

    backend = _backend()
    try:
        match = next((disk for disk in list_retained_prime_disks(backend) if disk.id == disk_id), None)
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if match is None:
        typer.echo(f"Error: no Prime disk {disk_id} on this account.", err=True)
        raise typer.Exit(code=1)
    # Deleting a disk destroys the cached weights on it, and the next deploy
    # pays the download again. Name what is being removed before doing it.
    if not yes:
        typer.echo(f"This permanently deletes {match.describe()} and its cached weights.")
        if not typer.confirm("Delete it?", default=False):
            typer.echo("Left alone.")
            raise typer.Exit(code=1)
    try:
        typer.echo(delete_retained_prime_disk(backend, disk_id))
    except (RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

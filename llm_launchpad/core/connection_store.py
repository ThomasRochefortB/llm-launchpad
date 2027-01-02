"""Local metadata for provider endpoints that cannot be reconstructed remotely."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from ..protocol.enums import BackendType, ComputeProvider
from ..protocol.models import DeploymentConfig, EndpointInfo
from .vision import vision_from_dict, vision_to_dict
from .config import SETTINGS_DIR
from .coerce import positive_int
from .diagnostics import log_exception
from .json_store import load_json_entries, write_json_atomic
from .opencode import build_openai_connection_payload
from .tool_call_probe import TOOL_CALLING_FAILED, TOOL_CALLING_PASSED
from .llamacpp_planner import runtime_attestation_from_dict, runtime_attestation_to_dict
from .reasoning_profiles import (
    discover_reasoning_capabilities,
    reasoning_capabilities_from_dict,
    reasoning_capabilities_to_dict,
)


CONNECTIONS_PATH = SETTINGS_DIR / "deployment_connection_summaries.json"
STORAGE_SNAPSHOT_PATH = SETTINGS_DIR / "storage_snapshot.json"


def _endpoint_root(url: str) -> str:
    return url.strip().rstrip("/").removesuffix("/v1").rstrip("/")


def _connections_path(path: Path | None) -> Path:
    """Resolve the store path at call time.

    A ``= CONNECTIONS_PATH`` default is bound at import, so redirecting the
    module attribute -- which is how the test suite keeps itself out of the
    user's real ~/.llm_launchpad -- never reached these callers.
    """
    return CONNECTIONS_PATH if path is None else path


def _storage_path(path: Path | None) -> Path:
    """Resolve the storage snapshot path at call time, for the same reason."""
    return STORAGE_SNAPSHOT_PATH if path is None else path


def load_connection_entries(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load valid connection entries, returning an empty mapping on corruption."""
    return load_json_entries(_connections_path(path))


def _write(entries: dict[str, dict[str, Any]], path: Path) -> None:
    write_json_atomic(path, {"entries": entries}, indent=2)


def save_connection(
    config: DeploymentConfig,
    endpoint: EndpointInfo,
    path: Path | None = None,
) -> None:
    """Persist endpoint URL/model/credential metadata for a deployment."""
    path = _connections_path(path)
    app_name = (endpoint.name or config.app_name or "").strip()
    server_url = (endpoint.web_url or "").strip()
    if not app_name or not server_url:
        return
    payload = build_openai_connection_payload(config, server_url)
    entries = load_connection_entries(path)
    entries[app_name] = {
        "provider": config.provider.value,
        "backend": config.backend.value,
        "resource_id": endpoint.app_id,
        "instance_name": config.instance_name or endpoint.instance_name or "",
        "base_url": payload["base_url"],
        "model_id": payload["model_id"],
        "display_name": payload["display_name"],
        "model_name": config.model_name or endpoint.model_name or "",
        "repo_id": config.repo_id or endpoint.repo_id or "",
        "quant": config.quant or endpoint.quant or "",
        "max_context_tokens": payload.get("context_limit"),
        "max_output_tokens": payload.get("output_limit"),
        "reasoning": payload.get("reasoning"),
        "vision": payload.get("vision"),
        "vision_mode": config.vision_mode.value,
        "image_limit": config.image_limit,
        "mm_processor_kwargs": config.mm_processor_kwargs,
        "projector_repo": config.projector_repo,
        "projector_revision": config.projector_revision,
        "projector_file": config.projector_file,
        "runtime_attestation": runtime_attestation_to_dict(config.runtime_attestation),
        "tool_calling": payload.get("tool_calling"),
        "api_key": config.endpoint_api_key or endpoint.endpoint_api_key or "",
        "gpu_type": config.gpu_type or "",
        "gpu_count": config.gpu_count or 1,
        "price_per_hour_usd": (
            config.price_per_hour_usd
            if config.price_per_hour_usd is not None
            else endpoint.hourly_cost_usd
        ),
        "cached_at_epoch": time.time(),
    }
    _write(entries, path)
    _sync_gateway_route(app_name, entries[app_name], path.parent / "gateway.db")


def merge_connections(
    rows: list[EndpointInfo],
    path: Path | None = None,
    storage_path: Path | None = None,
    *,
    persist_backfill: bool = True,
) -> list[EndpointInfo]:
    """Hydrate provider rows with locally persisted endpoint metadata."""
    entries = _load_connections_with_backfill(path, storage_path, persist_backfill)
    for row in rows:
        cached = entries.get((row.name or "").strip())
        if not cached:
            continue
        cached_url = _endpoint_root(str(cached.get("base_url") or ""))
        cached_resource = str(cached.get("resource_id") or "")
        # Only a genuine contradiction means this record describes a different
        # deployment. An identifier missing on either side is unknown, not
        # mismatched -- records saved before the provider reported a resource id
        # would otherwise never hand back their verification.
        resource_conflict = bool(row.app_id and cached_resource and row.app_id != cached_resource)
        row_url = _endpoint_root(row.web_url or "")
        url_conflict = bool(row_url and cached_url and row_url != cached_url)
        if resource_conflict or url_conflict:
            continue
        cached_provider = _cached_provider(cached)
        # A missing Vast URL means its local SSH tunnel is disconnected. A
        # cached listener address cannot establish that the tunnel is alive.
        if row.provider != ComputeProvider.VAST and cached_provider != ComputeProvider.VAST:
            row.web_url = row.web_url or cached_url
        _hydrate_connection(row, cached, cached_provider)
    return rows


def rows_from_connection_cache(
    path: Path | None = None,
    storage_path: Path | None = None,
    *,
    persist_backfill: bool = True,
) -> list[EndpointInfo]:
    """Build endpoint rows from locally persisted connection metadata."""
    entries = _load_connections_with_backfill(path, storage_path, persist_backfill)
    rows: list[EndpointInfo] = []
    for app_name, entry in entries.items():
        base_url = _endpoint_root(str(entry.get("base_url") or ""))
        if not base_url:
            continue
        row = EndpointInfo(name=app_name, web_url=base_url)
        _hydrate_connection(row, entry, _cached_provider(entry))
        rows.append(row)
    return rows


def _load_connections_with_backfill(
    path: Path | None, storage_path: Path | None, persist: bool,
) -> dict[str, dict[str, Any]]:
    path = _connections_path(path)
    entries = load_connection_entries(path)
    _backfill_legacy_reasoning(entries, path=path, storage_path=_storage_path(storage_path), persist=persist)
    return entries


def _cached_provider(entry: dict[str, Any]) -> ComputeProvider | None:
    try:
        return ComputeProvider(str(entry.get("provider") or ""))
    except ValueError:
        return None


def _hydrate_connection(
    row: EndpointInfo, entry: dict[str, Any], provider: ComputeProvider | None,
) -> None:
    row.vision = row.vision or vision_from_dict(entry.get("vision"))
    row.served_model_name = row.served_model_name or str(entry.get("model_id") or "") or None
    row.display_name = row.display_name or str(entry.get("display_name") or "") or None
    row.model_name = row.model_name or str(entry.get("model_name") or "") or None
    row.repo_id = row.repo_id or str(entry.get("repo_id") or "") or None
    row.quant = row.quant or str(entry.get("quant") or "") or None
    row.endpoint_api_key = row.endpoint_api_key or str(entry.get("api_key") or "") or None
    row.app_id = row.app_id or str(entry.get("resource_id") or "")
    row.instance_name = row.instance_name or str(entry.get("instance_name") or "") or None
    row.max_context_tokens = row.max_context_tokens or positive_int(entry.get("max_context_tokens"))
    row.max_output_tokens = row.max_output_tokens or positive_int(entry.get("max_output_tokens"))
    row.reasoning = row.reasoning or reasoning_capabilities_from_dict(entry.get("reasoning"))
    row.runtime_attestation = row.runtime_attestation or runtime_attestation_from_dict(entry.get("runtime_attestation"))
    row.tool_calling = row.tool_calling or _tool_calling(entry)
    if row.hourly_cost_usd is None:
        row.hourly_cost_usd = _cached_price(entry)
    if provider is not None:
        row.provider = provider
    try:
        row.backend = BackendType(str(entry.get("backend") or ""))
    except ValueError:
        pass


def _tool_calling(entry: dict[str, Any]) -> str | None:
    value = entry.get("tool_calling")
    return value if value in (TOOL_CALLING_PASSED, TOOL_CALLING_FAILED) else None


def _cached_price(entry: dict[str, Any]) -> float | None:
    """Read a persisted hourly quote without ever treating absence as free."""
    try:
        from .coerce import optional_float as _optional_float

        rate = _optional_float(entry.get("price_per_hour_usd"))
    except Exception:
        return None
    if rate is None or rate < 0:
        return None
    return rate


def _backfill_legacy_reasoning(
    entries: dict[str, dict[str, Any]],
    *,
    path: Path,
    storage_path: Path,
    persist: bool,
) -> None:
    """Repair pre-capability connection rows from the cached model inventory.

    Older Launchpad versions saved only the served model label. The storage
    snapshot still records the selected Hugging Face repository and revision,
    which lets us re-run the same source inspection without a model allowlist.
    Failures are intentionally non-fatal so an unavailable Hub never prevents
    deployment listing or OpenCode sync.
    """
    storage_rows = _load_storage_model_rows(storage_path)
    if not storage_rows:
        return

    changed = False
    for entry in entries.values():
        if reasoning_capabilities_from_dict(entry.get("reasoning")) is not None:
            continue
        backend = _backend_from_entry(entry)
        if backend is None:
            continue
        selected = _resolve_storage_model(entry, backend, storage_rows)
        if selected is None:
            continue
        repo_id = str(selected.get("model_id") or "").strip()
        revision = str(selected.get("revision") or "").strip() or None
        if revision and (
            str(entry.get("reasoning_checked_repo") or "").strip() == repo_id
            and str(entry.get("reasoning_checked_revision") or "").strip()
            == revision
        ):
            continue
        try:
            capabilities = discover_reasoning_capabilities(backend, repo_id, revision)
        except Exception:
            continue
        if capabilities is None:
            if revision:
                entry["reasoning_checked_repo"] = repo_id
                entry["reasoning_checked_revision"] = revision
                changed = True
            continue

        if backend == BackendType.LLAMACPP:
            entry["repo_id"] = repo_id
        else:
            entry["model_name"] = repo_id
        selected_quant = str(selected.get("quant") or "").strip()
        if selected_quant and not str(entry.get("quant") or "").strip():
            entry["quant"] = selected_quant
        entry["reasoning"] = reasoning_capabilities_to_dict(capabilities)
        entry["reasoning_checked_repo"] = repo_id
        entry["reasoning_checked_revision"] = capabilities.model_revision
        changed = True

    if changed and persist:
        _write(entries, path)


def _load_storage_model_rows(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    snapshot = payload.get("snapshot") if isinstance(payload, dict) else None
    if not isinstance(snapshot, dict):
        return []
    rows: list[dict[str, Any]] = []
    for key in ("llamacpp_models", "vllm_models"):
        value = snapshot.get(key)
        if not isinstance(value, list):
            continue
        rows.extend(row for row in value if isinstance(row, dict))
    return rows


def _backend_from_entry(entry: dict[str, Any]) -> BackendType | None:
    raw = str(entry.get("backend") or "").strip()
    try:
        return BackendType(raw)
    except ValueError:
        return None


def _resolve_storage_model(
    entry: dict[str, Any],
    backend: BackendType,
    storage_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in storage_rows
        if str(row.get("backend") or "").strip() == backend.value
        and "/" in str(row.get("model_id") or "")
    ]
    if not candidates:
        return None

    explicit_key = "repo_id" if backend == BackendType.LLAMACPP else "model_name"
    explicit_repo = str(entry.get(explicit_key) or "").strip()
    if explicit_repo:
        exact = [
            row
            for row in candidates
            if str(row.get("model_id") or "").strip() == explicit_repo
        ]
        return _unique_storage_revision(exact)

    served_model = str(entry.get("model_id") or "").strip()
    display_name = str(entry.get("display_name") or "").strip()
    display_base = display_name.rsplit(" (", 1)[0].strip()
    identities = {value for value in (served_model, display_base) if value}

    scored: list[tuple[int, dict[str, Any]]] = []
    for row in candidates:
        repo_id = str(row.get("model_id") or "").strip()
        repo_tail = repo_id.rsplit("/", 1)[-1]
        score = 0
        if repo_id in identities:
            score = 300
        elif repo_tail in identities:
            score = 200
        elif (
            backend == BackendType.LLAMACPP
            and any(identity.startswith(f"{repo_tail}-") for identity in identities)
        ):
            score = 100 + min(len(repo_tail), 99)
        if score:
            scored.append((score, row))
    if not scored:
        return None

    best_score = max(score for score, _row in scored)
    best = [row for score, row in scored if score == best_score]
    repo_ids = {str(row.get("model_id") or "").strip() for row in best}
    if len(repo_ids) != 1:
        return None
    return _unique_storage_revision(best)


def _unique_storage_revision(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    revisions = {str(row.get("revision") or "").strip() for row in rows}
    if len(revisions) > 1:
        return None
    return rows[0]


def remove_connection(app_name: str, path: Path | None = None) -> None:
    """Remove local metadata for a terminated deployment."""
    path = _connections_path(path)
    entries = load_connection_entries(path)
    if entries.pop(app_name, None) is not None:
        _write(entries, path)
    try:
        from ..gateway.store import GatewayStore

        GatewayStore(path.parent / "gateway.db").mark_stopped(app_name)
    except Exception:
        log_exception(f"Failed to mark gateway route stopped for {app_name!r}")


def _sync_gateway_route(app_name: str, entry: dict[str, Any], db_path: Path) -> None:
    """Mirror a saved deployment connection into the local gateway route table."""
    try:
        from ..gateway.store import GatewayRoute, GatewayStore, preserve_route_sync_fields

        base_url = str(entry.get("base_url") or "").strip()
        model_id = str(entry.get("model_id") or "").strip()
        if not base_url or not model_id:
            return
        alias = str(entry.get("instance_name") or "").strip() or app_name
        vision = entry.get("vision")
        verified_vision = bool(
            isinstance(vision, dict)
            and vision.get("enabled")
            and str(vision.get("verification") or "").lower() == "verified"
        )
        reasoning = entry.get("reasoning")
        reasoning_enabled = bool(isinstance(reasoning, dict) and reasoning.get("supported"))
        raw_hourly = entry.get("price_per_hour_usd")
        hourly = float(raw_hourly) if isinstance(raw_hourly, (int, float)) else None
        raw_ctx = entry.get("max_context_tokens")
        ctx = int(raw_ctx) if isinstance(raw_ctx, int) and raw_ctx > 0 else None
        raw_out = entry.get("max_output_tokens")
        out = int(raw_out) if isinstance(raw_out, int) and raw_out > 0 else None
        cached_at = entry.get("cached_at_epoch")
        reg_at = float(cached_at) if isinstance(cached_at, (int, float)) else 0.0
        store = GatewayStore(db_path)
        existing = store.get_route(alias)
        candidate = GatewayRoute(
            alias=alias,
            app_name=app_name,
            provider=str(entry.get("provider") or "modal"),
            backend=str(entry.get("backend") or "llamacpp"),
            resource_id=str(entry.get("resource_id") or ""),
            upstream_url=base_url,
            upstream_api_key=str(entry.get("api_key") or ""),
            model_id=model_id,
            display_name=str(entry.get("display_name") or model_id),
            context_limit=ctx,
            output_limit=out,
            hourly_cost_usd=hourly,
            verified_tools=str(entry.get("tool_calling") or "").lower() == "passed",
            verified_vision=verified_vision,
            reasoning_enabled=reasoning_enabled,
            registered_at=reg_at,
        )
        store.upsert_route(preserve_route_sync_fields(existing, candidate))
    except Exception:
        log_exception(f"Failed to sync gateway route for connection {app_name!r}")


def update_vision_verification(app_name: str, url: str, vision: Any, path: Path | None = None) -> None:
    """Update only image state for the endpoint actually tested."""
    path = _connections_path(path)
    entries = load_connection_entries(path)
    entry = entries.get(app_name)
    if entry is None or _endpoint_root(str(entry.get("base_url") or "")) != _endpoint_root(url):
        return
    entry["vision"] = vision_to_dict(vision)
    _write(entries, path)

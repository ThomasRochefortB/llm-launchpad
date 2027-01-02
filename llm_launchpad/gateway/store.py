"""SQLite route registry and real-time token/spend ledger for the local gateway."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import TYPE_CHECKING, Any

from . import config as gateway_config
from ..core.connection_store import load_connection_entries

if TYPE_CHECKING:
    from ..engines.spec import LaunchpadManifest

_SCHEMA = """
CREATE TABLE IF NOT EXISTS routes (
    alias TEXT PRIMARY KEY,
    app_name TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT 'modal',
    backend TEXT NOT NULL DEFAULT 'llamacpp',
    resource_id TEXT NOT NULL DEFAULT '',
    upstream_url TEXT NOT NULL,
    upstream_api_key TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    context_limit INTEGER,
    output_limit INTEGER,
    hourly_cost_usd REAL,
    one_time_cost_usd REAL NOT NULL DEFAULT 0.0,
    max_spend_usd REAL,
    idle_shutdown_seconds INTEGER,
    verified_tools INTEGER NOT NULL DEFAULT 0,
    verified_vision INTEGER NOT NULL DEFAULT 0,
    reasoning_enabled INTEGER NOT NULL DEFAULT 0,
    fallback_aliases TEXT NOT NULL DEFAULT '[]',
    registered_at REAL NOT NULL,
    last_request_at REAL,
    stopped_at REAL
);

CREATE TABLE IF NOT EXISTS aliases (
    alias TEXT PRIMARY KEY,
    target TEXT NOT NULL,
    fallback_aliases TEXT NOT NULL DEFAULT '[]',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS request_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alias TEXT NOT NULL,
    ts REAL NOT NULL,
    protocol TEXT NOT NULL,
    status INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    ttft_ms REAL,
    latency_ms REAL,
    tok_per_sec REAL,
    error TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_ledger_alias_ts ON request_ledger(alias, ts);
"""


@dataclass(frozen=True)
class GatewayRoute:
    """One active or historical upstream model registered behind a local alias."""

    alias: str
    upstream_url: str
    model_id: str
    app_name: str = ""
    provider: str = "modal"
    backend: str = "llamacpp"
    resource_id: str = ""
    upstream_api_key: str = ""
    display_name: str = ""
    context_limit: int | None = None
    output_limit: int | None = None
    hourly_cost_usd: float | None = None
    one_time_cost_usd: float = 0.0
    max_spend_usd: float | None = None
    idle_shutdown_seconds: int | None = None
    verified_tools: bool = False
    verified_vision: bool = False
    reasoning_enabled: bool = False
    fallback_aliases: tuple[str, ...] = ()
    registered_at: float = 0.0
    last_request_at: float | None = None
    stopped_at: float | None = None

    @property
    def active(self) -> bool:
        return self.stopped_at is None

    def elapsed_hours(self, now: float | None = None) -> float:
        end = self.stopped_at if self.stopped_at is not None else (now if now is not None else time.time())
        if self.registered_at <= 0:
            return 0.0
        return max(0.0, (end - self.registered_at) / 3600.0)

    def accrued_usd(self, now: float | None = None) -> float | None:
        if self.hourly_cost_usd is None and not self.one_time_cost_usd:
            return None
        compute = (self.hourly_cost_usd or 0.0) * self.elapsed_hours(now)
        return round(compute + (self.one_time_cost_usd or 0.0), 4)

    def remaining_budget_usd(self, now: float | None = None) -> float | None:
        if self.max_spend_usd is None:
            return None
        spent = self.accrued_usd(now) or 0.0
        return round(max(0.0, self.max_spend_usd - spent), 4)

    def budget_exceeded(self, now: float | None = None) -> bool:
        if self.max_spend_usd is None or self.max_spend_usd <= 0:
            return False
        spent = self.accrued_usd(now) or 0.0
        return spent >= self.max_spend_usd

    def to_public_dict(self, now: float | None = None) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("upstream_api_key", None)
        payload["active"] = self.active
        payload["elapsed_hours"] = round(self.elapsed_hours(now), 4)
        payload["accrued_usd"] = self.accrued_usd(now)
        payload["remaining_budget_usd"] = self.remaining_budget_usd(now)
        return payload


@dataclass(frozen=True)
class LogicalAlias:
    """Mutable pointer from a role name (e.g. 'coder') to a target alias + fallbacks."""

    alias: str
    target: str
    fallback_aliases: tuple[str, ...] = ()
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias": self.alias,
            "target": self.target,
            "fallback_aliases": list(self.fallback_aliases),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class RouteTelemetry:
    """Aggregated request, throughput, cache-hit, and cost efficiency metrics for one alias."""

    alias: str
    requests_total: int = 0
    requests_failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_hit_rate: float | None = None
    avg_ttft_ms: float | None = None
    avg_tok_per_sec: float | None = None
    accrued_usd: float | None = None
    effective_cost_per_million_tokens: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_str_tuple(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return tuple(str(x).strip() for x in parsed if str(x).strip())
        except ValueError:
            pass
    return ()


def preserve_route_sync_fields(
    existing: GatewayRoute | None,
    candidate: GatewayRoute,
) -> GatewayRoute:
    """Keep operator-managed fields when re-syncing a route from saved connections."""
    if existing is None:
        return candidate
    return replace(
        candidate,
        one_time_cost_usd=existing.one_time_cost_usd,
        max_spend_usd=existing.max_spend_usd,
        idle_shutdown_seconds=existing.idle_shutdown_seconds,
        fallback_aliases=existing.fallback_aliases,
        registered_at=(
            existing.registered_at if existing.registered_at > 0 else candidate.registered_at
        ),
        last_request_at=existing.last_request_at,
    )


def _route_from_row(row: sqlite3.Row) -> GatewayRoute:
    keys = set(row.keys())
    return GatewayRoute(
        alias=str(row["alias"]),
        app_name=str(row["app_name"] or ""),
        provider=str(row["provider"] or "modal"),
        backend=str(row["backend"] or "llamacpp"),
        resource_id=str(row["resource_id"] or ""),
        upstream_url=str(row["upstream_url"]),
        upstream_api_key=str(row["upstream_api_key"] or ""),
        model_id=str(row["model_id"]),
        display_name=str(row["display_name"] or ""),
        context_limit=int(row["context_limit"]) if row["context_limit"] is not None else None,
        output_limit=int(row["output_limit"]) if row["output_limit"] is not None else None,
        hourly_cost_usd=float(row["hourly_cost_usd"]) if row["hourly_cost_usd"] is not None else None,
        one_time_cost_usd=float(row["one_time_cost_usd"] or 0.0),
        max_spend_usd=float(row["max_spend_usd"]) if row["max_spend_usd"] is not None else None,
        idle_shutdown_seconds=int(row["idle_shutdown_seconds"]) if row["idle_shutdown_seconds"] is not None else None,
        verified_tools=bool(row["verified_tools"]),
        verified_vision=bool(row["verified_vision"]),
        reasoning_enabled=bool(row["reasoning_enabled"]),
        fallback_aliases=_decode_str_tuple(row["fallback_aliases"]) if "fallback_aliases" in keys else (),
        registered_at=float(row["registered_at"]),
        last_request_at=float(row["last_request_at"]) if row["last_request_at"] is not None else None,
        stopped_at=float(row["stopped_at"]) if row["stopped_at"] is not None else None,
    )


class GatewayStore:
    """Thread-safe SQLite store for gateway routes and per-request telemetry."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or gateway_config.GATEWAY_DB_PATH
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            self._migrate_schema(conn)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        route_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(routes)").fetchall()}
        if "fallback_aliases" not in route_cols:
            conn.execute("ALTER TABLE routes ADD COLUMN fallback_aliases TEXT NOT NULL DEFAULT '[]'")
        ledger_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(request_ledger)").fetchall()}
        if "cached_tokens" not in ledger_cols:
            conn.execute("ALTER TABLE request_ledger ADD COLUMN cached_tokens INTEGER NOT NULL DEFAULT 0")
        if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
            # Older databases cannot distinguish explicitly trusted manifests
            # from directory auto-discovery. Re-enable routes on trusted sync.
            conn.execute(
                "UPDATE routes SET upstream_api_key='', stopped_at=COALESCE(stopped_at, ?) "
                "WHERE provider='external' AND app_name='external:' || alias",
                (time.time(),),
            )
            conn.execute("PRAGMA user_version=1")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def upsert_route(self, route: GatewayRoute) -> GatewayRoute:
        now = route.registered_at if route.registered_at > 0 else time.time()
        clean_url = route.upstream_url.strip().rstrip("/")
        if clean_url.endswith("/v1"):
            clean_url = clean_url[:-3].rstrip("/")
        stored = GatewayRoute(
            alias=route.alias.strip(),
            app_name=route.app_name.strip(),
            provider=route.provider.strip() or "modal",
            backend=route.backend.strip() or "llamacpp",
            resource_id=route.resource_id.strip(),
            upstream_url=clean_url,
            upstream_api_key=route.upstream_api_key.strip(),
            model_id=route.model_id.strip(),
            display_name=(route.display_name or route.model_id).strip(),
            context_limit=route.context_limit,
            output_limit=route.output_limit,
            hourly_cost_usd=route.hourly_cost_usd,
            one_time_cost_usd=float(route.one_time_cost_usd or 0.0),
            max_spend_usd=route.max_spend_usd,
            idle_shutdown_seconds=route.idle_shutdown_seconds,
            verified_tools=route.verified_tools,
            verified_vision=route.verified_vision,
            reasoning_enabled=route.reasoning_enabled,
            fallback_aliases=tuple(a.strip() for a in route.fallback_aliases if a.strip()),
            registered_at=now,
            last_request_at=route.last_request_at,
            stopped_at=route.stopped_at,
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO routes (
                    alias, app_name, provider, backend, resource_id,
                    upstream_url, upstream_api_key, model_id, display_name,
                    context_limit, output_limit, hourly_cost_usd, one_time_cost_usd,
                    max_spend_usd, idle_shutdown_seconds,
                    verified_tools, verified_vision, reasoning_enabled,
                    fallback_aliases, registered_at, last_request_at, stopped_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alias) DO UPDATE SET
                    app_name=excluded.app_name,
                    provider=excluded.provider,
                    backend=excluded.backend,
                    resource_id=excluded.resource_id,
                    upstream_url=excluded.upstream_url,
                    upstream_api_key=excluded.upstream_api_key,
                    model_id=excluded.model_id,
                    display_name=excluded.display_name,
                    context_limit=excluded.context_limit,
                    output_limit=excluded.output_limit,
                    hourly_cost_usd=excluded.hourly_cost_usd,
                    one_time_cost_usd=excluded.one_time_cost_usd,
                    max_spend_usd=excluded.max_spend_usd,
                    idle_shutdown_seconds=excluded.idle_shutdown_seconds,
                    verified_tools=excluded.verified_tools,
                    verified_vision=excluded.verified_vision,
                    reasoning_enabled=excluded.reasoning_enabled,
                    fallback_aliases=excluded.fallback_aliases,
                    registered_at=excluded.registered_at,
                    stopped_at=excluded.stopped_at
                """,
                (
                    stored.alias,
                    stored.app_name,
                    stored.provider,
                    stored.backend,
                    stored.resource_id,
                    stored.upstream_url,
                    stored.upstream_api_key,
                    stored.model_id,
                    stored.display_name,
                    stored.context_limit,
                    stored.output_limit,
                    stored.hourly_cost_usd,
                    stored.one_time_cost_usd,
                    stored.max_spend_usd,
                    stored.idle_shutdown_seconds,
                    1 if stored.verified_tools else 0,
                    1 if stored.verified_vision else 0,
                    1 if stored.reasoning_enabled else 0,
                    json.dumps(list(stored.fallback_aliases)),
                    stored.registered_at,
                    stored.last_request_at,
                    stored.stopped_at,
                ),
            )
        return stored

    def mark_stopped(self, alias: str, *, stopped_at: float | None = None) -> bool:
        ts = stopped_at if stopped_at is not None else time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE routes SET stopped_at = ? WHERE alias = ? OR app_name = ?",
                (ts, alias.strip(), alias.strip()),
            )
            return cur.rowcount > 0

    def remove_route(self, alias: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM routes WHERE alias = ? OR app_name = ?",
                (alias.strip(), alias.strip()),
            )
            return cur.rowcount > 0

    def update_upstream_url(self, alias: str, new_url: str) -> bool:
        clean = new_url.strip().rstrip("/")
        if clean.endswith("/v1"):
            clean = clean[:-3].rstrip("/")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE routes SET upstream_url = ? WHERE alias = ?",
                (clean, alias.strip()),
            )
            return cur.rowcount > 0

    def get_route(self, alias: str) -> GatewayRoute | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM routes WHERE alias = ?", (alias.strip(),)).fetchone()
            return _route_from_row(row) if row is not None else None

    def list_routes(self, *, active_only: bool = True) -> list[GatewayRoute]:
        query = "SELECT * FROM routes WHERE stopped_at IS NULL ORDER BY registered_at DESC"
        if not active_only:
            query = "SELECT * FROM routes ORDER BY registered_at DESC"
        with self._lock, self._connect() as conn:
            rows = conn.execute(query).fetchall()
            return [_route_from_row(row) for row in rows]

    def set_alias(
        self,
        alias: str,
        target: str,
        *,
        fallback_aliases: Sequence[str] = (),
    ) -> LogicalAlias:
        clean_alias = alias.strip()
        clean_target = target.strip()
        if not clean_alias or not clean_target:
            raise ValueError("Both alias and target must be non-empty.")
        if clean_alias.casefold() == clean_target.casefold():
            raise ValueError(f"Alias {clean_alias!r} cannot point to itself.")
        fallbacks = tuple(f.strip() for f in fallback_aliases if f.strip() and f.strip().casefold() != clean_alias.casefold())
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO aliases (alias, target, fallback_aliases, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(alias) DO UPDATE SET
                    target=excluded.target,
                    fallback_aliases=excluded.fallback_aliases,
                    updated_at=excluded.updated_at
                """,
                (clean_alias, clean_target, json.dumps(list(fallbacks)), now),
            )
        return LogicalAlias(alias=clean_alias, target=clean_target, fallback_aliases=fallbacks, updated_at=now)

    def remove_alias(self, alias: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM aliases WHERE alias = ?", (alias.strip(),))
            return cur.rowcount > 0

    def get_alias(self, alias: str) -> LogicalAlias | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM aliases WHERE LOWER(alias) = LOWER(?)",
                (alias.strip(),),
            ).fetchone()
            if row is None:
                return None
            return LogicalAlias(
                alias=str(row["alias"]),
                target=str(row["target"]),
                fallback_aliases=_decode_str_tuple(row["fallback_aliases"]),
                updated_at=float(row["updated_at"]),
            )

    def list_aliases(self) -> list[LogicalAlias]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM aliases ORDER BY alias ASC").fetchall()
            return [
                LogicalAlias(
                    alias=str(row["alias"]),
                    target=str(row["target"]),
                    fallback_aliases=_decode_str_tuple(row["fallback_aliases"]),
                    updated_at=float(row["updated_at"]),
                )
                for row in rows
            ]

    def _match_direct_route(self, wanted: str, active: list[GatewayRoute]) -> GatewayRoute | None:
        if not wanted or wanted.casefold() in {"default", "auto"}:
            return active[0] if len(active) == 1 else None
        lowered = wanted.casefold()
        for route in active:
            if route.alias.casefold() == lowered:
                return route
        for route in active:
            if route.model_id.casefold() == lowered or route.app_name.casefold() == lowered:
                return route
        if "/" in wanted:
            suffix = wanted.rsplit("/", 1)[-1].casefold()
            for route in active:
                if route.alias.casefold() == suffix or route.model_id.casefold() == suffix:
                    return route
        return None

    def resolve_route_chain(self, requested_model: str | None) -> list[GatewayRoute]:
        """Resolve an incoming model name to an ordered primary + fallback route list.

        Follows logical aliases (with cycle protection) and expands fallback
        chains declared on either the alias or the resolved primary route.
        """
        active = self.list_routes(active_only=True)
        if not active:
            return []
        wanted = (requested_model or "").strip()
        if "/" in wanted:
            suffix = wanted.rsplit("/", 1)[-1]
            if self.get_alias(wanted) is None and self.get_alias(suffix) is not None:
                wanted = suffix

        alias_fallbacks: list[str] = []
        visited_aliases: set[str] = set()
        current = wanted
        while current:
            key = current.casefold()
            if key in visited_aliases:
                break
            visited_aliases.add(key)
            logical = self.get_alias(current)
            if logical is None:
                break
            alias_fallbacks.extend(logical.fallback_aliases)
            current = logical.target

        ordered: list[GatewayRoute] = []
        seen_route_aliases: set[str] = set()

        def _append_candidate(name: str) -> None:
            resolved = self._match_direct_route(name, active)
            if resolved is None:
                # One level of logical alias expansion for fallbacks
                fb_alias = self.get_alias(name)
                if fb_alias is not None:
                    resolved = self._match_direct_route(fb_alias.target, active)
            if resolved is not None and resolved.alias not in seen_route_aliases:
                seen_route_aliases.add(resolved.alias)
                ordered.append(resolved)

        primary = self._match_direct_route(current, active)
        if primary is not None:
            seen_route_aliases.add(primary.alias)
            ordered.append(primary)
            for fb in primary.fallback_aliases:
                _append_candidate(fb)
        for fb in alias_fallbacks:
            _append_candidate(fb)
        return ordered

    def resolve_route(self, requested_model: str | None) -> GatewayRoute | None:
        """Resolve an incoming OpenAI/Anthropic model name to an active route."""
        chain = self.resolve_route_chain(requested_model)
        return chain[0] if chain else None

    def record_request(
        self,
        *,
        alias: str,
        protocol: str,
        status: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        ttft_ms: float | None = None,
        latency_ms: float | None = None,
        tok_per_sec: float | None = None,
        error: str = "",
        ts: float | None = None,
    ) -> None:
        now = ts if ts is not None else time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_ledger (
                    alias, ts, protocol, status,
                    prompt_tokens, completion_tokens, cached_tokens,
                    ttft_ms, latency_ms, tok_per_sec, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alias,
                    now,
                    protocol,
                    int(status),
                    max(0, int(prompt_tokens)),
                    max(0, int(completion_tokens)),
                    max(0, int(cached_tokens)),
                    ttft_ms,
                    latency_ms,
                    tok_per_sec,
                    error[:500],
                ),
            )
            conn.execute(
                "UPDATE routes SET last_request_at = ? WHERE alias = ?",
                (now, alias),
            )

    def telemetry(self, alias: str, *, now: float | None = None) -> RouteTelemetry:
        route = self.get_route(alias)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status >= 400 OR error != '' THEN 1 ELSE 0 END) AS failed,
                    COALESCE(SUM(prompt_tokens), 0) AS p_tok,
                    COALESCE(SUM(completion_tokens), 0) AS c_tok,
                    COALESCE(SUM(cached_tokens), 0) AS cache_tok,
                    AVG(CASE WHEN ttft_ms IS NOT NULL THEN ttft_ms END) AS avg_ttft,
                    AVG(CASE WHEN tok_per_sec IS NOT NULL AND tok_per_sec > 0 THEN tok_per_sec END) AS avg_tps
                FROM request_ledger
                WHERE alias = ?
                """,
                (alias,),
            ).fetchone()
        total = int(row["total"] or 0) if row else 0
        failed = int(row["failed"] or 0) if row else 0
        prompt_tokens = int(row["p_tok"] or 0) if row else 0
        completion_tokens = int(row["c_tok"] or 0) if row else 0
        cached_tokens = int(row["cache_tok"] or 0) if row else 0
        cache_hit_rate = round(min(1.0, cached_tokens / prompt_tokens), 4) if prompt_tokens > 0 and cached_tokens > 0 else None
        avg_ttft = round(float(row["avg_ttft"]), 2) if row and row["avg_ttft"] is not None else None
        avg_tps = round(float(row["avg_tps"]), 2) if row and row["avg_tps"] is not None else None
        accrued = route.accrued_usd(now) if route is not None else None
        total_tokens = prompt_tokens + completion_tokens
        cost_1m: float | None = None
        if accrued is not None and accrued > 0 and total_tokens > 0:
            cost_1m = round((accrued / total_tokens) * 1_000_000.0, 4)
        return RouteTelemetry(
            alias=alias,
            requests_total=total,
            requests_failed=failed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            cache_hit_rate=cache_hit_rate,
            avg_ttft_ms=avg_ttft,
            avg_tok_per_sec=avg_tps,
            accrued_usd=accrued,
            effective_cost_per_million_tokens=cost_1m,
        )

    def sync_from_manifest(self, manifest: LaunchpadManifest) -> int:
        """Register external ``[upstreams.*]`` and ``[aliases]`` declared in launchpad.toml."""
        synced = 0
        for name, up in manifest.upstreams.items():
            resolved_key = up.api_key or (os.environ.get(up.api_key_env, "").strip() if up.api_key_env else "")
            candidate = preserve_route_sync_fields(
                self.get_route(name),
                GatewayRoute(
                    alias=name,
                    app_name=f"external:{name}",
                    provider="external",
                    backend="openai",
                    resource_id=name,
                    upstream_url=up.base_url,
                    upstream_api_key=resolved_key,
                    model_id=up.model,
                    display_name=up.display_name or up.model,
                    context_limit=up.context_limit,
                    hourly_cost_usd=0.0,
                    verified_tools=up.verified_tools,
                    verified_vision=up.verified_vision,
                    reasoning_enabled=up.reasoning_enabled,
                ),
            )
            self.upsert_route(candidate)
            synced += 1
        for alias_name, alias_cfg in manifest.aliases.items():
            if self.get_alias(alias_name) is None:
                self.set_alias(alias_name, alias_cfg.target, fallback_aliases=alias_cfg.fallback_aliases)
                synced += 1
        return synced

    def sync_from_connection_store(self, path: Path | None = None) -> int:
        """Import saved connection-store endpoints into the gateway registry."""
        entries = load_connection_entries(path)
        imported = 0
        existing = {route.alias: route for route in self.list_routes(active_only=False)}
        for app_name, entry in entries.items():
            base_url = str(entry.get("base_url") or "").strip()
            model_id = str(entry.get("model_id") or "").strip()
            if not base_url or not model_id:
                continue
            alias = str(entry.get("instance_name") or "").strip() or app_name
            if alias in existing and existing[alias].upstream_url == base_url.rstrip("/").removesuffix("/v1"):
                continue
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
            reg_at = float(cached_at) if isinstance(cached_at, (int, float)) else time.time()
            candidate = preserve_route_sync_fields(
                existing.get(alias),
                GatewayRoute(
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
                ),
            )
            existing[alias] = self.upsert_route(candidate)
            imported += 1
        return imported

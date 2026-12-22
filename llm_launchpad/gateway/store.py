"""SQLite route registry and real-time token/spend ledger for the local gateway."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from . import config as gateway_config
from ..core.connection_store import load_connection_entries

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
    registered_at REAL NOT NULL,
    last_request_at REAL,
    stopped_at REAL
);

CREATE TABLE IF NOT EXISTS request_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alias TEXT NOT NULL,
    ts REAL NOT NULL,
    protocol TEXT NOT NULL,
    status INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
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
class RouteTelemetry:
    """Aggregated request, throughput, and cost efficiency metrics for one alias."""

    alias: str
    requests_total: int = 0
    requests_failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    avg_ttft_ms: float | None = None
    avg_tok_per_sec: float | None = None
    accrued_usd: float | None = None
    effective_cost_per_million_tokens: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _route_from_row(row: sqlite3.Row) -> GatewayRoute:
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
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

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
                    registered_at, last_request_at, stopped_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def resolve_route(self, requested_model: str | None) -> GatewayRoute | None:
        """Resolve an incoming OpenAI/Anthropic model name to an active route."""
        active = self.list_routes(active_only=True)
        if not active:
            return None
        wanted = (requested_model or "").strip()
        if not wanted or wanted.casefold() in {"default", "auto"}:
            return active[0] if len(active) == 1 else None
        lowered = wanted.casefold()
        for route in active:
            if route.alias.casefold() == lowered:
                return route
        for route in active:
            if route.model_id.casefold() == lowered or route.app_name.casefold() == lowered:
                return route
        # Allow stripping provider prefix such as "llm-launchpad/coder".
        if "/" in wanted:
            suffix = wanted.rsplit("/", 1)[-1].casefold()
            for route in active:
                if route.alias.casefold() == suffix or route.model_id.casefold() == suffix:
                    return route
        return None

    def record_request(
        self,
        *,
        alias: str,
        protocol: str,
        status: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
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
                    prompt_tokens, completion_tokens,
                    ttft_ms, latency_ms, tok_per_sec, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alias,
                    now,
                    protocol,
                    int(status),
                    max(0, int(prompt_tokens)),
                    max(0, int(completion_tokens)),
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
            avg_ttft_ms=avg_ttft,
            avg_tok_per_sec=avg_tps,
            accrued_usd=accrued,
            effective_cost_per_million_tokens=cost_1m,
        )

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
            self.upsert_route(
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
                )
            )
            imported += 1
        return imported

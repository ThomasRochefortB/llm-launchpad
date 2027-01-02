"""Local aiohttp OpenAI + Anthropic token gateway server.

Provides one permanent loopback URL for all developer tools while routing to
remote Modal, Prime, Vast, or BYO-SSH endpoints, auto-healing dropped SSH
tunnels, logging real TTFT/tok/s/tokens, and enforcing hard spend limits.
"""

from __future__ import annotations

import asyncio
import codecs
from collections.abc import Awaitable, Callable, Coroutine
import hmac
import importlib
import json
import time
from typing import Any

import aiohttp
from aiohttp import web

from .._version import __version__
from ..core.diagnostics import log_debug, log_exception
from .anthropic import (
    AnthropicStreamTranslator,
    anthropic_to_openai_request,
    estimate_anthropic_input_tokens,
    extract_cached_tokens,
    openai_to_anthropic_response,
)
from .config import DEFAULT_CLIENT_MAX_SIZE, GatewayConfig
from .responses import (
    ResponsesStreamTranslator,
    chat_to_responses_response,
    responses_to_chat_request,
)
from .store import GatewayRoute, GatewayStore

TunnelHealer = Callable[[GatewayRoute], Awaitable[str | None]]
BudgetExceededHandler = Callable[[GatewayRoute], Coroutine[Any, Any, None]]
RouteWaker = Callable[[str], Awaitable[GatewayRoute | None]]


def _parse_sse_data_line(line: str) -> dict[str, Any] | None:
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None
    data_str = stripped[5:].strip()
    if not data_str or data_str == "[DONE]":
        return None
    try:
        event = json.loads(data_str)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


class _SSEEventDecoder:
    """Incremental UTF-8 SSE decoder that survives multibyte characters split across chunks."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buffer = ""

    def feed(self, chunk: bytes) -> list[dict[str, Any]]:
        self._buffer += self._decoder.decode(chunk)
        return self._drain()

    def flush(self) -> list[dict[str, Any]]:
        self._buffer += self._decoder.decode(b"", final=True)
        events = self._drain()
        if self._buffer:
            event = _parse_sse_data_line(self._buffer)
            self._buffer = ""
            if event is not None:
                events.append(event)
        return events

    def _drain(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            event = _parse_sse_data_line(line)
            if event is not None:
                events.append(event)
        return events


async def default_route_waker(requested_model: str) -> GatewayRoute | None:
    """Wake a sleeping ``[models.<name>]`` profile from ``launchpad.toml`` on demand."""
    target = requested_model.strip()
    if not target:
        return None

    def _wake() -> GatewayRoute | None:
        from ..engines.spec import load_launchpad_manifest

        manifest = load_launchpad_manifest()
        if target not in manifest.models:
            return None
        from ..api import Launchpad

        ep = Launchpad().up(target, start_gateway=False)
        return GatewayStore().get_route(ep.alias)

    try:
        return await asyncio.to_thread(_wake)
    except Exception as exc:
        log_debug(f"Gateway wake-on-request failed for {target!r}: {exc}")
        return None


async def default_tunnel_healer(route: GatewayRoute) -> str | None:
    """Attempt to reconnect a dropped Vast or SSH loopback tunnel."""
    if route.provider == "vast" and route.resource_id:
        def _reconnect() -> str | None:
            from ..core.vast_deployment import VastDeploymentBackend

            endpoint = VastDeploymentBackend().connect(route.resource_id)
            url = (endpoint.web_url or "").strip()
            return url.rstrip("/").removesuffix("/v1") or None

        try:
            return await asyncio.to_thread(_reconnect)
        except Exception as exc:
            log_debug(f"Gateway tunnel heal failed for {route.alias}: {exc}")
            return None
    if route.provider == "ssh" and route.resource_id:
        try:
            ssh_mod = importlib.import_module("llm_launchpad.providers.ssh_host")
            reconnector = getattr(ssh_mod, "reconnect_ssh_host_tunnel", None)
            if callable(reconnector):
                result = await asyncio.to_thread(reconnector, route.alias)
                return str(result) if isinstance(result, str) and result else None
        except Exception as exc:
            log_debug(f"Gateway SSH host heal failed for {route.alias}: {exc}")
            return None
    return None


async def default_budget_exceeded_handler(route: GatewayRoute) -> None:
    """Trigger verified teardown when a route hits its hard --max-spend cap."""
    def _stop() -> None:
        if route.provider == "local":
            from ..providers.local_host import stop_local_deployment

            if not stop_local_deployment(route.alias):
                raise RuntimeError(f"Could not stop local deployment {route.alias!r}: no record found.")
            return
        if route.provider == "ssh":
            from ..providers.ssh_host import stop_ssh_host_deployment

            if not stop_ssh_host_deployment(route.alias):
                raise RuntimeError(f"Could not stop SSH deployment {route.alias!r}: no record found.")
            return
        if route.provider == "external":
            return
        from ..core.orchestrator import Orchestrator
        from ..protocol.enums import BackendType, ComputeProvider, OperationType
        from ..protocol.events import OperationCompleteEvent

        try:
            provider = ComputeProvider(route.provider)
            backend = BackendType(route.backend)
        except ValueError:
            return
        events = list(
            Orchestrator().stop_app(
                backend,
                app_name=route.app_name or route.alias,
                app_id=route.resource_id or None,
                provider=provider,
            )
        )
        completed = [
            ev
            for ev in events
            if isinstance(ev, OperationCompleteEvent) and ev.operation == OperationType.STOP
        ]
        if completed and not any(ev.success for ev in completed):
            detail = completed[-1].detail or "Provider stop did not confirm teardown."
            raise RuntimeError(detail)

    await asyncio.to_thread(_stop)


class GatewayServer:
    """HTTP application serving OpenAI, Anthropic, Responses, and Launchpad control APIs."""

    def __init__(
        self,
        config: GatewayConfig,
        store: GatewayStore,
        *,
        tunnel_healer: TunnelHealer | None = None,
        on_budget_exceeded: BudgetExceededHandler | None = None,
        route_waker: RouteWaker | None = None,
        upstream_timeout_seconds: int = 600,
        budget_sweep_interval_seconds: float | None = 30.0,
        client_max_size: int | None = None,
        cleanup_timeout_seconds: float = 5.0,
    ) -> None:
        self.config = config
        self.store = store
        self.tunnel_healer = tunnel_healer or default_tunnel_healer
        self.on_budget_exceeded = on_budget_exceeded or default_budget_exceeded_handler
        self.route_waker = route_waker if route_waker is not None else default_route_waker
        self.upstream_timeout_seconds = upstream_timeout_seconds
        self.budget_sweep_interval_seconds = budget_sweep_interval_seconds
        resolved_max_size = client_max_size if client_max_size is not None else config.client_max_size
        self.client_max_size = resolved_max_size if resolved_max_size > 0 else DEFAULT_CLIENT_MAX_SIZE
        self.cleanup_timeout_seconds = max(0.05, float(cleanup_timeout_seconds))
        self._session: aiohttp.ClientSession | None = None
        self._budget_confirmed: set[str] = set()
        self._teardown_tasks: dict[str, asyncio.Task[None]] = {}
        self._heal_locks: dict[str, asyncio.Lock] = {}
        self._wake_locks: dict[str, asyncio.Lock] = {}
        self._budget_sweeper_task: asyncio.Task[None] | None = None

    def build_app(self) -> web.Application:
        app = web.Application(
            middlewares=[self._auth_middleware],
            client_max_size=self.client_max_size,
        )
        app.on_startup.append(self._on_startup)
        app.on_cleanup.append(self._on_cleanup)

        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/_launchpad/health", self._handle_health)
        app.router.add_get("/_launchpad/status", self._handle_status)
        app.router.add_post("/_launchpad/routes", self._handle_register_route)
        app.router.add_delete("/_launchpad/routes/{alias}", self._handle_delete_route)
        app.router.add_get("/_launchpad/aliases", self._handle_list_aliases)
        app.router.add_post("/_launchpad/aliases", self._handle_set_alias)
        app.router.add_delete("/_launchpad/aliases/{alias}", self._handle_delete_alias)

        app.router.add_get("/v1/models", self._handle_models)
        app.router.add_post("/v1/chat/completions", self._handle_openai_chat)
        app.router.add_post("/v1/completions", self._handle_openai_passthrough)
        app.router.add_post("/v1/embeddings", self._handle_openai_embeddings)
        app.router.add_post("/v1/responses", self._handle_openai_responses)
        app.router.add_post("/v1/messages", self._handle_anthropic_messages)
        app.router.add_post("/v1/messages/count_tokens", self._handle_anthropic_count_tokens)
        return app

    async def _on_startup(self, _app: web.Application) -> None:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.upstream_timeout_seconds)
        )
        if self.budget_sweep_interval_seconds is not None and self.budget_sweep_interval_seconds > 0:
            self._budget_sweeper_task = asyncio.create_task(self._budget_sweep_loop())

    async def _on_cleanup(self, _app: web.Application) -> None:
        timeout = self.cleanup_timeout_seconds
        if self._budget_sweeper_task is not None:
            sweeper = self._budget_sweeper_task
            self._budget_sweeper_task = None
            sweeper.cancel()
            try:
                await asyncio.wait_for(sweeper, timeout=timeout)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        pending = [task for task in self._teardown_tasks.values() if not task.done()]
        if pending:
            _, still_running = await asyncio.wait(pending, timeout=timeout)
            if still_running:
                for task in still_running:
                    task.cancel()
                _, stubborn = await asyncio.wait(still_running, timeout=timeout)
                if stubborn:
                    log_debug(
                        f"Gateway cleanup timed out waiting for {len(stubborn)} teardown task(s)"
                    )
        self._teardown_tasks.clear()
        if self._session is not None:
            session = self._session
            self._session = None
            try:
                await asyncio.wait_for(session.close(), timeout=timeout)
            except asyncio.TimeoutError:
                log_debug("Gateway cleanup timed out closing upstream HTTP session")

    async def _budget_sweep_loop(self) -> None:
        assert self.budget_sweep_interval_seconds is not None
        interval = max(0.01, float(self.budget_sweep_interval_seconds))
        while True:
            for route in self.store.list_routes(active_only=True):
                if route.budget_exceeded():
                    self._schedule_budget_teardown(route)
            await asyncio.sleep(interval)

    def _schedule_budget_teardown(self, route: GatewayRoute) -> None:
        if route.alias in self._budget_confirmed or route.alias in self._teardown_tasks:
            return

        async def _run_teardown() -> None:
            try:
                outcome = await self.on_budget_exceeded(route)
                if outcome is False:
                    log_debug(f"Gateway budget teardown declined confirmation for {route.alias}; will retry")
                    return
                self._budget_confirmed.add(route.alias)
                self.store.mark_stopped(route.alias)
            except Exception:
                log_exception(f"Gateway budget teardown failed for {route.alias}; leaving active for retry")
            finally:
                self._teardown_tasks.pop(route.alias, None)

        self._teardown_tasks[route.alias] = asyncio.create_task(_run_teardown())

    def _is_authorized(self, request: web.Request) -> bool:
        expected = self.config.api_key
        if not expected.strip() or not expected.isascii():
            return False
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if token.isascii() and hmac.compare_digest(token, expected):
                return True
        x_api_key = request.headers.get("x-api-key", "").strip()
        return bool(x_api_key and x_api_key.isascii() and hmac.compare_digest(x_api_key, expected))

    @web.middleware
    async def _auth_middleware(
        self,
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if request.path in {"/health", "/_launchpad/health"}:
            return await handler(request)
        if not self._is_authorized(request):
            if request.path.startswith("/v1/messages"):
                return web.json_response(
                    {"type": "error", "error": {"type": "authentication_error", "message": "Invalid API key."}},
                    status=401,
                )
            return web.json_response(
                {"error": {"message": "Invalid API key.", "type": "invalid_request_error"}},
                status=401,
            )
        return await handler(request)

    async def _handle_health(self, _request: web.Request) -> web.Response:
        routes = self.store.list_routes(active_only=True)
        return web.json_response(
            {
                "status": "ok",
                "version": __version__,
                "active_routes": len(routes),
                "base_url": self.config.base_url,
            }
        )

    async def _handle_status(self, _request: web.Request) -> web.Response:
        now = time.time()
        routes = self.store.list_routes(active_only=False)
        rows = []
        for route in routes:
            entry = route.to_public_dict(now=now)
            entry["telemetry"] = self.store.telemetry(route.alias, now=now).to_dict()
            rows.append(entry)
        return web.json_response(
            {
                "version": __version__,
                "base_url": self.config.base_url,
                "openai_base_url": self.config.openai_base_url,
                "anthropic_base_url": self.config.anthropic_base_url,
                "routes": rows,
                "aliases": [a.to_dict() for a in self.store.list_aliases()],
            }
        )

    async def _handle_register_route(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except web.HTTPException:
            raise
        except Exception:
            return web.json_response({"error": "Invalid JSON body."}, status=400)
        alias = str(body.get("alias") or "").strip()
        upstream_url = str(body.get("upstream_url") or "").strip()
        model_id = str(body.get("model_id") or "").strip()
        if not alias or not upstream_url or not model_id:
            return web.json_response(
                {"error": "alias, upstream_url, and model_id are required."},
                status=400,
            )
        route = self.store.upsert_route(
            GatewayRoute(
                alias=alias,
                app_name=str(body.get("app_name") or alias),
                provider=str(body.get("provider") or "modal"),
                backend=str(body.get("backend") or "llamacpp"),
                resource_id=str(body.get("resource_id") or ""),
                upstream_url=upstream_url,
                upstream_api_key=str(body.get("upstream_api_key") or ""),
                model_id=model_id,
                display_name=str(body.get("display_name") or model_id),
                context_limit=body.get("context_limit"),
                output_limit=body.get("output_limit"),
                hourly_cost_usd=body.get("hourly_cost_usd"),
                one_time_cost_usd=float(body.get("one_time_cost_usd") or 0.0),
                max_spend_usd=body.get("max_spend_usd"),
                idle_shutdown_seconds=body.get("idle_shutdown_seconds"),
                verified_tools=bool(body.get("verified_tools")),
                verified_vision=bool(body.get("verified_vision")),
                reasoning_enabled=bool(body.get("reasoning_enabled")),
                fallback_aliases=tuple(
                    str(x).strip()
                    for x in (body.get("fallback_aliases") or ())
                    if str(x).strip()
                ),
            )
        )
        self._budget_confirmed.discard(route.alias)
        return web.json_response(route.to_public_dict(), status=201)

    async def _handle_delete_route(self, request: web.Request) -> web.Response:
        alias = request.match_info["alias"]
        removed = self.store.remove_route(alias)
        self._budget_confirmed.discard(alias)
        return web.json_response({"removed": removed, "alias": alias}, status=200 if removed else 404)

    async def _handle_list_aliases(self, _request: web.Request) -> web.Response:
        return web.json_response({"aliases": [a.to_dict() for a in self.store.list_aliases()]})

    async def _handle_set_alias(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except web.HTTPException:
            raise
        except Exception:
            return web.json_response({"error": "Invalid JSON body."}, status=400)
        alias = str(body.get("alias") or "").strip()
        target = str(body.get("target") or "").strip()
        fallbacks = [str(x).strip() for x in (body.get("fallback_aliases") or []) if str(x).strip()]
        try:
            saved = self.store.set_alias(alias, target, fallback_aliases=fallbacks)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(saved.to_dict(), status=201)

    async def _handle_delete_alias(self, request: web.Request) -> web.Response:
        alias = request.match_info["alias"]
        removed = self.store.remove_alias(alias)
        return web.json_response({"removed": removed, "alias": alias}, status=200 if removed else 404)

    async def _handle_models(self, _request: web.Request) -> web.Response:
        routes = self.store.list_routes(active_only=True)
        seen_ids: set[str] = set()
        data: list[dict[str, Any]] = []
        for route in routes:
            seen_ids.add(route.alias)
            data.append(
                {
                    "id": route.alias,
                    "object": "model",
                    "created": int(route.registered_at),
                    "owned_by": f"llm-launchpad:{route.provider}",
                    "launchpad": {
                        "model_id": route.model_id,
                        "provider": route.provider,
                        "backend": route.backend,
                        "context_limit": route.context_limit,
                        "verified_tools": route.verified_tools,
                        "verified_vision": route.verified_vision,
                        "fallback_aliases": list(route.fallback_aliases),
                    },
                }
            )
        for logical in self.store.list_aliases():
            if logical.alias in seen_ids:
                continue
            resolved = self.store.resolve_route(logical.alias)
            if resolved is None:
                continue
            seen_ids.add(logical.alias)
            data.append(
                {
                    "id": logical.alias,
                    "object": "model",
                    "created": int(logical.updated_at),
                    "owned_by": f"llm-launchpad:alias->{resolved.alias}",
                    "launchpad": {
                        "target": logical.target,
                        "resolved_alias": resolved.alias,
                        "model_id": resolved.model_id,
                        "provider": resolved.provider,
                        "backend": resolved.backend,
                        "context_limit": resolved.context_limit,
                        "verified_tools": resolved.verified_tools,
                        "verified_vision": resolved.verified_vision,
                        "fallback_aliases": list(logical.fallback_aliases),
                    },
                }
            )
        return web.json_response({"object": "list", "data": data})

    async def _check_budget(self, route: GatewayRoute, *, protocol: str) -> web.Response | None:
        if not route.budget_exceeded():
            return None
        spent = route.accrued_usd() or 0.0
        msg = (
            f"Hard spend limit reached for '{route.alias}': "
            f"${spent:.2f} >= ${route.max_spend_usd:.2f}. Stopping deployment."
        )
        self._schedule_budget_teardown(route)
        self.store.record_request(alias=route.alias, protocol=protocol, status=402, error=msg)
        if protocol == "anthropic":
            return web.json_response(
                {"type": "error", "error": {"type": "rate_limit_error", "message": msg}},
                status=402,
            )
        return web.json_response(
            {"error": {"message": msg, "type": "insufficient_quota"}},
            status=402,
        )

    async def _post_upstream_with_heal(
        self,
        route: GatewayRoute,
        path: str,
        payload: dict[str, Any],
    ) -> tuple[aiohttp.ClientResponse, GatewayRoute]:
        assert self._session is not None
        headers = {"Content-Type": "application/json"}
        if route.upstream_api_key:
            headers["Authorization"] = f"Bearer {route.upstream_api_key}"
        failed_url = route.upstream_url.rstrip("/")
        if route.provider == "prime-inference":
            from ..core.prime_auth import load_prime_config
            from ..core.prime_inference import INFERENCE_ROOT

            if failed_url != INFERENCE_ROOT:
                raise ValueError("Invalid Prime inference endpoint.")
            config = await asyncio.to_thread(load_prime_config)
            if not config.api_key:
                raise ValueError("Prime credentials unavailable to the gateway.")
            headers["Authorization"] = f"Bearer {config.api_key}"
            if config.team_id:
                headers["X-Prime-Team-ID"] = config.team_id
            resp = await self._session.post(f"{failed_url}{path}", json=payload, headers=headers, allow_redirects=False)
            return resp, route
        target_url = f"{failed_url}{path}"
        try:
            resp = await self._session.post(target_url, json=payload, headers=headers, allow_redirects=False)
            return resp, route
        except aiohttp.ClientConnectorError:
            lock = self._heal_locks.setdefault(route.alias, asyncio.Lock())
            async with lock:
                latest = self.store.get_route(route.alias) or route
                if latest.upstream_url.rstrip("/") != failed_url:
                    refreshed = latest
                else:
                    healed_url = await self.tunnel_healer(latest)
                    if not healed_url:
                        raise
                    self.store.update_upstream_url(latest.alias, healed_url)
                    refreshed = self.store.get_route(latest.alias) or latest
            retry_url = f"{refreshed.upstream_url.rstrip('/')}{path}"
            headers.pop("Authorization", None)
            if refreshed.upstream_api_key:
                headers["Authorization"] = f"Bearer {refreshed.upstream_api_key}"
            resp = await self._session.post(retry_url, json=payload, headers=headers, allow_redirects=False)
            return resp, refreshed

    async def _resolve_chain_or_wake(
        self,
        model_name: str | None,
        *,
        protocol: str,
    ) -> tuple[list[GatewayRoute], web.Response | None]:
        chain = self.store.resolve_route_chain(model_name)
        if chain:
            return chain, None
        wanted = (model_name or "").strip()
        if wanted and self.route_waker is not None:
            lock = self._wake_locks.setdefault(wanted.casefold(), asyncio.Lock())
            async with lock:
                chain = self.store.resolve_route_chain(wanted)
                if not chain:
                    woken = await self.route_waker(wanted)
                    if woken is not None:
                        if self.store.get_route(woken.alias) is None or not (self.store.get_route(woken.alias) or woken).active:
                            self.store.upsert_route(woken)
                        chain = self.store.resolve_route_chain(wanted) or [woken]
        if chain:
            return chain, None

        active = [r.alias for r in self.store.list_routes(active_only=True)]
        hint = f"Active models: {', '.join(active)}." if active else "No models are running; deploy one with `launchpad up`."
        msg = f"Model {model_name!r} is not registered on the local gateway. {hint}"
        if protocol == "anthropic":
            return [], web.json_response(
                {"type": "error", "error": {"type": "not_found_error", "message": msg}},
                status=404,
            )
        return [], web.json_response(
            {"error": {"message": msg, "type": "invalid_request_error"}},
            status=404,
        )

    async def _post_chain_with_failover(
        self,
        chain: list[GatewayRoute],
        path: str,
        build_payload: Callable[[GatewayRoute], dict[str, Any]],
        *,
        protocol: str,
    ) -> tuple[aiohttp.ClientResponse | None, GatewayRoute | None, web.Response | None]:
        """Try routes in chain order, failing over on budget cap, connection error, or 5xx."""
        last_exc: Exception | None = None
        last_budget_resp: web.Response | None = None
        last_route: GatewayRoute = chain[0]
        eligible: list[GatewayRoute] = []
        for candidate in chain:
            budget_err = await self._check_budget(candidate, protocol=protocol)
            if budget_err is not None:
                last_budget_resp = budget_err
                last_route = candidate
                continue
            eligible.append(candidate)

        if not eligible:
            return None, last_route, last_budget_resp

        for idx, candidate in enumerate(eligible):
            has_next = idx < len(eligible) - 1
            payload = build_payload(candidate)
            try:
                upstream, used_route = await self._post_upstream_with_heal(candidate, path, payload)
            except Exception as exc:
                last_exc = exc
                last_route = candidate
                self.store.record_request(alias=candidate.alias, protocol=protocol, status=502, error=str(exc))
                if has_next:
                    log_debug(f"Gateway failing over from '{candidate.alias}' after error: {exc}")
                    continue
                break
            sandbox_gone = candidate.provider == "prime" and candidate.resource_id.startswith("sandbox:") and upstream.status == 404
            if (upstream.status >= 500 or sandbox_gone) and has_next:
                detail = (await upstream.text())[:300]
                upstream.close()
                self.store.record_request(
                    alias=used_route.alias,
                    protocol=protocol,
                    status=upstream.status,
                    error=detail,
                )
                log_debug(f"Gateway failing over from '{used_route.alias}' after HTTP {upstream.status}")
                continue
            return upstream, used_route, None

        err_msg = f"Upstream unreachable for '{last_route.alias}': {last_exc}"
        if protocol == "anthropic":
            return None, last_route, web.json_response(
                {"type": "error", "error": {"type": "api_error", "message": err_msg}},
                status=502,
            )
        return None, last_route, web.json_response(
            {"error": {"message": err_msg}},
            status=502,
        )

    async def _handle_openai_chat(self, request: web.Request) -> web.StreamResponse:
        return await self._forward_openai(request, "/v1/chat/completions")

    async def _handle_openai_passthrough(self, request: web.Request) -> web.StreamResponse:
        return await self._forward_openai(request, request.path)

    async def _handle_openai_embeddings(self, request: web.Request) -> web.StreamResponse:
        return await self._forward_openai(request, "/v1/embeddings")

    async def _forward_openai(self, request: web.Request, path: str) -> web.StreamResponse:
        try:
            body = await request.json()
        except web.HTTPException:
            raise
        except Exception:
            return web.json_response({"error": {"message": "Invalid JSON body."}}, status=400)
        requested_model = str(body.get("model") or "")
        chain, err = await self._resolve_chain_or_wake(requested_model, protocol="openai")
        if err is not None or not chain:
            return err or web.Response(status=404)

        stream = bool(body.get("stream"))

        def _build(r: GatewayRoute) -> dict[str, Any]:
            forwarded = dict(body)
            forwarded["model"] = r.model_id
            if stream and path == "/v1/chat/completions":
                forwarded.setdefault("stream_options", {"include_usage": True})
            return forwarded

        started = time.perf_counter()
        upstream, route, fail_resp = await self._post_chain_with_failover(
            chain, path, _build, protocol="openai"
        )
        if fail_resp is not None or upstream is None or route is None:
            return fail_resp or web.Response(status=502)

        async with upstream:
            if not stream or upstream.status >= 400:
                raw_bytes = await upstream.read()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                p_tok, c_tok, cached_tok = 0, 0, 0
                try:
                    parsed = json.loads(raw_bytes)
                    if isinstance(parsed, dict):
                        cached_tok = extract_cached_tokens(parsed)
                        usage = parsed.get("usage")
                        if isinstance(usage, dict):
                            p_tok = int(usage.get("prompt_tokens") or 0)
                            c_tok = int(usage.get("completion_tokens") or 0)
                except Exception:
                    pass
                tps = (c_tok / max(1e-6, elapsed_ms / 1000.0)) if c_tok > 0 else None
                self.store.record_request(
                    alias=route.alias,
                    protocol="openai",
                    status=upstream.status,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cached_tokens=cached_tok,
                    latency_ms=round(elapsed_ms, 2),
                    tok_per_sec=round(tps, 2) if tps is not None else None,
                    error="" if upstream.status < 400 else raw_bytes.decode("utf-8", errors="replace")[:300],
                )
                return web.Response(
                    status=upstream.status,
                    body=raw_bytes,
                    content_type=upstream.content_type or "application/json",
                )

            response = web.StreamResponse(
                status=upstream.status,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await response.prepare(request)
            decoder = _SSEEventDecoder()
            first_token_at: float | None = None
            p_tok, c_tok, cached_tok, est_chunks = 0, 0, 0, 0
            stream_error = ""

            def _consume(event: dict[str, Any]) -> None:
                nonlocal first_token_at, p_tok, c_tok, cached_tok, est_chunks
                cached = extract_cached_tokens(event)
                if cached > 0:
                    cached_tok = cached
                usage = event.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        p_tok = int(usage["prompt_tokens"])
                    if isinstance(usage.get("completion_tokens"), int):
                        c_tok = int(usage["completion_tokens"])
                choices = event.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta")
                    if isinstance(delta, dict) and (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("tool_calls")
                    ):
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        est_chunks += 1

            try:
                async for chunk_bytes in upstream.content.iter_any():
                    await response.write(chunk_bytes)
                    for event in decoder.feed(chunk_bytes):
                        _consume(event)
                for event in decoder.flush():
                    _consume(event)
                await response.write_eof()
            except BaseException as exc:
                stream_error = f"{type(exc).__name__}: {exc}"[:300]
                raise
            finally:
                ended = time.perf_counter()
                completion_tokens = c_tok if c_tok > 0 else est_chunks
                ttft_ms = round(((first_token_at or ended) - started) * 1000.0, 2)
                latency_ms = round((ended - started) * 1000.0, 2)
                decode_s = max(1e-6, ended - (first_token_at or started))
                tps = round(completion_tokens / decode_s, 2) if completion_tokens > 0 else None
                try:
                    self.store.record_request(
                        alias=route.alias,
                        protocol="openai",
                        status=upstream.status,
                        prompt_tokens=p_tok,
                        completion_tokens=completion_tokens,
                        cached_tokens=cached_tok,
                        ttft_ms=ttft_ms,
                        latency_ms=latency_ms,
                        tok_per_sec=tps,
                        error=stream_error,
                    )
                except Exception:
                    log_exception(
                        f"Failed to record streaming telemetry for gateway route {route.alias!r}"
                    )
            return response

    async def _handle_openai_responses(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
        except web.HTTPException:
            raise
        except Exception:
            return web.json_response({"error": {"message": "Invalid JSON body."}}, status=400)
        requested_model = str(body.get("model") or "")
        chain, err = await self._resolve_chain_or_wake(requested_model, protocol="openai")
        if err is not None or not chain:
            return err or web.Response(status=404)

        stream = bool(body.get("stream"))
        started = time.perf_counter()
        upstream, route, fail_resp = await self._post_chain_with_failover(
            chain,
            "/v1/chat/completions",
            lambda r: responses_to_chat_request(body, model_id=r.model_id),
            protocol="responses",
        )
        if fail_resp is not None or upstream is None or route is None:
            return fail_resp or web.Response(status=502)

        async with upstream:
            if upstream.status >= 400:
                raw_bytes = await upstream.read()
                self.store.record_request(
                    alias=route.alias,
                    protocol="responses",
                    status=upstream.status,
                    error=raw_bytes.decode("utf-8", errors="replace")[:300],
                )
                return web.Response(
                    status=upstream.status,
                    body=raw_bytes,
                    content_type=upstream.content_type or "application/json",
                )

            if not stream:
                raw = await upstream.json()
                translated = chat_to_responses_response(raw, requested_model=requested_model or route.alias)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                usage = translated.get("usage", {})
                p_tok = int(usage.get("input_tokens") or 0)
                c_tok = int(usage.get("output_tokens") or 0)
                cached_tok = extract_cached_tokens(raw) if isinstance(raw, dict) else 0
                tps = round(c_tok / max(1e-6, elapsed_ms / 1000.0), 2) if c_tok > 0 else None
                self.store.record_request(
                    alias=route.alias,
                    protocol="responses",
                    status=200,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cached_tokens=cached_tok,
                    latency_ms=round(elapsed_ms, 2),
                    tok_per_sec=tps,
                )
                return web.json_response(translated)

            response = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await response.prepare(request)
            translator = ResponsesStreamTranslator(requested_model=requested_model or route.alias)
            decoder = _SSEEventDecoder()
            first_token_at: float | None = None
            est_chunks = 0
            stream_error = ""

            async def _consume(chunk_obj: dict[str, Any]) -> None:
                nonlocal first_token_at, est_chunks
                frames = translator.feed_openai_chunk(chunk_obj)
                if frames and first_token_at is None:
                    first_token_at = time.perf_counter()
                if frames:
                    est_chunks += 1
                for frame in frames:
                    await response.write(frame)

            try:
                for frame in translator.start_events():
                    await response.write(frame)
                async for chunk_bytes in upstream.content.iter_any():
                    for chunk_obj in decoder.feed(chunk_bytes):
                        await _consume(chunk_obj)
                for chunk_obj in decoder.flush():
                    await _consume(chunk_obj)
                for frame in translator.finish_events():
                    await response.write(frame)
                await response.write_eof()
            except BaseException as exc:
                stream_error = f"{type(exc).__name__}: {exc}"[:300]
                raise
            finally:
                ended = time.perf_counter()
                completion_tokens = (
                    translator.output_tokens if translator.output_tokens > 0 else est_chunks
                )
                ttft_ms = round(((first_token_at or ended) - started) * 1000.0, 2)
                latency_ms = round((ended - started) * 1000.0, 2)
                decode_s = max(1e-6, ended - (first_token_at or started))
                tps = round(completion_tokens / decode_s, 2) if completion_tokens > 0 else None
                try:
                    self.store.record_request(
                        alias=route.alias,
                        protocol="responses",
                        status=200,
                        prompt_tokens=translator.input_tokens,
                        completion_tokens=completion_tokens,
                        cached_tokens=translator.cached_tokens,
                        ttft_ms=ttft_ms,
                        latency_ms=latency_ms,
                        tok_per_sec=tps,
                        error=stream_error,
                    )
                except Exception:
                    log_exception(
                        f"Failed to record streaming telemetry for gateway route {route.alias!r}"
                    )
            return response

    async def _handle_anthropic_count_tokens(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except web.HTTPException:
            raise
        except Exception:
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body."}},
                status=400,
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Request body must be a JSON object."}},
                status=400,
            )
        tokens = estimate_anthropic_input_tokens(body)
        return web.json_response({"input_tokens": tokens})

    async def _handle_anthropic_messages(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
        except web.HTTPException:
            raise
        except Exception:
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body."}},
                status=400,
            )
        requested_model = str(body.get("model") or "")
        chain, err = await self._resolve_chain_or_wake(requested_model, protocol="anthropic")
        if err is not None or not chain:
            return err or web.Response(status=404)

        stream = bool(body.get("stream"))
        started = time.perf_counter()
        upstream, route, fail_resp = await self._post_chain_with_failover(
            chain,
            "/v1/chat/completions",
            lambda r: anthropic_to_openai_request(body, model_id=r.model_id),
            protocol="anthropic",
        )
        if fail_resp is not None or upstream is None or route is None:
            return fail_resp or web.Response(status=502)

        async with upstream:
            if upstream.status >= 400:
                detail = (await upstream.text())[:400]
                self.store.record_request(alias=route.alias, protocol="anthropic", status=upstream.status, error=detail)
                return web.json_response(
                    {"type": "error", "error": {"type": "api_error", "message": detail}},
                    status=upstream.status,
                )

            if not stream:
                raw = await upstream.json()
                translated = openai_to_anthropic_response(raw, requested_model=requested_model or route.alias)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                usage = translated.get("usage", {})
                p_tok = int(usage.get("input_tokens") or 0)
                c_tok = int(usage.get("output_tokens") or 0)
                cached_tok = extract_cached_tokens(raw) if isinstance(raw, dict) else 0
                tps = round(c_tok / max(1e-6, elapsed_ms / 1000.0), 2) if c_tok > 0 else None
                self.store.record_request(
                    alias=route.alias,
                    protocol="anthropic",
                    status=200,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cached_tokens=cached_tok,
                    latency_ms=round(elapsed_ms, 2),
                    tok_per_sec=tps,
                )
                return web.json_response(translated)

            response = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await response.prepare(request)
            translator = AnthropicStreamTranslator(requested_model=requested_model or route.alias)
            decoder = _SSEEventDecoder()
            first_token_at: float | None = None
            est_chunks = 0
            stream_error = ""

            async def _consume(chunk_obj: dict[str, Any]) -> None:
                nonlocal first_token_at, est_chunks
                frames = translator.feed_openai_chunk(chunk_obj)
                if frames and first_token_at is None:
                    first_token_at = time.perf_counter()
                if frames:
                    est_chunks += 1
                for frame in frames:
                    await response.write(frame)

            try:
                for frame in translator.start_events():
                    await response.write(frame)
                async for chunk_bytes in upstream.content.iter_any():
                    for chunk_obj in decoder.feed(chunk_bytes):
                        await _consume(chunk_obj)
                for chunk_obj in decoder.flush():
                    await _consume(chunk_obj)
                for frame in translator.finish_events():
                    await response.write(frame)
                await response.write_eof()
            except BaseException as exc:
                stream_error = f"{type(exc).__name__}: {exc}"[:300]
                raise
            finally:
                ended = time.perf_counter()
                completion_tokens = (
                    translator.output_tokens if translator.output_tokens > 0 else est_chunks
                )
                ttft_ms = round(((first_token_at or ended) - started) * 1000.0, 2)
                latency_ms = round((ended - started) * 1000.0, 2)
                decode_s = max(1e-6, ended - (first_token_at or started))
                tps = round(completion_tokens / decode_s, 2) if completion_tokens > 0 else None
                try:
                    self.store.record_request(
                        alias=route.alias,
                        protocol="anthropic",
                        status=200,
                        prompt_tokens=translator.input_tokens,
                        completion_tokens=completion_tokens,
                        cached_tokens=translator.cached_tokens,
                        ttft_ms=ttft_ms,
                        latency_ms=latency_ms,
                        tok_per_sec=tps,
                        error=stream_error,
                    )
                except Exception:
                    log_exception(
                        f"Failed to record streaming telemetry for gateway route {route.alias!r}"
                    )
            return response

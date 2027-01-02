"""Zero-cost, cold-start E2E verifier for the local gateway and client connectors.

Usage:
    uv run --no-sync python scripts/verify_gateway_e2e.py --scenario all --out /tmp/gw-evidence

Spins up a real ``GatewayServer`` on ``127.0.0.1:0`` backed by a temporary
SQLite ``GatewayStore`` and an isolated fake ``HOME``, plus a programmable mock
OpenAI upstream that injects real-world quirks (interleaved parallel tool calls,
thinking deltas, dropped sockets, concurrent request bursts, budget exhaustion
with failing/succeeding teardown, and JSONC user configs). Writes structured
evidence artifacts to ``--out`` and exits non-zero if any invariant fails.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import aiohttp
from aiohttp import web

from llm_launchpad.clients.connectors import connect_client
from llm_launchpad.gateway.config import GatewayConfig
from llm_launchpad.gateway.server import GatewayServer
from llm_launchpad.gateway.store import GatewayRoute, GatewayStore

SCENARIO_MAP: dict[str, str] = {
    "sse-anthropic": "llm_launchpad/gateway/anthropic.py — /v1/messages SSE thinking + parallel tool_calls FSM",
    "tunnel-heal": "llm_launchpad/gateway/server.py — per-alias coalesced reconnect on concurrent dropped sockets",
    "budget-kill": "llm_launchpad/gateway/server.py — tracked teardown, retry on failure, background sweep",
    "connect-roundtrip": "llm_launchpad/clients/connectors.py — JSONC + backup-safe atomic config updates",
    "bench-ps": "llm_launchpad/core/benchmark.py & gateway/store.py — streaming benchmark + SQLite ledger",
}


def parse_anthropic_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw Anthropic SSE bytes/text into ordered ``(event_name, json_payload)`` pairs."""
    frames: list[tuple[str, dict[str, Any]]] = []
    event_name: str | None = None
    data_lines: list[str] = []
    for line in raw.splitlines():
        if not line.strip():
            if event_name is not None and data_lines:
                frames.append((event_name, json.loads("\n".join(data_lines))))
            event_name = None
            data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if event_name is not None and data_lines:
        frames.append((event_name, json.loads("\n".join(data_lines))))
    return frames


def validate_anthropic_sse_protocol(frames: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Strict state-machine oracle for the Anthropic Messages streaming protocol.

    Raises ``AssertionError`` if any protocol invariant is violated (wrong event
    order, overlapping open blocks, non-monotonic indices, mismatched delta
    types, or invalid tool-call JSON). Returns the reconstructed message view.
    """
    if not frames:
        raise AssertionError("Empty SSE frame sequence")
    if frames[0][0] != "message_start":
        raise AssertionError(f"First event must be message_start, got {frames[0][0]!r}")
    if frames[-1][0] != "message_stop":
        raise AssertionError(f"Last event must be message_stop, got {frames[-1][0]!r}")

    started_count = 0
    delta_count = 0
    stopped_count = 0
    expected_next_index = 0
    open_block: tuple[int, str] | None = None
    blocks: list[dict[str, Any]] = []
    stop_reason: str | None = None
    output_tokens = 0

    for pos, (event_name, payload) in enumerate(frames):
        if payload.get("type") != event_name:
            raise AssertionError(f"Frame {pos}: event {event_name!r} != payload.type {payload.get('type')!r}")

        if event_name == "message_start":
            started_count += 1
            if started_count > 1:
                raise AssertionError("Duplicate message_start")
        elif event_name == "content_block_start":
            if delta_count > 0 or stopped_count > 0:
                raise AssertionError("content_block_start after message_delta/message_stop")
            if open_block is not None:
                raise AssertionError(
                    f"Overlapping content_block_start at index {payload.get('index')}: "
                    f"block {open_block[0]} ({open_block[1]}) is still open"
                )
            idx = payload.get("index")
            if idx != expected_next_index:
                raise AssertionError(f"Non-monotonic block index {idx}, expected {expected_next_index}")
            expected_next_index += 1
            cb = payload.get("content_block")
            if not isinstance(cb, dict) or cb.get("type") not in {"thinking", "text", "tool_use"}:
                raise AssertionError(f"Invalid content_block in start: {cb!r}")
            kind = str(cb["type"])
            open_block = (idx, kind)
            if kind == "thinking":
                blocks.append({"type": "thinking", "thinking": str(cb.get("thinking") or "")})
            elif kind == "text":
                blocks.append({"type": "text", "text": str(cb.get("text") or "")})
            else:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(cb.get("id") or ""),
                        "name": str(cb.get("name") or ""),
                        "raw_json": "",
                    }
                )
        elif event_name == "content_block_delta":
            if open_block is None:
                raise AssertionError(f"content_block_delta at frame {pos} with no open block")
            idx = payload.get("index")
            if idx != open_block[0]:
                raise AssertionError(
                    f"content_block_delta targeted index {idx}, but open block is {open_block[0]}"
                )
            delta = payload.get("delta")
            if not isinstance(delta, dict):
                raise AssertionError(f"Invalid delta payload: {delta!r}")
            dtype = delta.get("type")
            kind = open_block[1]
            expected_delta = {
                "thinking": "thinking_delta",
                "text": "text_delta",
                "tool_use": "input_json_delta",
            }[kind]
            if dtype != expected_delta:
                raise AssertionError(f"Delta type {dtype!r} does not match open block kind {kind!r}")
            if kind == "thinking":
                blocks[-1]["thinking"] += str(delta.get("thinking") or "")
            elif kind == "text":
                blocks[-1]["text"] += str(delta.get("text") or "")
            else:
                blocks[-1]["raw_json"] += str(delta.get("partial_json") or "")
        elif event_name == "content_block_stop":
            if open_block is None:
                raise AssertionError(f"content_block_stop at frame {pos} with no open block")
            idx = payload.get("index")
            if idx != open_block[0]:
                raise AssertionError(
                    f"content_block_stop targeted index {idx}, but open block is {open_block[0]}"
                )
            open_block = None
        elif event_name == "message_delta":
            if open_block is not None:
                raise AssertionError(f"message_delta emitted while block {open_block[0]} is still open")
            delta_count += 1
            if delta_count > 1:
                raise AssertionError("Duplicate message_delta")
            stop_reason = (payload.get("delta") or {}).get("stop_reason")
            output_tokens = int((payload.get("usage") or {}).get("output_tokens") or 0)
        elif event_name == "message_stop":
            if open_block is not None:
                raise AssertionError(f"message_stop emitted while block {open_block[0]} is still open")
            if delta_count != 1:
                raise AssertionError("message_stop without preceding message_delta")
            stopped_count += 1
        else:
            raise AssertionError(f"Unexpected SSE event type {event_name!r}")

    if started_count != 1 or delta_count != 1 or stopped_count != 1:
        raise AssertionError(
            f"Lifecycle count mismatch: start={started_count}, delta={delta_count}, stop={stopped_count}"
        )

    for block in blocks:
        if block["type"] == "tool_use":
            raw_json = block.pop("raw_json")
            block["input"] = json.loads(raw_json) if raw_json else {}

    return {
        "frame_count": len(frames),
        "blocks": blocks,
        "stop_reason": stop_reason,
        "output_tokens": output_tokens,
    }


def _bound_port(site: web.TCPSite) -> int:
    server = getattr(site, "_server", None)
    sockets = getattr(server, "sockets", None)
    if not sockets:
        raise RuntimeError("aiohttp TCPSite did not expose bound sockets")
    return int(sockets[0].getsockname()[1])


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: object) -> None:
    _write_text(path, json.dumps(payload, indent=2) + "\n")


async def _scenario_sse_anthropic(out_dir: Path) -> dict[str, Any]:
    """Stream interleaved parallel tool_calls + thinking + text through /v1/messages."""

    async def _upstream_chat(request: web.Request) -> web.StreamResponse:
        await request.json()
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "plan two edits"}}]},
            {"choices": [{"delta": {"content": "Running tools."}}]},
            # Interleaved parallel tool_calls (index 0 and index 1 interleaved across chunks!)
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_a", "function": {"name": "read_file", "arguments": '{"path":'}},
                                {"index": 1, "id": "call_b", "function": {"name": "grep", "arguments": '{"query":'}},
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"a.py"}'}},
                                {"index": 1, "function": {"arguments": '"foo"}'}},
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35},
            },
        ]
        for chunk in chunks:
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    with tempfile.TemporaryDirectory() as tmp:
        up_app = web.Application()
        up_app.router.add_post("/v1/chat/completions", _upstream_chat)
        up_runner = web.AppRunner(up_app)
        await up_runner.setup()
        up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
        await up_site.start()
        up_url = f"http://127.0.0.1:{_bound_port(up_site)}"

        store = GatewayStore(Path(tmp) / "gw.db")
        cfg = GatewayConfig(host="127.0.0.1", port=0, api_key="verify-key")
        store.upsert_route(
            GatewayRoute(alias="coder", upstream_url=up_url, model_id="Qwen3-Coder", verified_tools=True)
        )
        gw = GatewayServer(cfg, store, budget_sweep_interval_seconds=None)
        gw_runner = web.AppRunner(gw.build_app())
        await gw_runner.setup()
        gw_site = web.TCPSite(gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        gw_url = f"http://127.0.0.1:{_bound_port(gw_site)}"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{gw_url}/v1/messages",
                    headers={"x-api-key": "verify-key"},
                    json={
                        "model": "coder",
                        "max_tokens": 128,
                        "stream": True,
                        "messages": [{"role": "user", "content": "Inspect files"}],
                    },
                ) as resp:
                    if resp.status != 200:
                        raise AssertionError(f"Expected 200, got {resp.status}")
                    raw_sse = await resp.text()
        finally:
            await gw_runner.cleanup()
            await up_runner.cleanup()

        _write_text(out_dir / "sse_anthropic.transcript.sse", raw_sse)
        frames = parse_anthropic_sse(raw_sse)
        validated = validate_anthropic_sse_protocol(frames)
        expected_types = ["thinking", "text", "tool_use", "tool_use"]
        actual_types = [b["type"] for b in validated["blocks"]]
        if actual_types != expected_types:
            raise AssertionError(f"Expected block sequence {expected_types}, got {actual_types}")
        if validated["blocks"][2]["input"] != {"path": "a.py"} or validated["blocks"][3]["input"] != {"query": "foo"}:
            raise AssertionError(f"Tool inputs mismatched: {validated['blocks']}")
        if validated["stop_reason"] != "tool_use":
            raise AssertionError(f"Expected stop_reason='tool_use', got {validated['stop_reason']!r}")
        return validated


async def _scenario_tunnel_heal(out_dir: Path) -> dict[str, Any]:
    """Fire 5 concurrent requests at a dead tunnel and assert a single coalesced heal."""

    async def _upstream_chat(request: web.Request) -> web.Response:
        await request.json()
        return web.json_response(
            {
                "id": "cmpl-heal",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            }
        )

    with tempfile.TemporaryDirectory() as tmp:
        up_app = web.Application()
        up_app.router.add_post("/v1/chat/completions", _upstream_chat)
        up_runner = web.AppRunner(up_app)
        await up_runner.setup()
        up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
        await up_site.start()
        up_url = f"http://127.0.0.1:{_bound_port(up_site)}"

        heal_calls = 0

        async def _slow_healer(route: GatewayRoute) -> str | None:
            nonlocal heal_calls
            heal_calls += 1
            await asyncio.sleep(0.08)
            return up_url

        store = GatewayStore(Path(tmp) / "gw.db")
        cfg = GatewayConfig(host="127.0.0.1", port=0, api_key="verify-key")
        store.upsert_route(
            GatewayRoute(alias="vast-box", provider="vast", resource_id="99", upstream_url="http://127.0.0.1:1", model_id="m")
        )
        gw = GatewayServer(cfg, store, tunnel_healer=_slow_healer, budget_sweep_interval_seconds=None)
        gw_runner = web.AppRunner(gw.build_app())
        await gw_runner.setup()
        gw_site = web.TCPSite(gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        gw_url = f"http://127.0.0.1:{_bound_port(gw_site)}"

        try:
            async with aiohttp.ClientSession() as session:

                async def _one() -> int:
                    async with session.post(
                        f"{gw_url}/v1/chat/completions",
                        headers={"Authorization": "Bearer verify-key"},
                        json={"model": "vast-box", "messages": [{"role": "user", "content": "ping"}]},
                    ) as resp:
                        return resp.status

                statuses = await asyncio.gather(*[_one() for _ in range(5)])
        finally:
            await gw_runner.cleanup()
            await up_runner.cleanup()

        result = {"concurrent_requests": 5, "statuses": statuses, "heal_calls": heal_calls}
        _write_json(out_dir / "tunnel_heal.json", result)
        if statuses != [200, 200, 200, 200, 200]:
            raise AssertionError(f"Expected all 200 responses, got {statuses}")
        if heal_calls != 1:
            raise AssertionError(f"Expected exactly 1 coalesced tunnel heal, got {heal_calls}")
        return result


async def _scenario_budget_kill(out_dir: Path) -> dict[str, Any]:
    """Verify the 402 spend cap, failed-teardown retry, and background sweep stop."""
    with tempfile.TemporaryDirectory() as tmp:
        store = GatewayStore(Path(tmp) / "gw.db")
        cfg = GatewayConfig(host="127.0.0.1", port=0, api_key="verify-key")
        store.upsert_route(
            GatewayRoute(
                alias="capped",
                provider="vast",
                upstream_url="http://127.0.0.1:1",
                model_id="m",
                hourly_cost_usd=2.0,
                max_spend_usd=1.0,
                registered_at=time.time() - 3600,
            )
        )
        attempts: list[str] = []
        first_attempt_started = asyncio.Event()
        release_teardown = asyncio.Event()

        async def _flaky_teardown(route: GatewayRoute) -> None:
            attempts.append(route.alias)
            first_attempt_started.set()
            # Keep the route active until the client has observed the 402,
            # regardless of whether the sweeper or the request scheduled this
            # teardown first. Without this gate the sweeper can stop the route
            # before the request is sent, turning the 402 into a flaky 404.
            await release_teardown.wait()
            if len(attempts) == 1:
                raise RuntimeError("transient provider 429")

        async def _no_wake(_requested_model: str) -> GatewayRoute | None:
            return None

        gw = GatewayServer(
            cfg,
            store,
            on_budget_exceeded=_flaky_teardown,
            route_waker=_no_wake,
            budget_sweep_interval_seconds=0.05,
        )
        gw_runner = web.AppRunner(gw.build_app())
        await gw_runner.setup()
        gw_site = web.TCPSite(gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        gw_url = f"http://127.0.0.1:{_bound_port(gw_site)}"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{gw_url}/v1/chat/completions",
                    headers={"Authorization": "Bearer verify-key"},
                    json={"model": "capped", "messages": [{"role": "user", "content": "hi"}]},
                ) as resp:
                    status1 = resp.status
                # The first teardown attempt is now blocked in the gate (it may
                # have been scheduled by this request or by the sweeper). Let it
                # fail; the sweeper must retry and stop the route on its own.
                await asyncio.wait_for(first_attempt_started.wait(), timeout=2.0)
                release_teardown.set()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    route = store.get_route("capped")
                    if route is not None and not route.active:
                        break
                    await asyncio.sleep(0.01)
                async with session.post(
                    f"{gw_url}/v1/chat/completions",
                    headers={"Authorization": "Bearer verify-key"},
                    json={"model": "capped", "messages": [{"role": "user", "content": "hi"}]},
                ) as resp:
                    status_after_stop = resp.status
        finally:
            await gw_runner.cleanup()

        final_route = store.get_route("capped")
        result = {
            "http_status": status1,
            "http_status_after_stop": status_after_stop,
            "teardown_attempts": len(attempts),
            "route_active_after_retry": final_route.active if final_route else None,
        }
        _write_json(out_dir / "budget_kill.json", result)
        if status1 != 402:
            raise AssertionError(f"Expected 402, got {status1}")
        if len(attempts) < 2:
            raise AssertionError(f"Expected teardown retry after transient failure, got {len(attempts)} attempt(s)")
        if final_route is None or final_route.active:
            raise AssertionError("Route should be marked stopped once teardown succeeds")
        if status_after_stop != 404:
            raise AssertionError(f"Expected 404 after teardown stopped the route, got {status_after_stop}")
        return result


def _scenario_connect_roundtrip(out_dir: Path) -> dict[str, Any]:
    """Verify connectors preserve JSONC/existing user settings and write backups."""
    cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-verify")
    routes = [
        GatewayRoute(
            alias="coder",
            upstream_url="http://127.0.0.1:18000",
            model_id="Qwen/Qwen3-Coder",
            verified_tools=True,
        )
    ]
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        claude_path = home / ".claude" / "settings.json"
        claude_path.parent.mkdir(parents=True)
        claude_path.write_text(
            '// user comment\n{"permissions": {"allow": ["Bash(pytest)"]},\n}\n',
            encoding="utf-8",
        )
        oc_path = home / ".config" / "opencode" / "opencode.jsonc"
        oc_path.parent.mkdir(parents=True)
        oc_path.write_text(
            '{\n  // keep my custom provider\n  "theme": "nord",\n  "provider": {"custom": {"name": "Mine"}},\n}\n',
            encoding="utf-8",
        )
        codex_path = home / ".codex" / "config.toml"
        codex_path.parent.mkdir(parents=True)
        codex_path.write_text('model = "o3"\n', encoding="utf-8")

        res_claude = connect_client("claude-code", cfg, routes, apply=True, home=home)
        res_oc = connect_client("opencode", cfg, routes, apply=True, home=home)
        res_codex = connect_client("codex", cfg, routes, apply=True, home=home)

        claude_after = json.loads(claude_path.read_text(encoding="utf-8"))
        oc_after = json.loads(oc_path.read_text(encoding="utf-8"))
        codex_after = codex_path.read_text(encoding="utf-8")

        # Also verify corrupt file WITHOUT valid backup raises instead of silently wiping.
        broken_home = Path(tmp) / "broken"
        broken_claude = broken_home / ".claude" / "settings.json"
        broken_claude.parent.mkdir(parents=True)
        broken_claude.write_text("{not valid json at all", encoding="utf-8")
        refused_corrupt = False
        try:
            connect_client("claude-code", cfg, routes, apply=True, home=broken_home)
        except ValueError:
            refused_corrupt = True
        preserved_corrupt_text = broken_claude.read_text(encoding="utf-8")

        result = {
            "claude_preserved_permissions": claude_after.get("permissions"),
            "claude_backup_exists": claude_path.with_suffix(".json.bak").exists(),
            "opencode_target": str(res_oc.config_path.name if res_oc.config_path else ""),
            "opencode_preserved_theme": oc_after.get("theme"),
            "opencode_preserved_custom_provider": "custom" in (oc_after.get("provider") or {}),
            "opencode_backup_exists": oc_path.with_suffix(".jsonc.bak").exists(),
            "codex_preserved_model": 'model = "o3"' in codex_after,
            "codex_backup_exists": codex_path.with_suffix(".toml.bak").exists(),
            "refused_corrupt_without_wiping": refused_corrupt and preserved_corrupt_text == "{not valid json at all",
            "applied_paths": [str(p) for p in (res_claude.config_path, res_oc.config_path, res_codex.config_path)],
        }
        (out_dir / "connect_roundtrip.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if result["claude_preserved_permissions"] != {"allow": ["Bash(pytest)"]}:
            raise AssertionError(f"Claude permissions wiped: {claude_after}")
        if not result["opencode_preserved_custom_provider"] or result["opencode_preserved_theme"] != "nord":
            raise AssertionError(f"OpenCode JSONC settings wiped: {oc_after}")
        if result["opencode_target"] != "opencode.jsonc":
            raise AssertionError(f"Expected opencode.jsonc target, wrote {result['opencode_target']!r}")
        if not result["refused_corrupt_without_wiping"]:
            raise AssertionError("Corrupt config was silently overwritten instead of refusing")
        return result


async def _scenario_bench_ps(out_dir: Path) -> dict[str, Any]:
    """Run built-in async streaming benchmark against a live mock gateway and inspect SQLite telemetry."""
    from llm_launchpad.core.benchmark import run_streaming_benchmark_level
    from llm_launchpad.protocol.enums import BackendType
    from llm_launchpad.protocol.models import BenchmarkConfig

    async def _upstream_chat(request: web.Request) -> web.StreamResponse:
        await request.json()
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for token in ("one ", "two ", "three"):
            await resp.write(f"data: {json.dumps({'choices': [{'delta': {'content': token}}]})}\n\n".encode("utf-8"))
        await resp.write(
            f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 16, 'completion_tokens': 6}})}\n\n".encode(
                "utf-8"
            )
        )
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    with tempfile.TemporaryDirectory() as tmp:
        up_app = web.Application()
        up_app.router.add_post("/v1/chat/completions", _upstream_chat)
        up_runner = web.AppRunner(up_app)
        await up_runner.setup()
        up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
        await up_site.start()
        up_url = f"http://127.0.0.1:{_bound_port(up_site)}"

        store = GatewayStore(Path(tmp) / "gw.db")
        cfg = GatewayConfig(host="127.0.0.1", port=0, api_key="verify-key")
        store.upsert_route(
            GatewayRoute(
                alias="bench-model",
                upstream_url=up_url,
                model_id="Qwen3-8B",
                hourly_cost_usd=1.20,
                registered_at=time.time() - 300,
            )
        )
        gw = GatewayServer(cfg, store, budget_sweep_interval_seconds=None)
        gw_runner = web.AppRunner(gw.build_app())
        await gw_runner.setup()
        gw_site = web.TCPSite(gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        gw_url = f"http://127.0.0.1:{_bound_port(gw_site)}"

        try:
            bench_cfg = BenchmarkConfig(
                backend=BackendType.LLAMACPP,
                server_url=gw_url,
                model_name="bench-model",
                api_key="verify-key",
                concurrency=[2],
                request_count=5,
                input_tokens=32,
                output_tokens=16,
                hourly_cost_usd=1.20,
            )
            point = await run_streaming_benchmark_level(
                bench_cfg,
                concurrency=2,
                artifact_dir=out_dir / "bench_artifacts",
            )
        finally:
            await gw_runner.cleanup()
            await up_runner.cleanup()

        telemetry = store.telemetry("bench-model").to_dict()
        result = {
            "success": point.success,
            "request_count": point.metrics.get("request_count"),
            "output_tps": point.metrics.get("output_token_throughput"),
            "ledger_telemetry": telemetry,
        }
        _write_json(out_dir / "bench_ps.json", result)
        if not point.success or (point.metrics.get("request_count") or 0) < 4:
            raise AssertionError(f"Benchmark had failures: {result}")
        if telemetry["requests_total"] < 5 or telemetry["completion_tokens"] <= 0:
            raise AssertionError(f"Ledger missed benchmark traffic: {telemetry}")
        return result


async def run_scenarios(selected: list[str], out_dir: Path) -> dict[str, Any]:
    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    summary: dict[str, Any] = {"scenarios": {}, "passed": True}
    runners: dict[str, Any] = {
        "sse-anthropic": _scenario_sse_anthropic,
        "tunnel-heal": _scenario_tunnel_heal,
        "budget-kill": _scenario_budget_kill,
        "connect-roundtrip": _scenario_connect_roundtrip,
        "bench-ps": _scenario_bench_ps,
    }
    for name in selected:
        fn = runners[name]
        try:
            outcome = await fn(out_dir) if inspect.iscoroutinefunction(fn) else fn(out_dir)
            summary["scenarios"][name] = {"ok": True, "evidence": outcome}
        except Exception as exc:
            summary["passed"] = False
            summary["scenarios"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    _write_json(out_dir / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cold-start E2E verifier for the local gateway and connectors.")
    parser.add_argument(
        "--scenario",
        default="all",
        help=f"Comma-separated scenario names or 'all'. Choices: {', '.join(SCENARIO_MAP)}",
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/launchpad-gateway-evidence"))
    parser.add_argument("--list", action="store_true", help="Print scenario-to-code entry-point map and exit.")
    args = parser.parse_args(argv)

    if args.list:
        for name, desc in SCENARIO_MAP.items():
            print(f"{name:18s} -> {desc}")
        return 0

    selected = list(SCENARIO_MAP) if args.scenario == "all" else [s.strip() for s in args.scenario.split(",") if s.strip()]
    unknown = [s for s in selected if s not in SCENARIO_MAP]
    if unknown:
        print(f"Unknown scenario(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    summary = asyncio.run(run_scenarios(selected, args.out))
    for name, item in summary["scenarios"].items():
        status = "PASS" if item["ok"] else "FAIL"
        detail = "" if item["ok"] else f" — {item['error']}"
        print(f"[{status}] {name}{detail}")
    print(f"Evidence written to: {args.out}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

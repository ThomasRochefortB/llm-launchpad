"""Focused hardening tests for the gateway server, daemon, config, and route sync."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
from aiohttp import web
from typer.testing import CliRunner

from llm_launchpad.cli.main import app as cli_app
from llm_launchpad.core import connection_store
from llm_launchpad.gateway.config import (
    DEFAULT_CLIENT_MAX_SIZE,
    GatewayConfig,
    GatewayConfigError,
    ensure_gateway_config,
    load_gateway_config,
    record_gateway_process,
    save_gateway_config,
)
from llm_launchpad.gateway.daemon import (
    _is_zombie_process,
    _read_process_command,
    fetch_gateway_status,
    is_gateway_daemon_pid,
    is_pid_alive,
    main as daemon_main,
    probe_gateway_health,
    run_gateway_foreground,
    start_gateway_daemon,
    stop_gateway_daemon,
)
from llm_launchpad.gateway.server import GatewayServer, _SSEEventDecoder
from llm_launchpad.gateway.store import GatewayRoute, GatewayStore


class GatewaySSEDecoderTests(unittest.TestCase):
    def test_split_multibyte_utf8_event_is_decoded_without_replacement(self) -> None:
        event = json.dumps(
            {"choices": [{"delta": {"content": "héllo 🚀 世界"}}]}, ensure_ascii=False
        ).encode()
        frame = b"data: " + event + b"\n\n"
        # Split directly in the middle of a multibyte UTF-8 sequence.
        split_at = frame.index("🚀".encode()) + 2
        decoder = _SSEEventDecoder()
        events = decoder.feed(frame[:split_at]) + decoder.feed(frame[split_at:])
        events.extend(decoder.flush())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["choices"][0]["delta"]["content"], "héllo 🚀 世界")

    def test_flush_emits_trailing_line_without_newline_and_ignores_non_data(self) -> None:
        decoder = _SSEEventDecoder()
        self.assertEqual(decoder.feed(b": comment\n"), [])
        events = decoder.feed(b'data: {"usage": {"prompt_tokens": 3}}')
        self.assertEqual(events, [])
        events = decoder.flush()
        self.assertEqual(events, [{"usage": {"prompt_tokens": 3}}])
        self.assertEqual(decoder.flush(), [])

    def test_invalid_json_and_done_sentinel_are_skipped(self) -> None:
        decoder = _SSEEventDecoder()
        events = decoder.feed(
            b"data: [DONE]\n"
            b"data: {broken\n"
            b"data: [1, 2]\n"
            b'data: {"ok": true}\n'
        )
        self.assertEqual(events, [{"ok": True}])


class GatewayServerHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.store = GatewayStore(self.root / "gateway.db")
        self.cfg = GatewayConfig(host="127.0.0.1", port=0, api_key="gw-secret")
        self.upstream_mode = "normal"
        self.upstream_bodies: list[dict[str, object]] = []
        self._real_stream_response = web.StreamResponse

        async def _upstream_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            self.upstream_bodies.append(body)
            model = str(body.get("model") or "")
            if model == "disconnect":
                resp = self._real_stream_response(
                    status=200, headers={"Content-Type": "text/event-stream"}
                )
                await resp.prepare(request)
                first = {
                    "choices": [{"delta": {"content": "first"}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 4},
                }
                await resp.write(f"data: {json.dumps(first)}\n\n".encode())
                try:
                    for _index in range(200):
                        await asyncio.sleep(0.005)
                        await resp.write(
                            f"data: {json.dumps({'choices': [{'delta': {'content': 'x' * 32768}}]})}\n\n".encode()
                        )
                except (ConnectionResetError, asyncio.CancelledError):
                    return resp
                await resp.write_eof()
                return resp
            if body.get("stream"):
                resp = self._real_stream_response(
                    status=200, headers={"Content-Type": "text/event-stream"}
                )
                await resp.prepare(request)
                if model == "split":
                    text = "héllo 🚀 世界"
                    event = json.dumps(
                        {"choices": [{"delta": {"content": text}}]}, ensure_ascii=False
                    ).encode()
                    frame = b"data: " + event + b"\n\n"
                    usage = {
                        "choices": [],
                        "usage": {"prompt_tokens": 17, "completion_tokens": 9},
                    }
                    # Split inside the multi-byte UTF-8 encoding of the rocket.
                    split_at = frame.index("🚀".encode()) + 2
                    await resp.write(frame[:split_at])
                    await asyncio.sleep(0.02)
                    await resp.write(frame[split_at:])
                    await asyncio.sleep(0.02)
                    await resp.write(f"data: {json.dumps(usage)}\n\n".encode())
                    await resp.write(b"data: [DONE]\n\n")
                else:
                    chunks = [
                        {"choices": [{"delta": {"content": "pong"}}]},
                        {
                            "choices": [{"delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                        },
                    ]
                    for chunk in chunks:
                        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    await resp.write(b"data:")
                await resp.write_eof()
                return resp
            return web.json_response(
                {
                    "id": "cmpl-1",
                    "choices": [
                        {"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                }
            )

        up_app = web.Application(client_max_size=8 * 1024 * 1024)
        up_app.router.add_post("/v1/chat/completions", _upstream_chat)
        self.up_runner = web.AppRunner(up_app)
        await self.up_runner.setup()
        up_site = web.TCPSite(self.up_runner, "127.0.0.1", 0)
        await up_site.start()
        self.addAsyncCleanup(self.up_runner.cleanup)
        up_port = up_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.up_url = f"http://127.0.0.1:{up_port}"

        self.server = GatewayServer(
            self.cfg,
            self.store,
            budget_sweep_interval_seconds=None,
            cleanup_timeout_seconds=0.2,
        )
        self.gw_runner = web.AppRunner(self.server.build_app())
        await self.gw_runner.setup()
        gw_site = web.TCPSite(self.gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        self.addAsyncCleanup(self.gw_runner.cleanup)
        gw_port = gw_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.gw_url = f"http://127.0.0.1:{gw_port}"
        self.headers = {"Authorization": "Bearer gw-secret"}

    def _add_route(self, alias: str = "coder", **overrides: object) -> None:
        values: dict[str, object] = {
            "alias": alias,
            "provider": "vast",
            "backend": "vllm",
            "upstream_url": self.up_url,
            "model_id": alias,
        }
        values.update(overrides)
        self.store.upsert_route(GatewayRoute(**values))  # type: ignore[arg-type]

    async def test_large_body_over_one_mebibyte_is_not_rejected(self) -> None:
        self._add_route()
        big = "A" * (2 * 1024 * 1024)
        payload = {"model": "coder", "messages": [{"role": "user", "content": big}]}
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.gw_url}/v1/chat/completions",
                headers=self.headers,
                json=payload,
            ) as resp:
                self.assertEqual(resp.status, 200)
        self.assertEqual(len(self.upstream_bodies[-1]["messages"][0]["content"]), len(big))  # ty: ignore[not-subscriptable]

    async def test_client_max_size_is_configurable_and_default_is_64_mib(self) -> None:
        self.assertEqual(self.server.client_max_size, DEFAULT_CLIENT_MAX_SIZE)
        self.assertEqual(self.server.client_max_size, 64 * 1024 * 1024)
        limited = GatewayServer(
            self.cfg,
            self.store,
            budget_sweep_interval_seconds=None,
            client_max_size=1024,
        )
        runner = web.AppRunner(limited.build_app())
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    headers=self.headers,
                    data=b"x" * 2048,
                ) as resp:
                    self.assertEqual(resp.status, 413)
        finally:
            await runner.cleanup()

    async def test_split_multibyte_utf8_streams_preserve_text_for_all_protocols(self) -> None:
        self._add_route("split")
        async with aiohttp.ClientSession() as session:
            # OpenAI raw pass-through plus telemetry token accounting from split frames.
            async with session.post(
                f"{self.gw_url}/v1/chat/completions",
                headers=self.headers,
                json={"model": "split", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            ) as resp:
                self.assertEqual(resp.status, 200)
                raw = await resp.content.read()
                self.assertIn("héllo 🚀 世界".encode(), raw)
                self.assertNotIn("�".encode(), raw)

            # Responses streaming translates the split event and counts usage.
            async with session.post(
                f"{self.gw_url}/v1/responses",
                headers=self.headers,
                json={"model": "split", "input": "hi", "stream": True},
            ) as resp:
                self.assertEqual(resp.status, 200)
                body = await resp.text()
            deltas = [
                json.loads(line[6:])["delta"]
                for line in body.splitlines()
                if line.startswith("data: ")
                and json.loads(line[6:]).get("type") == "response.output_text.delta"
            ]
            self.assertEqual("".join(deltas), "héllo 🚀 世界")
            self.assertNotIn("\ufffd", body)

            # Anthropic streaming translates the split event and counts usage.
            async with session.post(
                f"{self.gw_url}/v1/messages",
                headers={"x-api-key": "gw-secret"},
                json={
                    "model": "split",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ) as resp:
                self.assertEqual(resp.status, 200)
                body = await resp.text()
            deltas = [
                json.loads(line[6:])["delta"]["text"]
                for line in body.splitlines()
                if line.startswith("data: ")
                and json.loads(line[6:]).get("type") == "content_block_delta"
                and json.loads(line[6:])["delta"].get("type") == "text_delta"
            ]
            self.assertEqual("".join(deltas), "héllo 🚀 世界")
            self.assertNotIn("\ufffd", body)

        tel = self.store.telemetry("split")
        self.assertEqual(tel.requests_total, 3)
        self.assertEqual(tel.prompt_tokens, 51)
        self.assertEqual(tel.completion_tokens, 27)

    async def test_streaming_records_telemetry_when_client_disconnect_write_fails(self) -> None:
        self._add_route("disconnect")
        real_stream_response = web.StreamResponse

        class _FailSecondWriteResponse(real_stream_response):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)  # type: ignore[arg-type]
                self._writes = 0

            async def write(self, data: bytes) -> None:  # ty: ignore[incompatible-method-override]
                self._writes += 1
                if self._writes >= 2:
                    raise ConnectionResetError("simulated client disconnect")
                await super().write(data)

        async with aiohttp.ClientSession() as session:
            with patch(
                "llm_launchpad.gateway.server.web.StreamResponse",
                _FailSecondWriteResponse,
            ):
                with self.assertRaises(aiohttp.ClientError):
                    async with session.post(
                        f"{self.gw_url}/v1/chat/completions",
                        headers=self.headers,
                        json={
                            "model": "disconnect",
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    ) as resp:
                        await resp.read()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            tel = self.store.telemetry("disconnect")
            if tel.requests_total >= 1:
                break
            await asyncio.sleep(0.02)
        tel = self.store.telemetry("disconnect")
        self.assertGreaterEqual(tel.requests_total, 1)
        self.assertEqual(tel.requests_failed, 1)
        self.assertEqual(tel.prompt_tokens, 11)
        self.assertEqual(tel.completion_tokens, 4)

    async def test_responses_and_anthropic_disconnect_record_partial_usage(self) -> None:
        self._add_route("disconnect")
        real_stream_response = web.StreamResponse

        class _FailThirdWriteResponse(real_stream_response):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)  # type: ignore[arg-type]
                self._writes = 0

            async def write(self, data: bytes) -> None:  # ty: ignore[incompatible-method-override]
                self._writes += 1
                if self._writes >= 3:
                    raise ConnectionResetError("simulated client disconnect")
                await super().write(data)

        for protocol, path, payload, headers in (
            (
                "responses",
                "/v1/responses",
                {"model": "disconnect", "input": "hi", "stream": True},
                self.headers,
            ),
            (
                "anthropic",
                "/v1/messages",
                {
                    "model": "disconnect",
                    "max_tokens": 32,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                {"x-api-key": "gw-secret"},
            ),
        ):
            before = self.store.telemetry("disconnect").requests_total
            async with aiohttp.ClientSession() as session:
                with patch(
                    "llm_launchpad.gateway.server.web.StreamResponse",
                    _FailThirdWriteResponse,
                ):
                    try:
                        async with session.post(
                            f"{self.gw_url}{path}", headers=headers, json=payload
                        ) as resp:
                            await resp.read()
                    except aiohttp.ClientError:
                        pass
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if self.store.telemetry("disconnect").requests_total > before:
                    break
                await asyncio.sleep(0.02)
            self.assertGreater(self.store.telemetry("disconnect").requests_total, before, protocol)

    async def test_upstream_stream_abort_records_accumulated_usage(self) -> None:
        self._add_route("abort")
        original = self._real_stream_response

        async def _aborting_chat(request: web.Request) -> web.StreamResponse:
            await request.json()
            resp = original(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            event = {
                "choices": [{"delta": {"content": "partial"}}],
                "usage": {"prompt_tokens": 13, "completion_tokens": 6},
            }
            await resp.write(f"data: {json.dumps(event)}\n\n".encode())
            await asyncio.sleep(0.05)
            transport = request.transport
            if transport is not None:
                transport.abort()
            return resp

        abort_app = web.Application()
        abort_app.router.add_post("/v1/chat/completions", _aborting_chat)
        abort_runner = web.AppRunner(abort_app)
        await abort_runner.setup()
        abort_site = web.TCPSite(abort_runner, "127.0.0.1", 0)
        await abort_site.start()
        self.addAsyncCleanup(abort_runner.cleanup)
        abort_port = abort_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.store.upsert_route(
            GatewayRoute(
                alias="abort",
                upstream_url=f"http://127.0.0.1:{abort_port}",
                model_id="abort",
            )
        )
        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(
                    f"{self.gw_url}/v1/chat/completions",
                    headers=self.headers,
                    json={
                        "model": "abort",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                ) as resp:
                    await resp.read()
            except aiohttp.ClientError:
                pass
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            tel = self.store.telemetry("abort")
            if tel.requests_total >= 1:
                break
            await asyncio.sleep(0.02)
        tel = self.store.telemetry("abort")
        self.assertGreaterEqual(tel.requests_total, 1)
        self.assertEqual(tel.prompt_tokens, 13)
        self.assertEqual(tel.completion_tokens, 6)
        self.assertEqual(tel.requests_failed, 1)

    async def test_control_crud_and_status(self) -> None:
        async with aiohttp.ClientSession() as session:
            # Unauthorized control/API requests are rejected.
            async with session.get(f"{self.gw_url}/_launchpad/status") as resp:
                self.assertEqual(resp.status, 401)

            # Invalid JSON and missing fields produce clear 400s.
            async with session.post(
                f"{self.gw_url}/_launchpad/routes",
                headers=self.headers,
                data=b"{broken",
            ) as resp:
                self.assertEqual(resp.status, 400)
            async with session.post(
                f"{self.gw_url}/_launchpad/routes",
                headers=self.headers,
                json={"alias": "only-alias"},
            ) as resp:
                self.assertEqual(resp.status, 400)

            # Create route with all optional fields.
            async with session.post(
                f"{self.gw_url}/_launchpad/routes",
                headers=self.headers,
                json={
                    "alias": "managed",
                    "upstream_url": self.up_url,
                    "model_id": "managed-m",
                    "provider": "vast",
                    "backend": "vllm",
                    "max_spend_usd": 4.5,
                    "idle_shutdown_seconds": 90,
                    "fallback_aliases": ["fb-a", "fb-b"],
                    "verified_tools": True,
                    "verified_vision": True,
                    "reasoning_enabled": True,
                },
            ) as resp:
                self.assertEqual(resp.status, 201)
                created = await resp.json()
                self.assertEqual(created["alias"], "managed")
                self.assertEqual(created["fallback_aliases"], ["fb-a", "fb-b"])

            # Status lists the route and its telemetry.
            async with session.get(f"{self.gw_url}/_launchpad/status", headers=self.headers) as resp:
                self.assertEqual(resp.status, 200)
                status = await resp.json()
                self.assertEqual(status["routes"][0]["alias"], "managed")
                self.assertEqual(status["routes"][0]["telemetry"]["requests_total"], 0)

            # Alias CRUD validation and deletion.
            async with session.post(
                f"{self.gw_url}/_launchpad/aliases",
                headers=self.headers,
                json={"alias": "bad", "target": ""},
            ) as resp:
                self.assertEqual(resp.status, 400)
            async with session.post(
                f"{self.gw_url}/_launchpad/aliases",
                headers=self.headers,
                json={"alias": "role", "target": "managed", "fallback_aliases": ["fb-a"]},
            ) as resp:
                self.assertEqual(resp.status, 201)
                alias = await resp.json()
                self.assertEqual(alias["fallback_aliases"], ["fb-a"])
            async with session.get(f"{self.gw_url}/_launchpad/aliases", headers=self.headers) as resp:
                self.assertEqual((await resp.json())["aliases"][0]["alias"], "role")
            async with session.get(f"{self.gw_url}/v1/models", headers=self.headers) as resp:
                ids = {item["id"] for item in (await resp.json())["data"]}
                self.assertIn("managed", ids)
                self.assertIn("role", ids)

            # Delete route/alias and verify 404s on second delete.
            async with session.delete(
                f"{self.gw_url}/_launchpad/routes/managed", headers=self.headers
            ) as resp:
                self.assertEqual(resp.status, 200)
            async with session.delete(
                f"{self.gw_url}/_launchpad/routes/managed", headers=self.headers
            ) as resp:
                self.assertEqual(resp.status, 404)
            async with session.delete(
                f"{self.gw_url}/_launchpad/aliases/role", headers=self.headers
            ) as resp:
                self.assertEqual(resp.status, 200)
            async with session.delete(
                f"{self.gw_url}/_launchpad/aliases/role", headers=self.headers
            ) as resp:
                self.assertEqual(resp.status, 404)

    async def test_streaming_telemetry_failure_is_logged_and_does_not_mask_response(self) -> None:
        self._add_route("coder")
        async with aiohttp.ClientSession() as session:
            with (
                patch.object(
                    self.store, "record_request", side_effect=RuntimeError("sqlite busy")
                ),
                patch("llm_launchpad.gateway.server.log_exception") as log_exception,
            ):
                for path, headers, payload in (
                    (
                        "/v1/chat/completions",
                        self.headers,
                        {
                            "model": "coder",
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    ),
                    (
                        "/v1/responses",
                        self.headers,
                        {"model": "coder", "input": "hi", "stream": True},
                    ),
                    (
                        "/v1/messages",
                        {"x-api-key": "gw-secret"},
                        {
                            "model": "coder",
                            "max_tokens": 32,
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    ),
                ):
                    async with session.post(
                        f"{self.gw_url}{path}",
                        headers=headers,
                        json=payload,
                    ) as resp:
                        self.assertEqual(resp.status, 200, path)
                        await resp.read()
            self.assertEqual(log_exception.call_count, 3)
            for call in log_exception.call_args_list:
                self.assertIn("Failed to record streaming telemetry", call.args[0])

    async def test_cleanup_bounds_stubborn_teardown_tasks_and_sweeper(self) -> None:
        server = GatewayServer(
            self.cfg,
            self.store,
            budget_sweep_interval_seconds=0.05,
            cleanup_timeout_seconds=0.1,
        )
        app = server.build_app()
        await server._on_startup(app)
        self.assertIsNotNone(server._session)
        self.assertIsNotNone(server._budget_sweeper_task)
        cancelled = asyncio.Event()

        async def _stubborn() -> None:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                await asyncio.sleep(30)

        task = asyncio.create_task(_stubborn())
        server._teardown_tasks["stubborn"] = task
        started = time.monotonic()
        try:
            await server._on_cleanup(app)
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 1.5)
            self.assertTrue(cancelled.is_set())
            self.assertIsNone(server._session)
            self.assertIsNone(server._budget_sweeper_task)
            self.assertEqual(server._teardown_tasks, {})
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


class GatewayDaemonHardeningTests(unittest.TestCase):
    def test_is_pid_alive_edge_cases(self) -> None:
        self.assertFalse(is_pid_alive(None))
        self.assertFalse(is_pid_alive(0))
        self.assertFalse(is_pid_alive(-4))
        with patch("llm_launchpad.gateway.daemon.os.kill", side_effect=ProcessLookupError):
            self.assertFalse(is_pid_alive(123))
        with patch("llm_launchpad.gateway.daemon.os.kill", side_effect=PermissionError):
            self.assertTrue(is_pid_alive(123))
        with patch("llm_launchpad.gateway.daemon.os.kill", side_effect=OSError("nope")):
            self.assertFalse(is_pid_alive(123))
        with patch("llm_launchpad.gateway.daemon.os.kill"):
            self.assertTrue(is_pid_alive(123))

    def test_process_command_and_identity_detection(self) -> None:
        with (
            patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
            patch(
                "llm_launchpad.gateway.daemon._read_process_command",
                return_value=f"{sys.executable} -m llm_launchpad.gateway.daemon --port 4100",
            ),
        ):
            self.assertTrue(is_gateway_daemon_pid(123))
        with (
            patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
            patch(
                "llm_launchpad.gateway.daemon._read_process_command",
                return_value="/usr/bin/sleep 30",
            ),
        ):
            self.assertFalse(is_gateway_daemon_pid(123))
        with (
            patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
            patch("llm_launchpad.gateway.daemon._read_process_command", return_value=None),
        ):
            self.assertFalse(is_gateway_daemon_pid(123))
        with patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=False):
            self.assertFalse(is_gateway_daemon_pid(123))

        with tempfile.TemporaryDirectory() as tmp:
            cmd_path = Path(tmp) / "cmdline"
            cmd_path.write_bytes(b"python\x00-m\x00llm_launchpad.gateway.daemon\x00")
            with patch(
                "llm_launchpad.gateway.daemon.Path",
                side_effect=lambda value: cmd_path if str(value).startswith("/proc/") else Path(value),
            ):
                self.assertIn("llm_launchpad.gateway.daemon", _read_process_command(42) or "")
            good = subprocess.CompletedProcess(["ps"], 0, stdout="python -m llm_launchpad.gateway.daemon\n")
            with (
                patch("llm_launchpad.gateway.daemon.Path", side_effect=lambda value: Path(value)),
                patch("subprocess.run", return_value=good) as run,
            ):
                self.assertIn("llm_launchpad.gateway.daemon", _read_process_command(42) or "")
                self.assertIn("-ww", run.call_args.args[0])
            bad = subprocess.CompletedProcess(["ps"], 1, stdout="")
            with (
                patch("llm_launchpad.gateway.daemon.Path", side_effect=lambda value: Path(value)),
                patch("subprocess.run", return_value=bad),
            ):
                self.assertIsNone(_read_process_command(42))
            with (
                patch("llm_launchpad.gateway.daemon.Path", side_effect=lambda value: Path(value)),
                patch("subprocess.run", side_effect=OSError("no ps")),
            ):
                self.assertIsNone(_read_process_command(42))

    def test_foreground_cli_process_identity_is_recognized(self) -> None:
        foreground_commands = (
            f"{sys.executable} -m llm_launchpad.cli.main proxy start --foreground",
            "/opt/homebrew/bin/launchpad proxy start --foreground",
            "/usr/local/bin/llm-launchpad proxy start -f",
        )
        for command in foreground_commands:
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value=command,
                ),
            ):
                self.assertTrue(is_gateway_daemon_pid(123), command)
        for command in (
            "python -m llm_launchpad.cli.main proxy status",
            "python -m llm_launchpad.cli.main connect",
            "/usr/bin/sleep 30",
        ):
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value=command,
                ),
            ):
                self.assertFalse(is_gateway_daemon_pid(123), command)

    def test_stop_foreground_cli_gateway_clears_pid_and_returns_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            record_gateway_process(
                GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k"),
                pid=4444,
                path=path,
            )
            alive = True

            def _kill(pid: int, sig: int) -> None:
                nonlocal alive
                self.assertEqual(pid, 4444)
                self.assertEqual(sig, signal.SIGTERM)
                alive = False

            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", side_effect=lambda _pid: alive),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value=f"{sys.executable} -m llm_launchpad.cli.main proxy start --foreground",
                ),
                patch("llm_launchpad.gateway.daemon.os.kill", side_effect=_kill),
            ):
                self.assertTrue(stop_gateway_daemon(config_path=path, wait_seconds=1.0))
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertIsNone(loaded.pid)

    def test_stop_indeterminate_command_inspection_preserves_live_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            record_gateway_process(
                GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k"),
                pid=4545,
                path=path,
            )
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch("llm_launchpad.gateway.daemon._read_process_command", return_value=None),
                patch("llm_launchpad.gateway.daemon.os.kill") as kill,
                patch("llm_launchpad.gateway.daemon.log_debug") as log_debug,
            ):
                self.assertFalse(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            kill.assert_not_called()
            log_debug.assert_called_once()
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertEqual(loaded.pid, 4545)

            # A failure to run ps is also indeterminate and must preserve the live PID.
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch("llm_launchpad.gateway.daemon.Path", side_effect=lambda value: Path(value)),
                patch("subprocess.run", side_effect=OSError("ps unavailable")),
                patch("llm_launchpad.gateway.daemon.os.kill") as kill,
            ):
                self.assertFalse(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            kill.assert_not_called()
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertEqual(loaded.pid, 4545)

    def test_zombie_process_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stat_path = Path(tmp) / "stat"
            stat_path.write_text("123 (python) Z 1 2 3\n", encoding="utf-8")
            with patch(
                "llm_launchpad.gateway.daemon.Path",
                side_effect=lambda value: stat_path if str(value).startswith("/proc/") else Path(value),
            ):
                self.assertTrue(_is_zombie_process(123))
            stat_path.write_text("123 (python) S 1 2 3\n", encoding="utf-8")
            with patch(
                "llm_launchpad.gateway.daemon.Path",
                side_effect=lambda value: stat_path if str(value).startswith("/proc/") else Path(value),
            ):
                self.assertFalse(_is_zombie_process(123))
        zombie = subprocess.CompletedProcess(["ps"], 0, stdout="Z+\n")
        with (
            patch("llm_launchpad.gateway.daemon.Path", side_effect=lambda value: Path(value)),
            patch("subprocess.run", return_value=zombie),
        ):
            self.assertTrue(_is_zombie_process(123))
        running = subprocess.CompletedProcess(["ps"], 0, stdout="S+\n")
        with (
            patch("llm_launchpad.gateway.daemon.Path", side_effect=lambda value: Path(value)),
            patch("subprocess.run", return_value=running),
        ):
            self.assertFalse(_is_zombie_process(123))
        with (
            patch("llm_launchpad.gateway.daemon.Path", side_effect=lambda value: Path(value)),
            patch("subprocess.run", side_effect=OSError("no ps")),
        ):
            self.assertFalse(_is_zombie_process(123))

    def test_probe_and_fetch_helpers(self) -> None:
        cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="key")
        ok_health = MagicMock(status_code=200)
        ok_health.json.return_value = {"status": "ok", "active_routes": 2}
        with patch("llm_launchpad.gateway.daemon.requests.get", return_value=ok_health) as get:
            self.assertEqual(probe_gateway_health(cfg, timeout=0.5), {"status": "ok", "active_routes": 2})
            self.assertEqual(get.call_args.args[0], "http://127.0.0.1:4100/_launchpad/health")
            self.assertFalse(get.call_args.kwargs["allow_redirects"])

        bad_payload = MagicMock(status_code=200)
        bad_payload.json.return_value = ["not", "a", "dict"]
        with patch("llm_launchpad.gateway.daemon.requests.get", return_value=bad_payload):
            self.assertIsNone(probe_gateway_health(cfg))
        non_ok = MagicMock(status_code=503)
        with patch("llm_launchpad.gateway.daemon.requests.get", return_value=non_ok):
            self.assertIsNone(probe_gateway_health(cfg))
        with patch("llm_launchpad.gateway.daemon.requests.get", side_effect=OSError("down")):
            self.assertIsNone(probe_gateway_health(cfg))

        ok_status = MagicMock(status_code=200)
        ok_status.json.return_value = {"routes": []}
        with patch("llm_launchpad.gateway.daemon.requests.get", return_value=ok_status) as get:
            self.assertEqual(fetch_gateway_status(cfg, timeout=3.0), {"routes": []})
            self.assertEqual(get.call_args.args[0], "http://127.0.0.1:4100/_launchpad/status")
            self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer key"})
        no_key = GatewayConfig(host="127.0.0.1", port=4100, api_key="")
        with patch("llm_launchpad.gateway.daemon.requests.get", return_value=ok_status) as get:
            fetch_gateway_status(no_key)
            self.assertEqual(get.call_args.kwargs["headers"], {})
        with patch("llm_launchpad.gateway.daemon.requests.get", return_value=MagicMock(status_code=401)):
            self.assertIsNone(fetch_gateway_status(cfg))
        with patch("llm_launchpad.gateway.daemon.requests.get", side_effect=OSError("down")):
            self.assertIsNone(fetch_gateway_status(cfg))

    def test_stop_missing_or_dead_pid_clears_stale_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            self.assertFalse(stop_gateway_daemon(config_path=path))
            cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
            save_gateway_config(cfg, path)
            self.assertFalse(stop_gateway_daemon(config_path=path))
            record_gateway_process(cfg, pid=99999, path=path)
            with patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=False):
                self.assertFalse(stop_gateway_daemon(config_path=path))
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertIsNone(loaded.pid)

    def test_stop_refuses_unrelated_recycled_pid_without_killing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            cfg = record_gateway_process(
                GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k"),
                pid=4242,
                path=path,
            )
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value="/usr/bin/unrelated --server",
                ),
                patch("llm_launchpad.gateway.daemon.os.kill") as kill,
                patch("llm_launchpad.gateway.daemon.log_debug") as log_debug,
            ):
                self.assertFalse(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            kill.assert_not_called()
            log_debug.assert_called_once()
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertIsNone(loaded.pid)
            self.assertEqual(loaded.api_key, cfg.api_key)

    def test_stop_sigterm_graceful_clears_pid_and_returns_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            record_gateway_process(
                GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k"),
                pid=5555,
                path=path,
            )
            alive = True

            def _kill(pid: int, sig: int) -> None:
                nonlocal alive
                self.assertEqual(pid, 5555)
                self.assertEqual(sig, signal.SIGTERM)
                alive = False

            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", side_effect=lambda _pid: alive),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value="python -m llm_launchpad.gateway.daemon",
                ),
                patch("llm_launchpad.gateway.daemon.os.kill", side_effect=_kill) as kill,
            ):
                self.assertTrue(stop_gateway_daemon(config_path=path, wait_seconds=1.0))
            self.assertEqual(kill.call_count, 1)
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertIsNone(loaded.pid)

    def test_stop_escalates_to_sigkill_and_keeps_pid_if_still_alive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            record_gateway_process(
                GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k"),
                pid=6666,
                path=path,
            )
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value="python -m llm_launchpad.gateway.daemon",
                ),
                patch("llm_launchpad.gateway.daemon._wait_for_pid_exit", return_value=False),
                patch("llm_launchpad.gateway.daemon.os.kill") as kill,
            ):
                self.assertFalse(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            self.assertEqual(
                [call.args[1] for call in kill.call_args_list],
                [signal.SIGTERM, signal.SIGKILL],
            )
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertEqual(loaded.pid, 6666)

    def test_stop_sigkill_success_clears_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            record_gateway_process(
                GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k"),
                pid=7777,
                path=path,
            )
            alive = True

            def _kill(pid: int, sig: int) -> None:
                nonlocal alive
                if sig == signal.SIGKILL:
                    alive = False

            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", side_effect=lambda _pid: alive),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value="python -m llm_launchpad.gateway.daemon",
                ),
                patch("llm_launchpad.gateway.daemon._wait_for_pid_exit", side_effect=[False, True]),
                patch("llm_launchpad.gateway.daemon.os.kill", side_effect=_kill) as kill,
            ):
                self.assertTrue(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            self.assertEqual(
                [call.args[1] for call in kill.call_args_list],
                [signal.SIGTERM, signal.SIGKILL],
            )
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertIsNone(loaded.pid)

    def test_stop_handles_process_exit_and_sigkill_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
            record_gateway_process(cfg, pid=1111, path=path)
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value="python -m llm_launchpad.gateway.daemon",
                ),
                patch(
                    "llm_launchpad.gateway.daemon.os.kill",
                    side_effect=ProcessLookupError,
                ),
            ):
                self.assertFalse(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertIsNone(loaded.pid)

            # SIGKILL finds the process already gone: consider it exited.
            record_gateway_process(cfg, pid=2222, path=path)
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value="python -m llm_launchpad.gateway.daemon",
                ),
                patch("llm_launchpad.gateway.daemon._wait_for_pid_exit", side_effect=[False, True]),
                patch(
                    "llm_launchpad.gateway.daemon.os.kill",
                    side_effect=[None, ProcessLookupError],
                ),
            ):
                self.assertTrue(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertIsNone(loaded.pid)

            # A permission error on SIGKILL leaves the PID record intact.
            record_gateway_process(cfg, pid=3333, path=path)
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value="python -m llm_launchpad.gateway.daemon",
                ),
                patch("llm_launchpad.gateway.daemon._wait_for_pid_exit", return_value=False),
                patch(
                    "llm_launchpad.gateway.daemon.os.kill",
                    side_effect=[None, OSError("denied")],
                ),
            ):
                self.assertFalse(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertEqual(loaded.pid, 3333)

    def test_start_gateway_daemon_rejects_remote_host_without_ack(self) -> None:
        with (
            patch("llm_launchpad.gateway.daemon.ensure_gateway_config") as ensure,
            self.assertRaises(ValueError),
        ):
            start_gateway_daemon(host="0.0.0.0", allow_remote=False)
        ensure.assert_not_called()

    def test_stop_sigterm_oserror_keeps_pid_and_returns_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            record_gateway_process(
                GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k"),
                pid=8888,
                path=path,
            )
            with (
                patch("llm_launchpad.gateway.daemon.is_pid_alive", return_value=True),
                patch(
                    "llm_launchpad.gateway.daemon._read_process_command",
                    return_value="python -m llm_launchpad.gateway.daemon",
                ),
                patch("llm_launchpad.gateway.daemon.os.kill", side_effect=OSError("denied")),
            ):
                self.assertFalse(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertEqual(loaded.pid, 8888)

    def test_stop_real_process_identity_and_sigkill_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")

            # An unrelated process with the recycled PID must be left running.
            unrelated = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                record_gateway_process(cfg, pid=unrelated.pid, path=path)
                self.assertFalse(stop_gateway_daemon(config_path=path, wait_seconds=0.1))
                self.assertIsNone(unrelated.poll())
            finally:
                unrelated.kill()
                unrelated.wait(timeout=5)

            # A matching daemon-like process that ignores SIGTERM is escalated to SIGKILL.
            stubborn = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
                    "llm_launchpad.gateway.daemon",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                record_gateway_process(cfg, pid=stubborn.pid, path=path)
                self.assertTrue(stop_gateway_daemon(config_path=path, wait_seconds=0.2))
                self.assertIsNotNone(stubborn.poll())
            finally:
                if stubborn.poll() is None:
                    stubborn.kill()
                    stubborn.wait(timeout=5)
            loaded = load_gateway_config(path)
            assert loaded is not None
            self.assertIsNone(loaded.pid)

    def test_start_gateway_daemon_returns_existing_when_healthy(self) -> None:
        cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
        with (
            patch("llm_launchpad.gateway.daemon.ensure_gateway_config", return_value=cfg),
            patch("llm_launchpad.gateway.daemon.probe_gateway_health", return_value={"status": "ok"}),
            patch("llm_launchpad.gateway.daemon.subprocess.Popen") as popen,
        ):
            self.assertEqual(start_gateway_daemon(), cfg)
        popen.assert_not_called()

    def test_start_gateway_daemon_spawns_detached_and_records_pid(self) -> None:
        cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "logs" / "gateway.log"
            proc = MagicMock(pid=4321)
            proc.poll.return_value = None
            loaded = GatewayConfig(
                host="127.0.0.1", port=4100, api_key="llp-k", pid=4321, started_at=1.0
            )
            cfg_path = Path(tmp) / "gateway.json"
            db_path = Path(tmp) / "gateway.db"
            with (
                patch("llm_launchpad.gateway.daemon.ensure_gateway_config", return_value=cfg),
                patch(
                    "llm_launchpad.gateway.daemon.probe_gateway_health",
                    side_effect=[None, {"status": "ok"}],
                ),
                patch("llm_launchpad.gateway.daemon.subprocess.Popen", return_value=proc) as popen,
                patch("llm_launchpad.gateway.daemon.load_gateway_config", return_value=loaded),
                patch("llm_launchpad.gateway.daemon.GATEWAY_LOG_PATH", log_path),
            ):
                result = start_gateway_daemon(
                    config_path=cfg_path,
                    db_path=db_path,
                    allow_remote=True,
                    wait_seconds=1.0,
                )
            self.assertEqual(result, loaded)
            cmd = popen.call_args.args[0]
            self.assertIn("llm_launchpad.gateway.daemon", cmd)
            self.assertIn("--allow-remote", cmd)
            self.assertIn(str(cfg_path), cmd)
            self.assertIn(str(db_path), cmd)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            self.assertTrue(log_path.exists())

    def test_start_gateway_daemon_records_pid_when_config_lacks_it(self) -> None:
        cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
        loaded = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
        recorded = GatewayConfig(
            host="127.0.0.1", port=4100, api_key="llp-k", pid=2468, started_at=2.0
        )
        proc = MagicMock(pid=2468)
        proc.poll.return_value = None
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("llm_launchpad.gateway.daemon.ensure_gateway_config", return_value=cfg),
                patch(
                    "llm_launchpad.gateway.daemon.probe_gateway_health",
                    side_effect=[None, {"status": "ok"}],
                ),
                patch("llm_launchpad.gateway.daemon.subprocess.Popen", return_value=proc),
                patch("llm_launchpad.gateway.daemon.load_gateway_config", return_value=loaded),
                patch(
                    "llm_launchpad.gateway.daemon.record_gateway_process", return_value=recorded
                ) as record,
                patch("llm_launchpad.gateway.daemon.GATEWAY_LOG_PATH", Path(tmp) / "gateway.log"),
            ):
                result = start_gateway_daemon(wait_seconds=1.0)
        self.assertEqual(result, recorded)
        self.assertEqual(record.call_args.kwargs["pid"], 2468)

    def test_start_gateway_daemon_raises_when_child_exits(self) -> None:
        cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
        proc = MagicMock(pid=1357)
        proc.poll.return_value = 1
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "gateway.log"
            with (
                patch("llm_launchpad.gateway.daemon.ensure_gateway_config", return_value=cfg),
                patch("llm_launchpad.gateway.daemon.probe_gateway_health", return_value=None),
                patch("llm_launchpad.gateway.daemon.subprocess.Popen", return_value=proc),
                patch("llm_launchpad.gateway.daemon.GATEWAY_LOG_PATH", log_path),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    start_gateway_daemon(wait_seconds=1.0)
            self.assertIn("failed to start", str(ctx.exception))
            self.assertIn(str(log_path), str(ctx.exception))

    def test_foreground_runs_until_signal_and_clears_pid(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
                recorded = GatewayConfig(
                    host="127.0.0.1", port=4100, api_key="llp-k", pid=os.getpid(), started_at=1.0
                )
                runner = MagicMock()
                runner.setup = AsyncMock()
                runner.cleanup = AsyncMock()
                site = MagicMock()
                site.start = AsyncMock()
                server = MagicMock()
                server.build_app.return_value = MagicMock()
                store = MagicMock()
                loop = asyncio.get_running_loop()
                with (
                    patch("llm_launchpad.gateway.daemon.ensure_gateway_config", return_value=cfg),
                    patch(
                        "llm_launchpad.gateway.daemon.record_gateway_process",
                        side_effect=[recorded, cfg],
                    ) as record,
                    patch("llm_launchpad.gateway.daemon.GatewayStore", return_value=store),
                    patch("llm_launchpad.gateway.daemon.GatewayServer", return_value=server),
                    patch("llm_launchpad.gateway.daemon.web.AppRunner", return_value=runner),
                    patch("llm_launchpad.gateway.daemon.web.TCPSite", return_value=site),
                    patch.object(
                        loop,
                        "add_signal_handler",
                        side_effect=lambda _sig, callback: callback(),
                    ) as add_handler,
                    patch(
                        "llm_launchpad.engines.spec.load_launchpad_manifest",
                        side_effect=RuntimeError("bad manifest"),
                    ),
                ):
                    await run_gateway_foreground(
                        host="127.0.0.1", port=4100, config_path=Path(tmp) / "gateway.json"
                    )
                self.assertEqual(add_handler.call_count, 2)
                record.assert_any_call(cfg, pid=os.getpid(), path=Path(tmp) / "gateway.json")
                record.assert_any_call(recorded, pid=None, path=Path(tmp) / "gateway.json")
                runner.setup.assert_awaited_once()
                site.start.assert_awaited_once()
                runner.cleanup.assert_awaited_once()
                store.sync_from_connection_store.assert_called_once()

        asyncio.run(_run())

    def test_foreground_clears_pid_when_server_setup_fails(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
                recorded = GatewayConfig(
                    host="127.0.0.1", port=4100, api_key="llp-k", pid=os.getpid(), started_at=1.0
                )
                runner = MagicMock()
                runner.setup = AsyncMock()
                runner.cleanup = AsyncMock()
                site = MagicMock()
                site.start = AsyncMock(side_effect=OSError("port in use"))
                server = MagicMock()
                server.build_app.return_value = MagicMock()
                with (
                    patch("llm_launchpad.gateway.daemon.ensure_gateway_config", return_value=cfg),
                    patch(
                        "llm_launchpad.gateway.daemon.record_gateway_process",
                        side_effect=[recorded, cfg],
                    ) as record,
                    patch("llm_launchpad.gateway.daemon.GatewayStore", return_value=MagicMock()),
                    patch("llm_launchpad.gateway.daemon.GatewayServer", return_value=server),
                    patch("llm_launchpad.gateway.daemon.web.AppRunner", return_value=runner),
                    patch("llm_launchpad.gateway.daemon.web.TCPSite", return_value=site),
                ):
                    with self.assertRaises(OSError):
                        await run_gateway_foreground(
                            host="127.0.0.1", port=4100, config_path=Path(tmp) / "gateway.json"
                        )
                record.assert_any_call(recorded, pid=None, path=Path(tmp) / "gateway.json")
                runner.cleanup.assert_awaited_once()

        asyncio.run(_run())

    def test_main_parses_arguments_and_runs_foreground(self) -> None:
        with patch(
            "llm_launchpad.gateway.daemon.asyncio.run",
            side_effect=lambda coro: coro.close(),
        ) as run:
            code = daemon_main(
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "4200",
                    "--allow-remote",
                    "--config",
                    "/tmp/g.json",
                    "--db",
                    "/tmp/g.db",
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(run.call_args.kwargs, {})
        # Verify CLI arguments were threaded through by calling with patched run_gateway_foreground.
        with (
            patch(
                "llm_launchpad.gateway.daemon.run_gateway_foreground", new=AsyncMock(return_value=None)
            ) as foreground,
            patch(
                "llm_launchpad.gateway.daemon.asyncio.run",
                side_effect=lambda coro: coro.close(),
            ) as run2,
        ):
            daemon_main(
                [
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "4200",
                    "--allow-remote",
                    "--config",
                    "/tmp/g.json",
                    "--db",
                    "/tmp/g.db",
                ]
            )
        foreground.assert_called_once_with(
            host="127.0.0.1",
            allow_remote=True,
            port=4200,
            config_path=Path("/tmp/g.json"),
            db_path=Path("/tmp/g.db"),
        )
        run2.assert_called_once()


class GatewayConfigAndSyncHardeningTests(unittest.TestCase):
    def test_config_roundtrip_preserves_client_max_size_and_defaults_old_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            cfg = GatewayConfig(
                host="127.0.0.1", port=4100, api_key="llp-key", client_max_size=2 * 1024 * 1024
            )
            save_gateway_config(cfg, path)
            self.assertEqual(load_gateway_config(path), cfg)
            ensured = ensure_gateway_config(path=path)
            self.assertEqual(ensured.client_max_size, 2 * 1024 * 1024)
            self.assertEqual(ensured.api_key, "llp-key")

            legacy = path
            legacy.write_text(
                json.dumps({"host": "127.0.0.1", "port": 4200, "api_key": "llp-old"}),
                encoding="utf-8",
            )
            loaded = load_gateway_config(legacy)
            assert loaded is not None
            self.assertEqual(loaded.client_max_size, DEFAULT_CLIENT_MAX_SIZE)
            self.assertEqual(loaded.port, 4200)
            for invalid in (-1, 0, True, False, "2048", 2.5, [2048]):
                parsed = GatewayConfig.from_dict({"client_max_size": invalid})
                self.assertEqual(parsed.client_max_size, DEFAULT_CLIENT_MAX_SIZE, invalid)
            self.assertEqual(
                GatewayConfig.from_dict({"client_max_size": 2048}).client_max_size, 2048
            )

    def test_corrupt_gateway_json_raises_and_never_rotates_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            original = "{not valid json"
            path.write_text(original, encoding="utf-8")
            with self.assertRaises(GatewayConfigError) as ctx:
                load_gateway_config(path)
            self.assertIn("corrupt", str(ctx.exception))
            self.assertIn(str(path), str(ctx.exception))
            with self.assertRaises(GatewayConfigError):
                ensure_gateway_config(path=path)
            self.assertEqual(path.read_text(encoding="utf-8"), original)

            path.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(GatewayConfigError):
                load_gateway_config(path)

            path.write_bytes(b"\xff\xfe{broken")
            with self.assertRaises(GatewayConfigError) as ctx:
                load_gateway_config(path)
            self.assertIn("corrupt", str(ctx.exception))

            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(GatewayConfigError) as ctx:
                load_gateway_config(path)
            self.assertIn("api_key", str(ctx.exception))
            with self.assertRaises(GatewayConfigError) as ctx:
                ensure_gateway_config(path=path)
            self.assertIn("api_key", str(ctx.exception))
            self.assertEqual(path.read_text(encoding="utf-8"), "{}")

    def test_cli_surfaces_corrupt_config_error_without_rewriting(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "gateway.json"
            cfg_path.write_text("{broken", encoding="utf-8")
            with patch("llm_launchpad.gateway.config.GATEWAY_CONFIG_PATH", cfg_path):
                for args in (
                    ["proxy", "status"],
                    ["proxy", "stop"],
                    ["proxy", "start", "--foreground"],
                    ["proxy", "service"],
                    ["connect"],
                    ["connect", "claude-code"],
                    ["env"],
                    ["chat", "coder", "--prompt", "hi"],
                ):
                    result = runner.invoke(cli_app, args)
                    self.assertEqual(result.exit_code, 1, (args, result.output))
                    self.assertIn("Error:", result.output)
                    self.assertIn("corrupt", result.output)
                    self.assertNotIn("Traceback", result.output)
            self.assertEqual(cfg_path.read_text(encoding="utf-8"), "{broken")

    def test_up_gateway_fallback_warns_instead_of_crashing_post_deploy(self) -> None:
        from llm_launchpad.cli import up as cli_up

        with (
            patch(
                "llm_launchpad.cli.up.start_gateway_daemon",
                side_effect=GatewayConfigError("corrupt gateway.json"),
            ),
            patch("llm_launchpad.cli.up.typer.echo") as echo,
        ):
            self.assertIsNone(cli_up._best_effort_up_gateway())
        echo.assert_called_once()
        self.assertIn("Warning:", echo.call_args.args[0])
        self.assertIn("corrupt gateway.json", echo.call_args.args[0])

        with (
            patch(
                "llm_launchpad.cli.up.start_gateway_daemon",
                side_effect=RuntimeError("daemon failed"),
            ),
            patch(
                "llm_launchpad.cli.up.ensure_gateway_config",
                side_effect=GatewayConfigError("corrupt gateway.json"),
            ),
            patch("llm_launchpad.cli.up.typer.echo") as echo,
        ):
            self.assertIsNone(cli_up._best_effort_up_gateway())
        echo.assert_called_once()
        self.assertIn("Warning:", echo.call_args.args[0])

        with patch(
            "llm_launchpad.cli.up.ensure_gateway_config",
            side_effect=GatewayConfigError("corrupt gateway.json"),
        ):
            summary = cli_up.gateway_health_summary()
        self.assertFalse(summary["running"])
        self.assertIn("corrupt gateway.json", summary["error"])

    def test_api_endpoints_fall_back_to_direct_url_for_corrupt_gateway_config(self) -> None:
        from llm_launchpad.api import Launchpad

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "gateway.json"
            cfg_path.write_text("{broken", encoding="utf-8")
            store = GatewayStore(root / "gateway.db")
            store.upsert_route(
                GatewayRoute(
                    alias="coder",
                    upstream_url="http://127.0.0.1:18000",
                    model_id="Qwen3",
                )
            )
            with (
                patch("llm_launchpad.gateway.config.GATEWAY_CONFIG_PATH", cfg_path),
                patch.object(store, "sync_from_connection_store", return_value=0),
            ):
                launchpad = Launchpad(gateway_store=store)
                endpoints = launchpad.endpoints()
                endpoint = launchpad.endpoint("coder")
            self.assertEqual(len(endpoints), 1)
            self.assertFalse(endpoints[0].via_gateway)
            assert endpoint is not None
            self.assertFalse(endpoint.via_gateway)
            self.assertEqual(endpoint.base_url, "http://127.0.0.1:18000")
            self.assertEqual(cfg_path.read_text(encoding="utf-8"), "{broken")

    def test_connection_sync_preserves_route_budget_idle_fallbacks_and_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "gateway.db"
            store = GatewayStore(db_path)
            store.upsert_route(
                GatewayRoute(
                    alias="managed",
                    app_name="old-app",
                    provider="modal",
                    backend="llamacpp",
                    upstream_url="http://127.0.0.1:1111",
                    model_id="old-model",
                    one_time_cost_usd=2.5,
                    max_spend_usd=7.0,
                    idle_shutdown_seconds=300,
                    fallback_aliases=("fallback-a", "fallback-b"),
                    registered_at=1234.5,
                    last_request_at=4321.0,
                )
            )
            entry = {
                "instance_name": "managed",
                "base_url": "http://127.0.0.1:2222/v1",
                "model_id": "new-model",
                "provider": "vast",
                "backend": "vllm",
                "display_name": "New Model",
                "price_per_hour_usd": 1.25,
                "max_context_tokens": 32768,
                "max_output_tokens": 4096,
                "cached_at_epoch": 9999.0,
            }
            connection_store._sync_gateway_route("new-app", entry, db_path)
            route = store.get_route("managed")
            assert route is not None
            self.assertEqual(route.app_name, "new-app")
            self.assertEqual(route.upstream_url, "http://127.0.0.1:2222")
            self.assertEqual(route.model_id, "new-model")
            self.assertEqual(route.provider, "vast")
            self.assertEqual(route.backend, "vllm")
            self.assertEqual(route.hourly_cost_usd, 1.25)
            self.assertEqual(route.one_time_cost_usd, 2.5)
            self.assertEqual(route.max_spend_usd, 7.0)
            self.assertEqual(route.idle_shutdown_seconds, 300)
            self.assertEqual(route.fallback_aliases, ("fallback-a", "fallback-b"))
            self.assertEqual(route.registered_at, 1234.5)
            self.assertEqual(route.last_request_at, 4321.0)

    def test_store_sync_from_connection_store_preserves_existing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            connections = root / "connections.json"
            connections.write_text(
                json.dumps(
                    {
                        "entries": {
                            "app-one": {
                                "instance_name": "managed",
                                "base_url": "http://127.0.0.1:3333/v1",
                                "model_id": "updated-model",
                                "provider": "vast",
                                "backend": "vllm",
                                "cached_at_epoch": 5555.0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            store = GatewayStore(root / "gateway.db")
            store.upsert_route(
                GatewayRoute(
                    alias="managed",
                    app_name="app-one",
                    upstream_url="http://127.0.0.1:1111",
                    model_id="old-model",
                    one_time_cost_usd=1.0,
                    max_spend_usd=12.0,
                    idle_shutdown_seconds=60,
                    fallback_aliases=("backup",),
                    registered_at=777.0,
                    last_request_at=888.0,
                )
            )
            self.assertEqual(store.sync_from_connection_store(connections), 1)
            route = store.get_route("managed")
            assert route is not None
            self.assertEqual(route.upstream_url, "http://127.0.0.1:3333")
            self.assertEqual(route.model_id, "updated-model")
            self.assertEqual(route.one_time_cost_usd, 1.0)
            self.assertEqual(route.max_spend_usd, 12.0)
            self.assertEqual(route.idle_shutdown_seconds, 60)
            self.assertEqual(route.fallback_aliases, ("backup",))
            self.assertEqual(route.registered_at, 777.0)
            self.assertEqual(route.last_request_at, 888.0)

            # Re-syncing a new route uses cached_at_epoch as registered_at.
            connections.write_text(
                json.dumps(
                    {
                        "entries": {
                            "app-two": {
                                "instance_name": "fresh",
                                "base_url": "http://127.0.0.1:4444/v1",
                                "model_id": "fresh-model",
                                "cached_at_epoch": 333.0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(store.sync_from_connection_store(connections), 1)
            fresh = store.get_route("fresh")
            assert fresh is not None
            self.assertEqual(fresh.registered_at, 333.0)

    def test_store_sync_from_manifest_preserves_existing_route_fields(self) -> None:
        from llm_launchpad.engines.spec import load_launchpad_manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toml_path = root / "launchpad.toml"
            toml_path.write_text(
                '[upstreams.ext]\nbase_url = "http://127.0.0.1:5555"\nmodel = "new-model"\n',
                encoding="utf-8",
            )
            manifest = load_launchpad_manifest(
                explicit_path=toml_path, global_path=root / "none.toml"
            )
            store = GatewayStore(root / "gateway.db")
            store.upsert_route(
                GatewayRoute(
                    alias="ext",
                    app_name="external:ext",
                    provider="external",
                    backend="openai",
                    upstream_url="http://127.0.0.1:1111",
                    model_id="old-model",
                    one_time_cost_usd=2.0,
                    max_spend_usd=9.0,
                    idle_shutdown_seconds=180,
                    fallback_aliases=("backup-a", "backup-b"),
                    registered_at=123.0,
                    last_request_at=456.0,
                )
            )
            self.assertEqual(store.sync_from_manifest(manifest), 1)
            route = store.get_route("ext")
            assert route is not None
            self.assertEqual(route.upstream_url, "http://127.0.0.1:5555")
            self.assertEqual(route.model_id, "new-model")
            self.assertEqual(route.one_time_cost_usd, 2.0)
            self.assertEqual(route.max_spend_usd, 9.0)
            self.assertEqual(route.idle_shutdown_seconds, 180)
            self.assertEqual(route.fallback_aliases, ("backup-a", "backup-b"))
            self.assertEqual(route.registered_at, 123.0)
            self.assertEqual(route.last_request_at, 456.0)

    def test_connection_sync_logs_errors_instead_of_swallowing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch(
                    "llm_launchpad.gateway.store.GatewayStore",
                    side_effect=RuntimeError("db unavailable"),
                ),
                patch("llm_launchpad.core.connection_store.log_exception") as log_exception,
            ):
                connection_store._sync_gateway_route(
                    "broken-app",
                    {"base_url": "http://127.0.0.1:9999", "model_id": "m"},
                    root / "gateway.db",
                )
            log_exception.assert_called_once()
            self.assertIn("broken-app", log_exception.call_args.args[0])

            with (
                patch(
                    "llm_launchpad.gateway.store.GatewayStore",
                    side_effect=RuntimeError("db unavailable"),
                ),
                patch("llm_launchpad.core.connection_store.log_exception") as log_exception,
            ):
                connection_store.remove_connection("broken-app", path=root / "connections.json")
            log_exception.assert_called_once()


class GatewayCorruptConfigTuiTests(unittest.IsolatedAsyncioTestCase):
    async def test_tui_gateway_copy_actions_notify_error_for_corrupt_config(self) -> None:
        from llm_launchpad.protocol.enums import BackendType, ComputeProvider
        from llm_launchpad.protocol.models import EndpointInfo
        from llm_launchpad.tui.app import TuiApp
        from llm_launchpad.tui.screens.manage import ConnectionInfoScreen

        class _TestTuiApp(TuiApp):
            def on_mount(self) -> None:
                self._username = "alice"

        ep = EndpointInfo(
            name="llp-vast-coder",
            state="running",
            backend=BackendType.VLLM,
            provider=ComputeProvider.VAST,
            instance_name="coder",
            web_url="http://127.0.0.1:18000",
            served_model_name="coder",
            endpoint_api_key="ep-key",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "gateway.json"
            cfg_path.write_text("{broken", encoding="utf-8")
            with patch("llm_launchpad.gateway.config.GATEWAY_CONFIG_PATH", cfg_path):
                app = _TestTuiApp()
                async with app.run_test(size=(120, 40)) as pilot:
                    screen = ConnectionInfoScreen(ep)
                    await app.push_screen(screen)
                    await pilot.pause()
                    summary = ConnectionInfoScreen._gateway_summary("coder")
                    self.assertIsNotNone(summary)
                    self.assertIn("config error", summary or "")
                    with patch.object(screen, "notify") as notify:
                        screen.action_copy_claude_code()
                        screen.action_copy_codex()
                        screen.action_copy_shell_env()
                    self.assertEqual(notify.call_count, 3)
                    for call in notify.call_args_list:
                        self.assertIn("Gateway config error", call.args[0])
                        self.assertEqual(call.kwargs.get("severity"), "error")
            self.assertEqual(cfg_path.read_text(encoding="utf-8"), "{broken")


if __name__ == "__main__":
    unittest.main()

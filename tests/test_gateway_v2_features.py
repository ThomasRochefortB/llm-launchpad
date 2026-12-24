"""Tests for gateway v2.1 upgrades: count_tokens, KV cache hits, Responses API,
embeddings, logical aliases, failover chains, wake-on-request, and manifest upstreams."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web

from llm_launchpad.engines.spec import load_launchpad_manifest
from llm_launchpad.gateway.anthropic import (
    AnthropicStreamTranslator,
    anthropic_to_openai_request,
    estimate_anthropic_input_tokens,
    openai_to_anthropic_response,
)
from llm_launchpad.gateway.config import GatewayConfig
from llm_launchpad.gateway.responses import (
    ResponsesStreamTranslator,
    chat_to_responses_response,
    responses_to_chat_request,
)
from llm_launchpad.gateway.server import GatewayServer
from llm_launchpad.gateway.store import GatewayRoute, GatewayStore


class AnthropicAndResponsesProtocolTests(unittest.TestCase):
    def test_anthropic_preserves_assistant_thinking_and_tool_result_images(self) -> None:
        body = {
            "model": "coder",
            "system": "Be brief.",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Inspecting screenshot first."},
                        {"type": "text", "text": "Taking a look."},
                        {"type": "tool_use", "id": "tu_1", "name": "screenshot", "input": {"url": "http://x"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_1",
                            "content": [
                                {"type": "text", "text": "Captured 64x64 PNG"},
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                                },
                            ],
                        }
                    ],
                },
            ],
        }
        translated = anthropic_to_openai_request(body, model_id="qwen3")
        asst = translated["messages"][1]
        self.assertEqual(asst["reasoning_content"], "Inspecting screenshot first.")
        self.assertEqual(asst["tool_calls"][0]["id"], "tu_1")
        tool_msg = translated["messages"][2]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertIn("Captured 64x64 PNG", tool_msg["content"])
        img_user_msg = translated["messages"][3]
        self.assertEqual(img_user_msg["role"], "user")
        self.assertEqual(img_user_msg["content"][0]["type"], "image_url")

    def test_cached_tokens_propagate_to_anthropic_non_streaming_and_streaming(self) -> None:
        resp = openai_to_anthropic_response(
            {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 160},
                },
            },
            requested_model="coder",
        )
        self.assertEqual(resp["usage"]["cache_read_input_tokens"], 160)

        translator = AnthropicStreamTranslator(requested_model="coder", message_id="msg_cache")
        out = b"".join(
            translator.feed_openai_chunk(
                {
                    "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 4,
                        "prompt_tokens_details": {"cached_tokens": 80},
                    },
                }
            )
            + translator.finish_events()
        ).decode("utf-8")
        self.assertEqual(translator.cached_tokens, 80)
        self.assertIn('"cache_read_input_tokens":80', out)

    def test_estimate_anthropic_input_tokens_counts_text_images_and_tools(self) -> None:
        small = estimate_anthropic_input_tokens({"messages": [{"role": "user", "content": "hi"}]})
        rich = estimate_anthropic_input_tokens(
            {
                "system": "You are a coding assistant.",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Inspect this image"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}},
                        ],
                    }
                ],
                "tools": [{"name": "read", "input_schema": {"type": "object", "properties": {"p": {"type": "string"}}}}],
            }
        )
        self.assertGreater(small, 0)
        self.assertGreater(rich, small + 1000)

    def test_responses_request_and_response_translation_roundtrip(self) -> None:
        req = responses_to_chat_request(
            {
                "model": "coder",
                "instructions": "Be terse.",
                "max_output_tokens": 128,
                "tools": [
                    {
                        "type": "function",
                        "name": "run_shell",
                        "description": "Run a shell command",
                        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    }
                ],
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "List files"}]},
                    {"type": "function_call", "call_id": "call_1", "name": "run_shell", "arguments": '{"cmd":"ls"}'},
                    {"type": "function_call_output", "call_id": "call_1", "output": "README.md"},
                ],
            },
            model_id="Qwen3-Coder",
        )
        self.assertEqual(req["messages"][0], {"role": "system", "content": "Be terse."})
        self.assertEqual(req["messages"][2]["tool_calls"][0]["function"]["name"], "run_shell")
        self.assertEqual(req["messages"][3]["role"], "tool")
        self.assertEqual(req["max_tokens"], 128)
        self.assertEqual(req["tools"][0]["function"]["name"], "run_shell")

        non_stream = chat_to_responses_response(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "checking",
                            "content": "Running now",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {"name": "run_shell", "arguments": '{"cmd":"pwd"}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 12,
                    "prompt_tokens_details": {"cached_tokens": 30},
                },
            },
            requested_model="coder",
        )
        self.assertEqual(non_stream["object"], "response")
        self.assertEqual(non_stream["output_text"], "Running now")
        self.assertEqual([item["type"] for item in non_stream["output"]], ["reasoning", "message", "function_call"])
        self.assertEqual(non_stream["usage"]["input_tokens_details"]["cached_tokens"], 30)

        stream_t = ResponsesStreamTranslator(requested_model="coder", response_id="resp_t")
        raw = b"".join(
            stream_t.feed_openai_chunk({"choices": [{"delta": {"content": "Hi "}}]})
            + stream_t.feed_openai_chunk(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "call_s", "function": {"name": "ls", "arguments": '{"p":'}}
                                ]
                            }
                        }
                    ]
                }
            )
            + stream_t.feed_openai_chunk(
                {
                    "choices": [
                        {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"."}'}}]}, "finish_reason": "tool_calls"}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8},
                }
            )
            + stream_t.finish_events()
        ).decode("utf-8")
        self.assertIn("event: response.created", raw)
        self.assertIn("event: response.output_text.delta", raw)
        self.assertIn("event: response.function_call_arguments.delta", raw)
        self.assertIn("event: response.completed", raw)


class GatewayStoreMigrationAndAliasesTests(unittest.TestCase):
    def test_migrates_legacy_sqlite_schema_and_tracks_cache_hit_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE routes (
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
                CREATE TABLE request_ledger (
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
                """
            )
            conn.close()

            store = GatewayStore(db_path)
            store.upsert_route(GatewayRoute(alias="qwen", upstream_url="http://127.0.0.1:9000", model_id="qwen"))
            store.record_request(
                alias="qwen",
                protocol="openai",
                status=200,
                prompt_tokens=1000,
                completion_tokens=100,
                cached_tokens=750,
            )
            tel = store.telemetry("qwen")
            self.assertEqual(tel.cached_tokens, 750)
            self.assertEqual(tel.cache_hit_rate, 0.75)

    def test_project_routes_credentials_and_wake_profiles_require_trust(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TEST_TOKEN": "fixture"}):
            root = Path(tmp)
            local = root / "launchpad.toml"
            local.write_text(
                '[upstreams.local]\nbase_url = "https://example.invalid"\napi_key_env = "TEST_TOKEN"\n'
                '[aliases]\nshortcut = "local"\n[models.automatic]\nrepo = "test/example"\n'
            )
            selected = root / "selected.toml"
            selected.write_text('[models.selected]\nrepo = "test/selected"\n')
            global_path = root / "global.toml"
            global_path.write_text('[models.global]\nrepo = "test/global"\n')
            store = GatewayStore(root / "gateway.db")
            with patch("pathlib.Path.cwd", return_value=root):
                default = load_launchpad_manifest(global_path=global_path)
                trusted = load_launchpad_manifest(global_path=global_path, explicit_path=selected)
            self.assertEqual(set(default.models), {"global"})
            self.assertEqual(set(trusted.models), {"global", "selected"})
            self.assertEqual(store.sync_from_manifest(default), 0)
            self.assertEqual(store.sync_from_manifest(trusted), 0)
            self.assertIsNone(store.get_route("local"))
            manifest = load_launchpad_manifest(global_path=global_path, explicit_path=local)
            self.assertEqual(store.sync_from_manifest(manifest), 2)
            self.assertEqual(store.resolve_route_chain("shortcut")[0].upstream_api_key, "fixture")
            with sqlite3.connect(store.path) as conn:
                conn.execute("PRAGMA user_version=0")
            migrated = GatewayStore(store.path)
            self.assertFalse(migrated.resolve_route_chain("shortcut"))
            self.assertEqual(migrated.list_routes(active_only=False)[0].upstream_api_key, "")
            migrated.sync_from_manifest(manifest)
            self.assertTrue(GatewayStore(store.path).resolve_route_chain("shortcut"))

    def test_alias_chain_resolution_cycle_protection_and_manifest_upstreams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toml_path = Path(tmp) / "launchpad.toml"
            toml_path.write_text(
                """
[upstreams.ollama-fast]
base_url = "http://127.0.0.1:11434"
model = "qwen3:8b"
context = 32768

[aliases]
fast = { target = "ollama-fast", fallback = ["backup"] }
""",
                encoding="utf-8",
            )
            manifest = load_launchpad_manifest(explicit_path=toml_path, global_path=Path(tmp) / "none.toml")
            store = GatewayStore(Path(tmp) / "gw.db")
            store.upsert_route(GatewayRoute(alias="backup", upstream_url="http://127.0.0.1:9999", model_id="backup-m"))
            synced = store.sync_from_manifest(manifest)
            self.assertGreaterEqual(synced, 2)

            chain = store.resolve_route_chain("fast")
            self.assertEqual([r.alias for r in chain], ["ollama-fast", "backup"])

            # Cycle protection must never hang
            store.set_alias("loop_a", "loop_b")
            store.set_alias("loop_b", "loop_a")
            self.assertEqual(store.resolve_route_chain("loop_a"), [])


class GatewayServerAdvancedIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = GatewayStore(Path(self._tmp.name) / "gateway.db")
        self.cfg = GatewayConfig(host="127.0.0.1", port=0, api_key="gw-secret")

        # Healthy upstream server supporting chat + embeddings
        async def _chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            if body.get("stream"):
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                for chunk in (
                    {"choices": [{"delta": {"content": "from-healthy"}}]},
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 5,
                            "prompt_tokens_details": {"cached_tokens": 60},
                        },
                    },
                ):
                    await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp
            return web.json_response(
                {
                    "id": "cmpl-ok",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok-reply"}}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 60},
                    },
                }
            )

        async def _embed(request: web.Request) -> web.Response:
            body = await request.json()
            return web.json_response(
                {
                    "object": "list",
                    "model": body.get("model"),
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                    "usage": {"prompt_tokens": 8, "total_tokens": 8},
                }
            )

        up_app = web.Application()
        up_app.router.add_post("/v1/chat/completions", _chat)
        up_app.router.add_post("/v1/embeddings", _embed)
        self.up_runner = web.AppRunner(up_app)
        await self.up_runner.setup()
        up_site = web.TCPSite(self.up_runner, "127.0.0.1", 0)
        await up_site.start()
        self.up_port = up_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.up_url = f"http://127.0.0.1:{self.up_port}"

        # Flaky 503 server for failover test
        async def _fail503(_request: web.Request) -> web.Response:
            return web.json_response({"error": "overloaded"}, status=503)

        bad_app = web.Application()
        bad_app.router.add_post("/v1/chat/completions", _fail503)
        self.bad_runner = web.AppRunner(bad_app)
        await self.bad_runner.setup()
        bad_site = web.TCPSite(self.bad_runner, "127.0.0.1", 0)
        await bad_site.start()
        self.bad_port = bad_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.bad_url = f"http://127.0.0.1:{self.bad_port}"

        self.wake_calls: list[str] = []

        async def _waker(requested: str) -> GatewayRoute | None:
            self.wake_calls.append(requested)
            await asyncio.sleep(0.05)
            if requested == "sleepy":
                return GatewayRoute(
                    alias="sleepy",
                    provider="local",
                    backend="llamacpp",
                    upstream_url=self.up_url,
                    model_id="qwen3-8b",
                )
            return None

        async def _noop_heal(_route: GatewayRoute) -> str | None:
            return None

        async def _noop_budget(_route: GatewayRoute) -> None:
            return None

        self.server = GatewayServer(
            self.cfg,
            self.store,
            tunnel_healer=_noop_heal,
            on_budget_exceeded=_noop_budget,
            route_waker=_waker,
            budget_sweep_interval_seconds=None,
        )
        self.gw_runner = web.AppRunner(self.server.build_app())
        await self.gw_runner.setup()
        gw_site = web.TCPSite(self.gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        self.gw_port = gw_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.gw_url = f"http://127.0.0.1:{self.gw_port}"

    async def asyncTearDown(self) -> None:
        await self.gw_runner.cleanup()
        await self.up_runner.cleanup()
        await self.bad_runner.cleanup()

    async def test_count_tokens_responses_embeddings_and_aliases_api(self) -> None:
        self.store.upsert_route(
            GatewayRoute(alias="primary", upstream_url=self.up_url, model_id="qwen3")
        )
        headers = {"Authorization": "Bearer gw-secret"}
        async with aiohttp.ClientSession() as session:
            # Create logical alias via control API
            async with session.post(
                f"{self.gw_url}/_launchpad/aliases",
                headers=headers,
                json={"alias": "coder", "target": "primary"},
            ) as resp:
                self.assertEqual(resp.status, 201)

            # /v1/models advertises logical alias
            async with session.get(f"{self.gw_url}/v1/models", headers=headers) as resp:
                ids = [m["id"] for m in (await resp.json())["data"]]
                self.assertIn("coder", ids)

            # /v1/messages/count_tokens
            async with session.post(
                f"{self.gw_url}/v1/messages/count_tokens",
                headers={"x-api-key": "gw-secret"},
                json={"model": "coder", "messages": [{"role": "user", "content": "Count my tokens"}]},
            ) as resp:
                self.assertEqual(resp.status, 200)
                self.assertGreater((await resp.json())["input_tokens"], 0)

            # /v1/responses non-streaming and streaming
            async with session.post(
                f"{self.gw_url}/v1/responses",
                headers=headers,
                json={"model": "coder", "input": "Hello"},
            ) as resp:
                self.assertEqual(resp.status, 200)
                body = await resp.json()
                self.assertEqual(body["object"], "response")
                self.assertEqual(body["output_text"], "ok-reply")

            async with session.post(
                f"{self.gw_url}/v1/responses",
                headers=headers,
                json={"model": "coder", "input": "Hello", "stream": True},
            ) as resp:
                self.assertEqual(resp.status, 200)
                sse = await resp.text()
                self.assertIn("event: response.created", sse)
                self.assertIn("from-healthy", sse)
                self.assertIn("event: response.completed", sse)

            # /v1/embeddings
            async with session.post(
                f"{self.gw_url}/v1/embeddings",
                headers=headers,
                json={"model": "coder", "input": "embed me"},
            ) as resp:
                self.assertEqual(resp.status, 200)
                emb = await resp.json()
                self.assertEqual(emb["data"][0]["embedding"], [0.1, 0.2, 0.3])

            tel = self.store.telemetry("primary")
            self.assertEqual(tel.cached_tokens, 120)
            self.assertEqual(tel.cache_hit_rate, 0.5769)

    async def test_failover_on_503_and_over_budget_and_coalesced_wake_on_request(self) -> None:
        self.store.upsert_route(
            GatewayRoute(alias="healthy-fb", upstream_url=self.up_url, model_id="fallback-m")
        )
        self.store.upsert_route(
            GatewayRoute(
                alias="flaky",
                upstream_url=self.bad_url,
                model_id="flaky-m",
                fallback_aliases=("healthy-fb",),
            )
        )
        self.store.upsert_route(
            GatewayRoute(
                alias="over-cap",
                upstream_url=self.bad_url,
                model_id="cap-m",
                hourly_cost_usd=10.0,
                max_spend_usd=1.0,
                registered_at=time.time() - 3600,
                fallback_aliases=("healthy-fb",),
            )
        )
        headers = {"Authorization": "Bearer gw-secret"}
        async with aiohttp.ClientSession() as session:
            # 503 primary fails over to healthy fallback
            async with session.post(
                f"{self.gw_url}/v1/chat/completions",
                headers=headers,
                json={"model": "flaky", "messages": [{"role": "user", "content": "hi"}]},
            ) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual((await resp.json())["choices"][0]["message"]["content"], "ok-reply")

            # Over-budget primary fails over to healthy fallback instead of returning 402
            async with session.post(
                f"{self.gw_url}/v1/chat/completions",
                headers=headers,
                json={"model": "over-cap", "messages": [{"role": "user", "content": "hi"}]},
            ) as resp:
                self.assertEqual(resp.status, 200)

            # Concurrent wake-on-request coalesces into a single waker invocation
            async def _req_sleepy() -> int:
                async with session.post(
                    f"{self.gw_url}/v1/chat/completions",
                    headers=headers,
                    json={"model": "sleepy", "messages": [{"role": "user", "content": "wake"}]},
                ) as r:
                    return r.status

            statuses = await asyncio.gather(_req_sleepy(), _req_sleepy(), _req_sleepy())
            self.assertEqual(statuses, [200, 200, 200])
            self.assertEqual(self.wake_calls, ["sleepy"])


if __name__ == "__main__":
    unittest.main()

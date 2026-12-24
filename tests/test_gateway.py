"""End-to-end tests for the local OpenAI + Anthropic token gateway daemon."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
from typer.testing import CliRunner

from llm_launchpad.cli.main import app as cli_app
from llm_launchpad.gateway.anthropic import (
    AnthropicStreamTranslator,
    anthropic_to_openai_request,
    openai_to_anthropic_response,
)
from llm_launchpad.gateway.config import GatewayConfig, ensure_gateway_config, load_gateway_config
from llm_launchpad.gateway.daemon import render_launchd_plist, render_systemd_service
from llm_launchpad.gateway.server import GatewayServer
from llm_launchpad.gateway.store import GatewayRoute, GatewayStore


class AnthropicTranslationTests(unittest.TestCase):
    def test_request_translation_covers_system_tools_images_and_tool_results(self) -> None:
        anthropic_body = {
            "model": "coder",
            "system": [{"type": "text", "text": "Be concise."}],
            "max_tokens": 256,
            "temperature": 0.2,
            "stop_sequences": ["END"],
            "stream": True,
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                }
            ],
            "tool_choice": {"type": "any"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this"},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.py"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "print(1)"},
                    ],
                },
            ],
        }
        translated = anthropic_to_openai_request(anthropic_body, model_id="Qwen3-Coder")
        self.assertEqual(translated["model"], "Qwen3-Coder")
        self.assertEqual(translated["messages"][0], {"role": "system", "content": "Be concise."})
        self.assertEqual(translated["messages"][1]["content"][1]["type"], "image_url")
        self.assertEqual(translated["messages"][2]["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(translated["messages"][3]["role"], "tool")
        self.assertEqual(translated["messages"][3]["tool_call_id"], "toolu_1")
        self.assertEqual(translated["tool_choice"], "required")
        self.assertEqual(translated["stop"], ["END"])
        self.assertTrue(translated["stream"])

    def test_response_translation_preserves_thinking_text_and_tool_use(self) -> None:
        openai_resp = {
            "id": "chatcmpl-123",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Need to read file.",
                        "content": "Checking now.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25},
        }
        anthropic_resp = openai_to_anthropic_response(openai_resp, requested_model="coder")
        self.assertEqual(anthropic_resp["stop_reason"], "tool_use")
        self.assertEqual([b["type"] for b in anthropic_resp["content"]], ["thinking", "text", "tool_use"])
        self.assertEqual(anthropic_resp["content"][2]["input"], {"path": "a.py"})
        self.assertEqual(anthropic_resp["usage"], {"input_tokens": 100, "output_tokens": 25})

    def test_stream_translator_emits_thinking_text_and_tool_events(self) -> None:
        translator = AnthropicStreamTranslator(requested_model="coder", message_id="msg_test")
        events: list[bytes] = []
        events.extend(translator.feed_openai_chunk({"choices": [{"delta": {"reasoning_content": "plan"}}]}))
        events.extend(translator.feed_openai_chunk({"choices": [{"delta": {"content": "hello"}}]}))
        events.extend(
            translator.feed_openai_chunk(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "call_9", "function": {"name": "ls", "arguments": '{"dir":'}}
                                ]
                            }
                        }
                    ]
                }
            )
        )
        events.extend(
            translator.feed_openai_chunk(
                {
                    "choices": [
                        {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"."}'}}]}, "finish_reason": "tool_calls"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 7},
                }
            )
        )
        events.extend(translator.finish_events())
        joined = b"".join(events).decode("utf-8")
        self.assertIn("event: message_start", joined)
        self.assertIn('"type":"thinking_delta"', joined)
        self.assertIn('"type":"text_delta"', joined)
        self.assertIn('"type":"input_json_delta"', joined)
        self.assertIn('"stop_reason":"tool_use"', joined)
        self.assertIn("event: message_stop", joined)


class GatewayServerIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = GatewayStore(Path(self._tmp.name) / "gateway.db")
        self.cfg = GatewayConfig(host="127.0.0.1", port=0, api_key="local-gw-secret")

        # Start mock upstream OpenAI server
        self.upstream_calls: list[dict[str, object]] = []

        async def _upstream_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            self.upstream_calls.append({"auth": request.headers.get("Authorization"), "body": body})
            if body.get("stream"):
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "think"}}]},
                    {"choices": [{"delta": {"content": "hi there"}}]},
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 10},
                    },
                ]
                for chunk in chunks:
                    await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp
            return web.json_response(
                {
                    "id": "cmpl-1",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "pong"},
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                }
            )

        up_app = web.Application()
        up_app.router.add_post("/v1/chat/completions", _upstream_chat)
        self.up_runner = web.AppRunner(up_app)
        await self.up_runner.setup()
        up_site = web.TCPSite(self.up_runner, "127.0.0.1", 0)
        await up_site.start()
        self.up_port = up_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.up_url = f"http://127.0.0.1:{self.up_port}"

        self.healed_aliases: list[str] = []
        self.budget_killed: list[str] = []

        async def _healer(route: GatewayRoute) -> str | None:
            self.healed_aliases.append(route.alias)
            return self.up_url

        async def _on_budget(route: GatewayRoute) -> None:
            self.budget_killed.append(route.alias)

        self.server = GatewayServer(
            self.cfg,
            self.store,
            tunnel_healer=_healer,
            on_budget_exceeded=_on_budget,
        )
        gw_app = self.server.build_app()
        self.gw_runner = web.AppRunner(gw_app)
        await self.gw_runner.setup()
        gw_site = web.TCPSite(self.gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        self.gw_port = gw_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.gw_url = f"http://127.0.0.1:{self.gw_port}"

    async def asyncTearDown(self) -> None:
        await self.gw_runner.cleanup()
        await self.up_runner.cleanup()

    async def test_absent_gateway_key_denies_all_protected_routes(self) -> None:
        async with aiohttp.ClientSession() as session:
            for key in ("", "   "):
                self.server.config = GatewayConfig(api_key=key)
                for path in ("/v1/models", "/_launchpad/status"):
                    async with session.get(self.gw_url + path, headers={"x-api-key": "guess"}) as resp:
                        self.assertEqual(resp.status, 401)
                async with session.get(self.gw_url + "/health") as resp:
                    self.assertEqual(resp.status, 200)

    async def test_auth_openai_anthropic_streaming_and_telemetry(self) -> None:
        self.store.upsert_route(
            GatewayRoute(
                alias="coder",
                app_name="llp-vast-coder",
                provider="vast",
                backend="vllm",
                upstream_url=self.up_url,
                upstream_api_key="upstream-secret",
                model_id="Qwen/Qwen3-Coder",
                hourly_cost_usd=1.50,
                registered_at=time.time() - 600,
                verified_tools=True,
            )
        )
        async with aiohttp.ClientSession() as session:
            # Unauthenticated fails with 401
            async with session.get(f"{self.gw_url}/v1/models") as resp:
                self.assertEqual(resp.status, 401)

            headers = {"Authorization": "Bearer local-gw-secret"}
            async with session.get(f"{self.gw_url}/v1/models", headers=headers) as resp:
                self.assertEqual(resp.status, 200)
                models = await resp.json()
                self.assertEqual(models["data"][0]["id"], "coder")

            # OpenAI non-streaming
            async with session.post(
                f"{self.gw_url}/v1/chat/completions",
                headers=headers,
                json={"model": "coder", "messages": [{"role": "user", "content": "ping"}]},
            ) as resp:
                self.assertEqual(resp.status, 200)
                data = await resp.json()
                self.assertEqual(data["choices"][0]["message"]["content"], "pong")
                self.assertEqual(self.upstream_calls[-1]["auth"], "Bearer upstream-secret")

            # Anthropic streaming using x-api-key
            async with session.post(
                f"{self.gw_url}/v1/messages",
                headers={"x-api-key": "local-gw-secret"},
                json={
                    "model": "coder",
                    "max_tokens": 32,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ) as resp:
                self.assertEqual(resp.status, 200)
                body = await resp.text()
                self.assertIn("event: message_start", body)
                self.assertIn('"thinking_delta"', body)
                self.assertIn('"text_delta"', body)
                self.assertIn("event: message_stop", body)

            # Verify ledger recorded both requests + cost per million tokens
            tel = self.store.telemetry("coder")
            self.assertEqual(tel.requests_total, 2)
            self.assertEqual(tel.prompt_tokens, 60)
            self.assertEqual(tel.completion_tokens, 15)
            self.assertIsNotNone(tel.effective_cost_per_million_tokens)

    async def test_auto_heals_dead_tunnel_on_connection_refused(self) -> None:
        self.store.upsert_route(
            GatewayRoute(
                alias="vast-heal",
                provider="vast",
                resource_id="12345",
                upstream_url="http://127.0.0.1:1",  # dead port
                model_id="Qwen3-8B",
            )
        )
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.gw_url}/v1/chat/completions",
                headers={"Authorization": "Bearer local-gw-secret"},
                json={"model": "vast-heal", "messages": [{"role": "user", "content": "ping"}]},
            ) as resp:
                self.assertEqual(resp.status, 200)
                data = await resp.json()
                self.assertEqual(data["choices"][0]["message"]["content"], "pong")
        self.assertEqual(self.healed_aliases, ["vast-heal"])
        refreshed = self.store.get_route("vast-heal")
        assert refreshed is not None
        self.assertEqual(refreshed.upstream_url, self.up_url)

    async def test_hard_max_spend_returns_402_and_triggers_teardown_once(self) -> None:
        self.store.upsert_route(
            GatewayRoute(
                alias="capped",
                provider="vast",
                upstream_url=self.up_url,
                model_id="Qwen3-8B",
                hourly_cost_usd=2.00,
                max_spend_usd=1.00,
                registered_at=time.time() - 3600,  # $2.00 accrued >= $1.00 cap
            )
        )
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.gw_url}/v1/chat/completions",
                headers={"Authorization": "Bearer local-gw-secret"},
                json={"model": "capped", "messages": [{"role": "user", "content": "hi"}]},
            ) as resp:
                self.assertEqual(resp.status, 402)
                body = await resp.json()
                self.assertIn("Hard spend limit reached", body["error"]["message"])
        self.assertEqual(self.budget_killed, ["capped"])
        stopped = self.store.get_route("capped")
        assert stopped is not None
        self.assertFalse(stopped.active)


class GatewayConfigAndCliTests(unittest.TestCase):
    def test_remote_bind_requires_acknowledgement(self) -> None:
        runner = CliRunner()
        args = ["proxy", "start", "--host", "0.0.0.0"]
        with patch("llm_launchpad.cli.proxy.start_gateway_daemon", return_value=GatewayConfig()) as start:
            self.assertEqual(runner.invoke(cli_app, args).exit_code, 2)
            start.assert_not_called()
            self.assertEqual(runner.invoke(cli_app, [*args, "--allow-remote"]).exit_code, 0)
            self.assertTrue(start.call_args.kwargs["allow_remote"])
        self.assertEqual(GatewayConfig(host="::1").base_url, "http://[::1]:4100")
        with self.assertRaises(ValueError):
            render_systemd_service(GatewayConfig(host="::"))

    def test_ensure_gateway_config_persists_stable_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gateway.json"
            first = ensure_gateway_config(path=path)
            second = ensure_gateway_config(path=path)
            self.assertTrue(first.api_key.startswith("llp-"))
            self.assertEqual(first.api_key, second.api_key)
            loaded = load_gateway_config(path)
            self.assertEqual(loaded, first)

    def test_service_templates_render_systemd_and_launchd(self) -> None:
        cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="k")
        self.assertIn("ExecStart=", render_systemd_service(cfg))
        self.assertIn("dev.llm-launchpad.gateway", render_launchd_plist(cfg))

    def test_cli_proxy_service_and_status(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "gateway.json"
            db_path = Path(tmp) / "gateway.db"
            conn_path = Path(tmp) / "connections.json"
            with (
                patch("llm_launchpad.gateway.config.GATEWAY_CONFIG_PATH", cfg_path),
                patch("llm_launchpad.gateway.config.GATEWAY_DB_PATH", db_path),
                patch("llm_launchpad.core.connection_store.CONNECTIONS_PATH", conn_path),
            ):
                res_svc = runner.invoke(cli_app, ["proxy", "service", "--format", "systemd"])
                self.assertEqual(res_svc.exit_code, 0, res_svc.output)
                self.assertIn("[Unit]", res_svc.output)
                res_status = runner.invoke(cli_app, ["proxy", "status", "--json"])
                self.assertEqual(res_status.exit_code, 0, res_status.output)
                parsed = json.loads(res_status.output)
                self.assertFalse(parsed["running"])


if __name__ == "__main__":
    unittest.main()

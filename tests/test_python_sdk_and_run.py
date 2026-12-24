"""Tests for the ergonomic Python SDK (`plan`, `serve`, `Endpoint`), `launchpad run`,
`alias`, `smoke`, `compare`, alias-first `bench`/`logs`/`status`, and connector upgrades."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import web
from typer.testing import CliRunner

import llm_launchpad as lp
from llm_launchpad.api import DeploymentPlan, Endpoint, Launchpad
from llm_launchpad.cli.main import app as cli_app
from llm_launchpad.clients.connectors import connect_client
from llm_launchpad.core.hf_models import GgufQuantMetadata
from llm_launchpad.core.runner import run_gateway_smoke
from llm_launchpad.gateway.config import GatewayConfig, save_gateway_config
from llm_launchpad.gateway.server import GatewayServer
from llm_launchpad.gateway.store import GatewayRoute, GatewayStore


class PythonSdkTests(unittest.TestCase):
    def test_top_level_lazy_exports_and_plan(self) -> None:
        self.assertIs(lp.Launchpad, Launchpad)
        self.assertIs(lp.Endpoint, Endpoint)
        self.assertIs(lp.DeploymentPlan, DeploymentPlan)
        fake_meta = GgufQuantMetadata(
            quantizations=["Q4_K_M"],
            vram_gb_by_quant={"Q4_K_M": 6.0},
            architecture="qwen3",
        )
        with (
            patch("llm_launchpad.engines.sizer._list_hf_repo_files", return_value=["m-Q4_K_M.gguf"]),
            patch("llm_launchpad.engines.sizer.fetch_gguf_quant_metadata", return_value=fake_meta),
            patch("llm_launchpad.api._probe_local_gpu_for_spec", return_value=("RTX 4090", 1, 24.0)),
            patch("llm_launchpad.api._probe_cloud_and_ssh_supply", return_value=({}, [], [], {"L4": 0.80})),
        ):
            planned = lp.plan("bartowski/Qwen3-8B-GGUF")
        self.assertEqual(planned.alias, "qwen3-8b")
        assert planned.recommended is not None
        self.assertEqual(planned.recommended.provider, "local")
        self.assertEqual(planned.estimated_first_hour_usd, 0.0)

    def test_serve_context_manager_tears_down_on_success_and_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = GatewayStore(Path(tmp) / "gw.db")
            sdk = Launchpad(gateway_store=store)
            fake_ep = Endpoint(
                alias="eph",
                model="eph",
                base_url="http://127.0.0.1:4100",
                openai_base_url="http://127.0.0.1:4100/v1",
                anthropic_base_url="http://127.0.0.1:4100",
                api_key="llp-k",
                upstream_url="http://127.0.0.1:18000",
                provider="local",
                backend="llamacpp",
                _store_path=store.path,
            )
            down_calls: list[str] = []

            with (
                patch.object(sdk, "up", return_value=fake_ep),
                patch.object(sdk, "down", side_effect=lambda alias, **_kw: down_calls.append(alias)),
            ):
                # Normal exit tears down
                with sdk.serve("unsloth/Qwen3-4B-GGUF", reuse_existing=False) as ep:
                    self.assertEqual(ep.openai_kwargs()["base_url"], "http://127.0.0.1:4100/v1")
                    self.assertEqual(ep.anthropic_kwargs()["base_url"], "http://127.0.0.1:4100")
                    self.assertEqual(ep.env()["OPENAI_MODEL"], "eph")
                self.assertEqual(down_calls, ["eph"])

                # Exception still tears down
                with self.assertRaises(RuntimeError), sdk.serve("unsloth/Qwen3-4B-GGUF", reuse_existing=False):
                    raise RuntimeError("boom")
                self.assertEqual(down_calls, ["eph", "eph"])

            # Reuse existing route skips up() and skips down()
            store.upsert_route(GatewayRoute(alias="existing", upstream_url="http://127.0.0.1:18001", model_id="m"))
            with (
                patch.object(sdk, "up", side_effect=AssertionError("should not deploy")),
                patch.object(sdk, "down", side_effect=AssertionError("should not tear down")),
                patch("llm_launchpad.api.load_gateway_config", return_value=None),
            ):
                with sdk.serve("existing", reuse_existing=True) as reused:
                    self.assertEqual(reused.alias, "existing")


class CliWorkflowsAndConnectorsTests(unittest.TestCase):
    def test_aider_apply_and_codex_responses_wire_api(self) -> None:
        cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-key")
        routes = [GatewayRoute(alias="coder", upstream_url="http://127.0.0.1:9000", model_id="qwen")]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            res_aider = connect_client("aider", cfg, routes, apply=True, home=home)
            self.assertTrue(res_aider.applied)
            conf = (home / ".aider.conf.yml").read_text(encoding="utf-8")
            self.assertIn("openai-api-base: http://127.0.0.1:4100/v1", conf)
            self.assertIn("model: openai/coder", conf)
            # Idempotent reapply
            connect_client("aider", cfg, routes, apply=True, home=home)
            self.assertEqual((home / ".aider.conf.yml").read_text(encoding="utf-8").count("openai-api-base:"), 1)

            connect_client("codex", cfg, routes, apply=True, home=home)
            self.assertIn('wire_api = "responses"', (home / ".codex" / "config.toml").read_text(encoding="utf-8"))

    def test_cli_alias_and_run_and_alias_first_logs(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gw.db"
            cfg_path = Path(tmp) / "gw.json"
            conn_path = Path(tmp) / "connections.json"
            local_state = Path(tmp) / "local.json"
            log_file = Path(tmp) / "local-my-model.log"
            log_file.write_text("line1\nlocal model ready\n", encoding="utf-8")
            save_gateway_config(GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k"), cfg_path)
            store = GatewayStore(db_path)
            store.upsert_route(
                GatewayRoute(
                    alias="my-model",
                    provider="local",
                    backend="llamacpp",
                    upstream_url="http://127.0.0.1:18123",
                    model_id="my-model",
                )
            )
            local_state.write_text(
                json.dumps(
                    {
                        "entries": {
                            "my-model": {
                                "alias": "my-model",
                                "runner": "llama-server",
                                "pid": None,
                                "container_name": None,
                                "local_port": 18123,
                                "endpoint_api_key": "",
                                "model_id": "my-model",
                                "repo_id": "org/model",
                                "backend": "llamacpp",
                                "gpu_summary": "1x RTX 4090",
                                "log_path": str(log_file),
                                "started_at": 1.0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("llm_launchpad.gateway.config.GATEWAY_DB_PATH", db_path),
                patch("llm_launchpad.gateway.config.GATEWAY_CONFIG_PATH", cfg_path),
                patch("llm_launchpad.core.connection_store.CONNECTIONS_PATH", conn_path),
                patch("llm_launchpad.providers.local_host.local_state_path", return_value=local_state),
                patch("llm_launchpad.gateway.daemon.probe_gateway_health", return_value=None),
                patch("llm_launchpad.api.probe_gateway_health", return_value=None),
                patch("llm_launchpad.cli.up.probe_gateway_health", return_value=None),
            ):
                # alias set/list/rm
                res_set = runner.invoke(cli_app, ["alias", "set", "coder", "my-model", "--fallback", "backup"])
                self.assertEqual(res_set.exit_code, 0, res_set.output)
                res_list = runner.invoke(cli_app, ["alias", "list", "--json"])
                self.assertEqual(res_list.exit_code, 0, res_list.output)
                self.assertEqual(json.loads(res_list.output)[0]["alias"], "coder")

                # alias-first logs
                res_logs = runner.invoke(cli_app, ["logs", "coder"])
                self.assertEqual(res_logs.exit_code, 0, res_logs.output)
                self.assertIn("local model ready", res_logs.output)

                # launchpad run injects env into child process (with and without --) and propagates exit code
                res_run = runner.invoke(
                    cli_app,
                    [
                        "run",
                        "coder",
                        "--",
                        sys.executable,
                        "-c",
                        "import os; assert os.environ['OPENAI_BASE_URL'].startswith('http://127.0.0.1:18123')",
                    ],
                )
                self.assertEqual(res_run.exit_code, 0, res_run.output)

                res_run_no_sep = runner.invoke(
                    cli_app,
                    [
                        "run",
                        "coder",
                        sys.executable,
                        "-c",
                        "import os; assert os.environ['OPENAI_MODEL'] == 'my-model'",
                    ],
                )
                self.assertEqual(res_run_no_sep.exit_code, 0, res_run_no_sep.output)

                res_rm = runner.invoke(cli_app, ["alias", "rm", "coder"])
                self.assertEqual(res_rm.exit_code, 0, res_rm.output)


class SmokeAndCompareLiveGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = GatewayStore(Path(self._tmp.name) / "gw.db")
        self.cfg = GatewayConfig(host="127.0.0.1", port=0, api_key="smoke-key")

        async def _chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            if body.get("tools"):
                tool_name = body["tools"][0]["function"]["name"]
                return web.json_response(
                    {
                        "id": "cmpl-tool",
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_ok",
                                            "type": "function",
                                            "function": {"name": tool_name, "arguments": '{"city":"Tokyo"}'},
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                    }
                )
            if body.get("stream"):
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                for chunk in (
                    {"choices": [{"delta": {"content": f"OK from {body.get('model')}"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 4}},
                ):
                    await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp
            return web.json_response(
                {
                    "id": "cmpl-ok",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )

        up_app = web.Application()
        up_app.router.add_post("/v1/chat/completions", _chat)
        self.up_runner = web.AppRunner(up_app)
        await self.up_runner.setup()
        up_site = web.TCPSite(self.up_runner, "127.0.0.1", 0)
        await up_site.start()
        self.up_url = f"http://127.0.0.1:{up_site._server.sockets[0].getsockname()[1]}"  # type: ignore[union-attr]

        self.store.upsert_route(GatewayRoute(alias="model-a", upstream_url=self.up_url, model_id="mA", hourly_cost_usd=1.0))
        self.store.upsert_route(GatewayRoute(alias="model-b", upstream_url=self.up_url, model_id="mB", hourly_cost_usd=2.0))

        self.gw_runner = web.AppRunner(
            GatewayServer(self.cfg, self.store, budget_sweep_interval_seconds=None).build_app()
        )
        await self.gw_runner.setup()
        gw_site = web.TCPSite(self.gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        self.gw_port = gw_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.gw_url = f"http://127.0.0.1:{self.gw_port}"

    async def asyncTearDown(self) -> None:
        await self.gw_runner.cleanup()
        await self.up_runner.cleanup()

    async def test_run_gateway_smoke_passes_all_six_checks(self) -> None:
        import asyncio

        results = await asyncio.to_thread(
            run_gateway_smoke,
            base_url=self.gw_url,
            api_key="smoke-key",
            model="model-a",
            via_gateway=True,
        )
        self.assertEqual(len(results), 6)
        self.assertTrue(all(r.passed for r in results), [(r.name, r.passed, r.detail) for r in results])

    async def test_compare_endpoints_side_by_side(self) -> None:
        import asyncio
        from llm_launchpad.core.runner import compare_endpoints

        entries = await asyncio.to_thread(
            compare_endpoints,
            [
                ("model-a", self.gw_url, "smoke-key", "model-a", 1.0),
                ("model-b", self.gw_url, "smoke-key", "model-b", 2.0),
            ],
            prompt="Say hi",
        )
        self.assertEqual([e.alias for e in entries], ["model-a", "model-b"])
        self.assertIn("OK from mA", entries[0].reply)
        self.assertIn("OK from mB", entries[1].reply)
        self.assertIsNotNone(entries[0].est_cost_per_million_usd)


if __name__ == "__main__":
    unittest.main()

"""Tests for universal developer client connectors and interactive terminal chat."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from llm_launchpad.cli.main import app as cli_app
from llm_launchpad.clients.connectors import SUPPORTED_CLIENTS, connect_client, render_shell_env
from llm_launchpad.gateway.config import GatewayConfig
from llm_launchpad.gateway.store import GatewayRoute


class ClientConnectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-test-key")
        self.routes = [
            GatewayRoute(
                alias="coder",
                upstream_url="http://127.0.0.1:18000",
                model_id="Qwen/Qwen3-Coder",
                display_name="Qwen3 Coder",
                context_limit=65536,
                output_limit=16384,
                verified_tools=True,
                verified_vision=True,
                reasoning_enabled=True,
            )
        ]

    def test_claude_code_apply_writes_settings_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            result = connect_client("claude-code", self.cfg, self.routes, apply=True, home=home)
            self.assertTrue(result.applied)
            settings = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(settings["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:4100")
            self.assertEqual(settings["env"]["ANTHROPIC_AUTH_TOKEN"], "llp-test-key")
            self.assertEqual(settings["env"]["ANTHROPIC_MODEL"], "coder")

    def test_opencode_apply_writes_single_gateway_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            result = connect_client("opencode", self.cfg, self.routes, apply=True, home=home)
            self.assertTrue(result.applied)
            doc = json.loads((home / ".config" / "opencode" / "opencode.json").read_text(encoding="utf-8"))
            provider = doc["provider"]["llm-launchpad"]
            self.assertEqual(provider["options"]["baseURL"], "http://127.0.0.1:4100/v1")
            self.assertTrue(provider["models"]["coder"]["tool_call"])
            self.assertEqual(provider["models"]["coder"]["modalities"]["input"], ["text", "image"])

    def test_codex_apply_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            connect_client("codex", self.cfg, self.routes, apply=True, home=home)
            connect_client("codex", self.cfg, self.routes, apply=True, home=home)
            text = (home / ".codex" / "config.toml").read_text(encoding="utf-8")
            self.assertEqual(text.count("[model_providers.launchpad]"), 1)
            self.assertIn('base_url = "http://127.0.0.1:4100/v1"', text)

    def test_env_and_all_supported_clients_render_cleanly(self) -> None:
        self.assertIn("export OPENAI_BASE_URL=http://127.0.0.1:4100/v1", render_shell_env(self.cfg))
        self.assertIn("set -gx ANTHROPIC_BASE_URL http://127.0.0.1:4100", render_shell_env(self.cfg, fish=True))
        for client in SUPPORTED_CLIENTS:
            res = connect_client(client, self.cfg, self.routes)
            self.assertTrue(res.instructions)


class CliChatTests(unittest.TestCase):
    def test_single_shot_streaming_chat_with_image_and_thinking(self) -> None:
        seen_bodies: list[dict[str, object]] = []

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                seen_bodies.append(json.loads(self.rfile.read(length)))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                frames = [
                    {"choices": [{"delta": {"reasoning_content": "checking"}}]},
                    {"choices": [{"delta": {"content": "hello world"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 4}},
                ]
                for frame in frames:
                    self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with tempfile.TemporaryDirectory() as tmp:
                img = Path(tmp) / "tiny.png"
                img.write_bytes(b"\x89PNG\r\n\x1a\n")
                result = CliRunner().invoke(
                    cli_app,
                    [
                        "chat",
                        "coder",
                        "--server-url",
                        f"http://127.0.0.1:{port}",
                        "--api-key",
                        "tok",
                        "--prompt",
                        "Describe this",
                        "--image",
                        str(img),
                        "--show-thinking",
                    ],
                )
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("[thinking] checking", result.output)
            self.assertIn("hello world", result.output)
            self.assertEqual(seen_bodies[0]["model"], "coder")
            content = seen_bodies[0]["messages"][0]["content"]  # type: ignore[index]
            self.assertEqual(content[1]["type"], "image_url")
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_connect_and_env_commands(self) -> None:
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
                res_env = runner.invoke(cli_app, ["env", "--model", "coder"])
                self.assertEqual(res_env.exit_code, 0, res_env.output)
                self.assertIn("ANTHROPIC_MODEL=coder", res_env.output)
                res_list = runner.invoke(cli_app, ["connect"])
                self.assertEqual(res_list.exit_code, 0, res_list.output)
                self.assertIn("claude-code", res_list.output)


if __name__ == "__main__":
    unittest.main()

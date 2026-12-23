"""Tests for TUI Option 1 wiring to the local gateway, client connectors, and benchmark."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from llm_launchpad.gateway.config import GatewayConfig, save_gateway_config
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.protocol.models import EndpointInfo
from llm_launchpad.tui.app import TuiApp
from llm_launchpad.tui.screens.manage import (
    BenchmarkOptionsScreen,
    ConnectionInfoScreen,
    EndpointActionsScreen,
)


class _TestTuiApp(TuiApp):
    def on_mount(self) -> None:
        self._username = "alice"


class TuiGatewayWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_connection_info_shows_gateway_and_copies_claude_code_and_env(self) -> None:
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
            save_gateway_config(GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-gw-tok"), cfg_path)
            with patch("llm_launchpad.gateway.config.GATEWAY_CONFIG_PATH", cfg_path):
                app = _TestTuiApp()
                async with app.run_test(size=(120, 40)) as pilot:
                    screen = ConnectionInfoScreen(ep)
                    await app.push_screen(screen)
                    await pilot.pause()
                    markup = ConnectionInfoScreen._fields_markup(
                        {"base_url": "http://127.0.0.1:18000/v1", "model_id": "coder", "api_key": "ep-key"}
                    )
                    self.assertIn("127.0.0.1:4100", markup)
                    await pilot.press("a")
                    await pilot.pause()
                    self.assertIn("ANTHROPIC_BASE_URL=http://127.0.0.1:4100", app.clipboard)
                    await pilot.press("v")
                    await pilot.pause()
                    self.assertIn("OPENAI_BASE_URL=http://127.0.0.1:4100/v1", app.clipboard)

    async def test_endpoint_actions_opens_builtin_benchmark_screen(self) -> None:
        ep = EndpointInfo(
            name="llp-modal-coder",
            state="running",
            backend=BackendType.VLLM,
            provider=ComputeProvider.MODAL,
            instance_name="coder",
            web_url="https://alice--coder.modal.run",
            served_model_name="coder",
        )
        app = _TestTuiApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await app.push_screen(EndpointActionsScreen(ep))
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            self.assertIsInstance(app.screen, BenchmarkOptionsScreen)


if __name__ == "__main__":
    unittest.main()

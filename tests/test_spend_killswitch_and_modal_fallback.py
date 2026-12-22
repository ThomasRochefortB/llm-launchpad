"""Tests for on-machine hard --max-spend kill switches and bundled Modal catalog fallback."""

from __future__ import annotations

import os
import subprocess
import unittest
from unittest.mock import patch

from llm_launchpad.core import modal_gpu
from llm_launchpad.core.idle_watchdog import (
    WatchdogSpec,
    max_runtime_for_spend_cap,
    watchdog_script,
)


class SpendKillSwitchTests(unittest.TestCase):
    def test_max_runtime_for_spend_cap_accounts_for_transfer_and_margin(self) -> None:
        # $5.00 cap - $0.20 transfer = $4.80 compute at $2.40/hr = 2h = 7200s - 60s margin = 7140s
        self.assertEqual(
            max_runtime_for_spend_cap(5.0, 2.40, one_time_cost_usd=0.20, safety_margin_seconds=60),
            7140,
        )
        self.assertIsNone(max_runtime_for_spend_cap(None, 2.40))
        self.assertIsNone(max_runtime_for_spend_cap(5.0, 0.0))

    def test_watchdog_script_enforces_spend_cap_even_when_idle_is_off(self) -> None:
        script = watchdog_script(
            WatchdogSpec(
                metrics_url="http://127.0.0.1:8000/metrics",
                endpoint_api_key="tok",
                idle_seconds=0,
                destroy_command="true",
                runtime_dir="/tmp",
                max_runtime_seconds=300,
            )
        )
        self.assertIn("IDLE=0", script)
        self.assertIn("MAX_RUNTIME=300", script)
        self.assertIn("hard spend cap reached", script)
        # Verify valid POSIX sh syntax
        proc = subprocess.run(["sh", "-n"], input=script, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


class BundledModalCatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        modal_gpu._reset_modal_gpu_catalog_cache()

    def tearDown(self) -> None:
        modal_gpu._reset_modal_gpu_catalog_cache()

    def test_bundled_modal_prices_contain_core_skus(self) -> None:
        prices = modal_gpu.load_bundled_modal_prices()
        self.assertGreater(prices["H100"], 0)
        self.assertGreater(prices["A100-80GB"], 0)
        self.assertGreater(prices["RTX-PRO-6000"], 0)

    def test_offline_env_skips_html_scraping(self) -> None:
        with (
            patch.dict(os.environ, {"LLM_LAUNCHPAD_OFFLINE_MODAL_CATALOG": "1"}),
            patch("llm_launchpad.core.modal_gpu._fetch_modal_page_text", side_effect=AssertionError("must not scrape")),
        ):
            catalog = modal_gpu.fetch_modal_gpu_catalog()
        self.assertTrue(any(item.value == "H100" for item in catalog))

    def test_allow_bundled_fallback_survives_website_redesign(self) -> None:
        with patch("llm_launchpad.core.modal_gpu._fetch_modal_page_text", side_effect=RuntimeError("HTML changed")):
            catalog = modal_gpu.fetch_modal_gpu_catalog(allow_bundled_fallback=True)
        self.assertTrue(any(item.value == "A100-80GB" and item.stale_since is not None for item in catalog))


if __name__ == "__main__":
    unittest.main()

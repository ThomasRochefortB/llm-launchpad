"""Security boundaries that must hold independently of installed optional tools."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from llm_launchpad.cli.main import app


class BenchmarkSecurityGuards(unittest.TestCase):
    def test_cli_benchmark_rejects_invalid_concurrency_before_provider_access(self) -> None:
        with patch("llm_launchpad.cli.main._preflight") as preflight:
            result = CliRunner().invoke(
                app,
                ["benchmark", "--concurrency", "not-a-number"],
            )
        self.assertEqual(result.exit_code, 2)
        self.assertIn("Invalid concurrency value", result.output)
        preflight.assert_not_called()

    def test_cli_benchmark_direct_url_skips_cloud_provider_preflight(self) -> None:
        with (
            patch("llm_launchpad.cli.main._preflight") as preflight,
            patch("llm_launchpad.core.orchestrator.Orchestrator.benchmark", return_value=iter([])),
        ):
            result = CliRunner().invoke(
                app,
                [
                    "bench",
                    "--server-url",
                    "http://127.0.0.1:4100",
                    "--model",
                    "coder",
                    "--concurrency",
                    "1",
                ],
            )
        self.assertEqual(result.exit_code, 0)
        preflight.assert_not_called()

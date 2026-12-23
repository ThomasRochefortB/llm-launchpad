"""Regression tests for Modal CLI module fallback and Vast VRAM-banded discovery."""

from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from llm_launchpad.core.backend import ModalBackend
from llm_launchpad.core.compute_availability import load_compute_availability
from llm_launchpad.core.modal_auth import get_modal_auth_status
from llm_launchpad.core.modal_cli import (
    MODAL_MODULE_FALLBACK,
    modal_cli_command,
    resolve_modal_cli_path,
)
from llm_launchpad.core.modal_gpu import ModalGpuSpec
from llm_launchpad.core.prime_auth import PrimeConfig
from llm_launchpad.core.provider_readiness import ProviderReadiness, ProviderReadinessStage
from llm_launchpad.core.vast_auth import VastCredentials
from llm_launchpad.core.vast_backend import VastApiError, VastBackend, vast_offer_search_payload
from llm_launchpad.gateway import config as gateway_config
from llm_launchpad.protocol.enums import ComputeProvider
from llm_launchpad.protocol.models import OfferCostBreakdown, VastOffer, VastOfferQuery
from llm_launchpad.tui.demo import DemoTuiApp
from llm_launchpad.tui.screens.manage import ConnectionInfoScreen


def _offer(offer_id: str, gpu_type: str, vram_gb: float, hourly: float, count: int = 1) -> VastOffer:
    return VastOffer(
        id=offer_id,
        machine_id=f"m-{offer_id}",
        gpu_type=gpu_type,
        gpu_count=count,
        gpu_memory_gb=vram_gb,
        reliability=0.995,
        disk_gb=100,
        disk_capacity_gb=500,
        cuda_max_good=13.0,
        compute_capability=9.0,
        costs=OfferCostBreakdown(
            compute_per_hour_usd=hourly,
            disk_per_hour_usd=0.01,
            total_per_hour_usd=hourly + 0.01,
            download_per_gb_usd=0.002,
            upload_per_gb_usd=0.002,
        ),
    )


class ModalCliFallbackRegressionTests(unittest.TestCase):
    def test_falls_back_to_python_m_modal_when_binary_is_missing_from_env_and_path(self) -> None:
        with (
            tempfile.TemporaryDirectory() as empty_prefix,
            patch.object(sys, "prefix", empty_prefix),
            patch("llm_launchpad.core.modal_cli.shutil.which", return_value=None),
            patch("llm_launchpad.core.modal_cli.importlib.util.find_spec", return_value=object()),
        ):
            resolved = resolve_modal_cli_path()
            self.assertEqual(resolved, MODAL_MODULE_FALLBACK)
            self.assertEqual(modal_cli_command(resolved), [sys.executable, "-m", "modal"])
            self.assertEqual(
                ModalBackend._resolve_command(["modal", "token", "info"]),
                [sys.executable, "-m", "modal", "token", "info"],
            )

    def test_modal_auth_succeeds_via_module_fallback_without_modal_binary(self) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(list(cmd))
            if cmd[-2:] == ["profile", "current"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="thomas\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="Token valid\n", stderr="")

        with (
            patch("llm_launchpad.core.modal_auth._modal_cli_path", return_value=MODAL_MODULE_FALLBACK),
            patch("llm_launchpad.core.modal_auth.subprocess.run", side_effect=_fake_run),
        ):
            status = get_modal_auth_status()

        self.assertTrue(status.authenticated)
        self.assertEqual(status.profile, "thomas")
        self.assertEqual(seen_cmds[0][:3], [sys.executable, "-m", "modal"])
        self.assertEqual(seen_cmds[1][:3], [sys.executable, "-m", "modal"])


class VastBandedDiscoveryRegressionTests(unittest.TestCase):
    def test_search_payload_includes_gpu_ram_filter_when_requested(self) -> None:
        payload = vast_offer_search_payload(VastOfferQuery(limit=250, min_gpu_ram_mb=78_000))
        self.assertEqual(payload["gpu_ram"], {"gte": 78_000})

    def test_list_catalog_offers_queries_high_vram_bands_and_deduplicates(self) -> None:
        seen_ram_floors: list[int | None] = []
        small = _offer("101", "RTX 3060", 12.0, 0.06)
        mid = _offer("202", "L40S", 48.0, 0.72)
        large = _offer("303", "H100 SXM", 80.0, 1.85)
        rtx_pro = _offer("404", "RTX PRO 6000", 96.0, 1.40)

        def _fake_list_offers(query: VastOfferQuery | None = None) -> list[VastOffer]:
            assert query is not None
            seen_ram_floors.append(query.min_gpu_ram_mb)
            if query.min_gpu_ram_mb is None:
                return [small]
            if query.min_gpu_ram_mb == 46_000:
                return [mid, rtx_pro]
            return [rtx_pro, large]

        backend = VastBackend(VastCredentials("test-key", "env"))
        with patch.object(backend, "list_offers", side_effect=_fake_list_offers):
            offers = backend.list_catalog_offers()

        self.assertEqual(seen_ram_floors, [None, 46_000, 78_000])
        ids = [o.id for o in offers]
        self.assertEqual(ids, ["101", "202", "404", "303"])

    def test_list_catalog_offers_keeps_surviving_bands_when_one_band_fails(self) -> None:
        large = _offer("303", "H100 SXM", 80.0, 1.85)

        def _fake_list_offers(query: VastOfferQuery | None = None) -> list[VastOffer]:
            assert query is not None
            if query.min_gpu_ram_mb is None:
                raise VastApiError("HTTP 429", status_code=429)
            return [large]

        backend = VastBackend(VastCredentials("test-key", "env"))
        with patch.object(backend, "list_offers", side_effect=_fake_list_offers):
            offers = backend.list_catalog_offers()

        self.assertEqual([o.id for o in offers], ["303"])

    def test_load_compute_availability_surfaces_modal_fallback_and_high_vram_vast_offers(self) -> None:
        """End-to-end guard against the 'only 2 small models in Fast Deploy' regression."""
        seen_ram_floors: list[int | None] = []
        tiny = _offer("10", "RTX 3060", 12.0, 0.05, count=1)
        h200_8x = _offer("99", "H200", 141.0, 28.50, count=8)

        def _fake_list_offers(self: VastBackend, query: VastOfferQuery | None = None) -> list[VastOffer]:
            assert query is not None
            seen_ram_floors.append(query.min_gpu_ram_mb)
            if query.min_gpu_ram_mb is None:
                return [tiny]
            if query.min_gpu_ram_mb >= 78_000:
                return [h200_8x]
            return []

        modal_specs = (
            ModalGpuSpec(value="H200", price_per_hour_usd=4.54),
            ModalGpuSpec(value="H100", price_per_hour_usd=3.95),
        )
        modal_ready = ProviderReadiness(
            provider=ComputeProvider.MODAL,
            stage=ProviderReadinessStage.READY,
            detail="Ready",
        )

        with (
            patch(
                "llm_launchpad.core.compute_availability.resolve_modal_cli_path",
                return_value=MODAL_MODULE_FALLBACK,
            ),
            patch(
                "llm_launchpad.core.compute_availability.fetch_modal_gpu_catalog",
                return_value=modal_specs,
            ),
            patch(
                "llm_launchpad.core.compute_availability.check_modal_readiness",
                return_value=modal_ready,
            ),
            patch(
                "llm_launchpad.core.compute_availability.load_prime_config",
                return_value=PrimeConfig(api_key="pit-live-key"),
            ),
            patch(
                "llm_launchpad.core.compute_availability.resolve_vast_credentials",
                return_value=VastCredentials("vast-live-key", "file"),
            ),
            patch.object(VastBackend, "list_offers", _fake_list_offers),
        ):
            snap = load_compute_availability()

        self.assertEqual(seen_ram_floors, [None, 46_000, 78_000])
        self.assertIn(ComputeProvider.MODAL, snap.providers)
        self.assertIn(ComputeProvider.VAST, snap.providers)
        self.assertNotIn(ComputeProvider.PRIME, snap.providers)
        self.assertEqual(snap.errors, ())
        self.assertTrue(any(o.gpu_type == "H200" and o.gpu_count == 8 for o in snap.vast_offers))
        self.assertTrue(any("H200" in c.gpu_type for c in snap.configurations))


class TuiGatewayConnectionInfoRegressionTests(unittest.TestCase):
    def test_connection_info_renders_gateway_row_and_copies_claude_and_env(self) -> None:
        async def _run() -> tuple[str, list[str]]:
            with tempfile.TemporaryDirectory() as td:
                cfg_path = Path(td) / "gateway.json"
                gateway_config.save_gateway_config(
                    gateway_config.GatewayConfig(host="127.0.0.1", port=4100, api_key="lp-gw-test"),
                    path=cfg_path,
                )
                with patch.object(gateway_config, "GATEWAY_CONFIG_PATH", cfg_path):
                    app = DemoTuiApp()
                    async with app.run_test(size=(128, 40)) as pilot:
                        await pilot.pause(0.15)
                        ep = app._demo_endpoints[0]
                        app.push_screen(ConnectionInfoScreen(ep))
                        await pilot.pause(0.15)
                        fields = app.screen.query_one("#connection-info-fields")
                        rendered = str(fields.render())
                        copied: list[str] = []
                        app.copy_to_clipboard = lambda text: copied.append(text)  # type: ignore[method-assign]
                        await pilot.press("a")
                        await pilot.pause(0.05)
                        await pilot.press("v")
                        await pilot.pause(0.05)
                        return rendered, copied

        rendered, copied = asyncio.run(_run())
        self.assertIn("http://127.0.0.1:4100 (OpenAI /v1 + Anthropic /v1/messages)", rendered)
        self.assertEqual(len(copied), 2)
        self.assertIn("ANTHROPIC_BASE_URL=http://127.0.0.1:4100", copied[0])
        self.assertIn("export OPENAI_BASE_URL=http://127.0.0.1:4100/v1", copied[1])


if __name__ == "__main__":
    unittest.main()

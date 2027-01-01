from __future__ import annotations

import asyncio
import unittest
from collections.abc import Callable
from contextlib import ExitStack
from unittest.mock import patch

from textual.app import App
from textual.containers import VerticalScroll
from textual.geometry import Size
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Button, Footer, Input, OptionList, Static
from textual.widgets._footer import FooterKey

from llm_launchpad.core.compute_availability import aggregate_compute_availability
from llm_launchpad.core.provider_billing import BalanceKind, ProviderBilling
from llm_launchpad.protocol.enums import BackendType, ComputeProvider, OperationType
from llm_launchpad.protocol.models import EndpointInfo, StorageSnapshot, StoredModelInfo
from llm_launchpad.tui.app import TuiApp
from llm_launchpad.tui.responsive import HeightMode, ViewportProfile, WidthMode
from llm_launchpad.tui.screens.deploy import (
    BackendSelectScreen,
    LlamaCppDeployScreen,
    VllmDeployScreen,
)
from llm_launchpad.tui.screens.fast_deploy import FastDeployScreen
from llm_launchpad.tui.screens.main_menu import MainMenuScreen, ProviderBillingLoaded
from llm_launchpad.tui.screens.manage import (
    BenchmarkOptionsScreen,
    ConnectionInfoScreen,
    EndpointActionsScreen,
    ManageScreen,
    StatusOptionsScreen,
    StopConfirmScreen,
)
from llm_launchpad.tui.screens.monitor import MonitorScreen
from llm_launchpad.tui.screens.quick_deploy import QuickDeployScreen
from llm_launchpad.tui.screens.settings import SettingsScreen
from llm_launchpad.tui.screens.setup import SetupRequiredScreen
from llm_launchpad.tui.screens.storage import StorageDeleteConfirmScreen, StorageScreen
from llm_launchpad.tui.workers import ConnectionSummaryReady, OperationDone


class _ScreenApp(App[None]):
    CSS_PATH = TuiApp.CSS_PATH

    def __init__(self, screen: Screen) -> None:
        super().__init__()
        self._initial_screen = screen

    def on_mount(self) -> None:
        self.push_screen(self._initial_screen)

    def list_instances(self) -> list[object]:
        return []


def _viewport_test_endpoint() -> EndpointInfo:
    return EndpointInfo(
        name="vllm-test",
        app_id="ap-test",
        state="running",
        backend=BackendType.VLLM,
        web_url="https://example.test",
        endpoint_api_key="audit-example-key",
    )


def _has_ancestor(widget: Widget, ancestor_type: type[Widget]) -> bool:
    parent = widget.parent
    while isinstance(parent, Widget):
        if isinstance(parent, ancestor_type):
            return True
        parent = parent.parent
    return False


class ResponsiveLayoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_breakpoints_and_size_gate_follow_runtime_resize(self) -> None:
        screen = SettingsScreen()
        app = _ScreenApp(screen)

        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            field = screen.query_one("#scaledown-window", Input)
            field.value = "777"
            field.focus()
            await pilot.pause()

            self.assertFalse(screen.has_class("viewport-narrow"))
            await self._resize_and_settle(pilot, screen, 50, 18)
            self.assertTrue(screen.has_class("viewport-narrow"))
            self.assertTrue(screen.has_class("viewport-compact"))
            self.assertTrue(screen.has_class("viewport-minimal"))
            self.assertTrue(screen.has_class("viewport-short"))
            self.assertEqual(field.value, "777")

            await self._resize_and_settle(pilot, screen, 39, 12)
            overlay = screen.query_one("#minimum-size-overlay", Static)
            self.assertTrue(screen.has_class("viewport-too-small"))
            self.assertTrue(overlay.display)
            self.assertIn("39×12", str(overlay.content))
            self.assertIsNone(screen.focused)

            await pilot.press("x")
            self.assertEqual(field.value, "777")
            await self._resize_and_settle(pilot, screen, 140, 45)
            self.assertFalse(screen.has_class("viewport-too-small"))
            self.assertFalse(overlay.display)
            self.assertIs(screen.focused, field)
            self.assertEqual(field.value, "777")

    async def test_footer_keeps_its_hints_when_they_overflow_the_terminal(self) -> None:
        """The footer is one content row; a scrollbar would spend all of it.

        The global `*` rule gives every widget a 1-cell scrollbar, which
        outranks Textual's `Footer { scrollbar-size: 0 0 }`. Once the hints
        grew past the terminal, that row became a scrollbar and every key
        vanished -- on the main menu at 80 columns, on Fast Deploy at 100.
        """

        for screen_factory, width in (
            (MainMenuScreen, 80),
            (FastDeployScreen, 100),
        ):
            with self.subTest(screen=screen_factory.__name__, width=width):
                screen = screen_factory()
                app = _ScreenApp(screen)
                async with app.run_test(size=(width, 30)) as pilot:
                    await pilot.pause()
                    footer = screen.query_one(Footer)
                    self.assertFalse(footer.show_horizontal_scrollbar)
                    self.assertGreater(footer.content_size.height, 0)
                    keys = [
                        key
                        for key in footer.query(FooterKey)
                        if not key.has_class("-command-palette")
                    ]
                    self.assertTrue(keys)
                    self.assertGreater(keys[0].region.width, 0)
                    self.assertEqual(keys[0].region.y, footer.region.bottom - 1)

    async def test_home_details_load_billing_and_home_keeps_only_the_fleet_summary(self) -> None:
        from llm_launchpad.tui.screens.main_menu import HomeDetailsScreen

        screen = MainMenuScreen(username="alice", version="1.0")
        app = _ScreenApp(screen)
        with (
            patch.object(MainMenuScreen, "on_mount", lambda self: None),
            patch.object(MainMenuScreen, "_refresh_provider_billing") as refresh_billing,
            patch.object(app, "cached_storage_snapshot", create=True, return_value=None) as cached,
        ):
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                screen._show_deployments([])
                summary = screen.query_one("#fleet-summary-line", Static)
                self.assertIn("No active endpoints", str(summary.content))
                refresh_billing.assert_not_called()

                screen.action_toggle_details()
                await pilot.pause()
                self.assertIsInstance(app.screen, HomeDetailsScreen)
                refresh_billing.assert_called_once_with()
                billing = app.screen.query_one("#home-details-billing", Static)
                self.assertIn("checking", str(billing.content))
                modal_billing = ProviderBilling.ready(
                    ComputeProvider.MODAL, BalanceKind.SPEND_MTD, 3.25, credits_applied_usd=3.25,
                )
                screen.post_message(ProviderBillingLoaded(row=modal_billing))
                await pilot.pause()
                self.assertIn("credits used this month $3.25", str(billing.content))

                cached.return_value = StorageSnapshot(
                    llamacpp_models=[StoredModelInfo(
                        backend=BackendType.LLAMACPP,
                        model_id="alice/cached-model",
                        size_bytes=1026 * 1024**3,
                    )],
                    vllm_models=[],
                )
                screen._sync_storage_snapshot()
                self.assertIn("cache est. $0.18/mo · 1 TiB free", str(billing.content))

                await pilot.press("escape")
                for size in ((80, 24), (50, 35), (40, 12), (140, 45)):
                    with self.subTest(size=size):
                        await self._resize_and_settle(pilot, screen, *size)
                        self.assertTrue(summary.display)
                        self.assertFalse(screen.query("#home-details-billing"))
                        self.assertTrue(screen.find_widget(summary).clip.contains_region(summary.region))

    async def test_navigation_main_menu_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(
            MainMenuScreen(username="alice", version="1.0")
        )

    async def test_navigation_backend_select_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(BackendSelectScreen())

    async def test_navigation_quick_deploy_fits_supported_viewports(self) -> None:
        from tests.catalog_fixtures import STATIC_LIKE_PROFILES

        await self._assert_screen_fits_supported_viewports(
            QuickDeployScreen(STATIC_LIKE_PROFILES[0])
        )

    async def test_navigation_fast_deploy_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(FastDeployScreen())

    async def test_deployment_llamacpp_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(LlamaCppDeployScreen())

    async def test_deployment_vllm_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(VllmDeployScreen())

    async def test_deployment_settings_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(SettingsScreen())

    async def test_management_manage_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(ManageScreen())

    async def test_management_endpoint_actions_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(
            EndpointActionsScreen(_viewport_test_endpoint())
        )

    async def test_management_status_options_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(
            StatusOptionsScreen(_viewport_test_endpoint())
        )

    async def test_management_benchmark_options_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(
            BenchmarkOptionsScreen(_viewport_test_endpoint())
        )

    async def test_management_stop_confirm_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(
            StopConfirmScreen(_viewport_test_endpoint())
        )

    async def test_operational_storage_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(StorageScreen())

    async def test_operational_monitor_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(MonitorScreen("Logs"))

    async def test_completed_deploy_monitor_fits_supported_viewports(self) -> None:
        class CompletedMonitor(MonitorScreen):
            def on_mount(self) -> None:
                super().on_mount()
                self.post_message(ConnectionSummaryReady({
                    "base_url": "https://example.test/v1",
                    "model_id": "org/example",
                    "display_name": "Example model",
                    "api_key": "audit-example-key",
                }))
                self.post_message(OperationDone(OperationType.DEPLOY, success=True))

        await self._assert_screen_fits_supported_viewports(CompletedMonitor())

        screen = CompletedMonitor()
        app = _ScreenApp(screen)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            card = screen.query_one("#connection-card", VerticalScroll)
            body = screen.query_one("#connection-card-body", Static)
            for widget in (body, *card.query(Button)):
                self.assertTrue(widget.display)
                self.assertTrue(screen.find_widget(widget).clip.contains_region(widget.region))
            self.assertIn("org/example", str(body.content))
            self.assertEqual(screen.focused.id, "connection-done-btn")
            self.assertFalse(screen.log_viewer.display)
            stages = screen.query_one("#deploy-progress-stages", Static)
            self.assertFalse(stages.display)

            await pilot.press("l")
            self.assertTrue(screen.log_viewer.display)
            self.assertIs(screen.focused, screen.log_viewer.log_widget)
            await pilot.press("l")
            self.assertFalse(screen.log_viewer.display)
            self.assertEqual(screen.focused.id, "connection-done-btn")

    async def test_setup_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(SetupRequiredScreen())

    async def test_connection_info_fits_supported_viewports(self) -> None:
        await self._assert_screen_fits_supported_viewports(
            ConnectionInfoScreen(_viewport_test_endpoint())
        )

    async def test_storage_delete_fits_supported_viewports(self) -> None:
        from tests.test_storage_screen import _sample_snapshot

        await self._assert_screen_fits_supported_viewports(
            StorageDeleteConfirmScreen(_sample_snapshot().llamacpp_models[0])
        )

    async def _resize_and_settle(self, pilot, screen: Screen, width: int, height: int) -> None:
        """Resize and wait for Textual 8's debounced App._on_resize to land."""
        await pilot.resize_terminal(width, height)
        # Textual 8 debounces App._on_resize by 1/120s before forwarding the
        # Resize event to the screen; wait for the screen to adopt the new
        # size rather than racing that timer with a single pause.
        for _ in range(100):
            if (screen.region.width, screen.region.height) == (width, height):
                break
            await asyncio.sleep(0.01)
            await pilot.pause()
        else:
            self.fail(f"screen did not resize to {width}x{height}")
        await pilot.pause()

    async def _assert_screen_fits_supported_viewports(
        self,
        screen: Screen,
        *,
        exclude_sizes: set[tuple[int, int]] | None = None,
    ) -> None:
        await self._assert_screen_families_fit_supported_viewports(
            (lambda screen=screen: screen,),
            exclude_sizes=exclude_sizes,
        )

    async def _assert_screen_families_fit_supported_viewports(
        self,
        factories: tuple[Callable[[], Screen], ...],
        exclude_sizes: set[tuple[int, int]] | None = None,
    ) -> None:
        sizes = (
            (140, 45),
            (100, 30),
            (80, 24),
            (60, 20),
            (50, 40),
            (50, 35),
            (40, 12),
            (120, 16),
            (200, 15),
            (220, 60),
        )
        excluded = exclude_sizes or set()

        for factory in factories:
            screen = factory()
            app = _ScreenApp(screen)
            with ExitStack() as patches:
                if isinstance(screen, MainMenuScreen):
                    for method_name in (
                        "_refresh_modal_auth_status",
                        "_refresh_prime_auth_status",
                        "_refresh_hf_auth_status",
                        "_refresh_panels",
                        "_refresh_quick_deploy_catalog",
                        "_refresh_storage_estimate",
                    ):
                        patches.enter_context(
                            patch.object(MainMenuScreen, method_name, lambda self: None)
                        )
                if isinstance(screen, (LlamaCppDeployScreen, VllmDeployScreen)):
                    patches.enter_context(
                        patch.object(type(screen), "_refresh_gpu_types", lambda self: None)
                    )
                    patches.enter_context(
                        patch.object(
                            type(screen),
                            "_refresh_cached_models_from_storage",
                            lambda self: None,
                        )
                    )
                if isinstance(screen, VllmDeployScreen):
                    patches.enter_context(
                        patch.object(
                            VllmDeployScreen,
                            "_refresh_vllm_memory_status",
                            lambda self, *args, **kwargs: None,
                        )
                    )
                if isinstance(screen, FastDeployScreen):
                    patches.enter_context(
                        patch(
                            "llm_launchpad.tui.screens.fast_deploy.load_compute_availability",
                            return_value=aggregate_compute_availability(),
                        )
                    )
                if isinstance(screen, StorageScreen):
                    patches.enter_context(
                        patch.object(StorageScreen, "_refresh_storage_snapshot", lambda self: None)
                    )

                first_width, first_height = sizes[0]
                async with app.run_test(size=(first_width, first_height)) as pilot:
                    for index, (width, height) in enumerate(sizes):
                        if (width, height) in excluded:
                            continue
                        with self.subTest(screen=type(screen).__name__, size=(width, height)):
                            if index:
                                await self._resize_and_settle(pilot, screen, width, height)
                            self.assertEqual(screen.region.width, width)
                            self.assertEqual(screen.region.height, height)
                            self.assertFalse(screen.has_class("viewport-too-small"))

                            for widget in screen.query("*"):
                                if not widget.display or widget.region.width == 0:
                                    continue
                                if _has_ancestor(widget, Footer):
                                    continue
                                self.assertLessEqual(
                                    widget.region.right,
                                    width,
                                    f"{type(widget).__name__}#{widget.id} exceeds viewport width",
                                )
                                if _has_ancestor(widget, VerticalScroll):
                                    continue
                                self.assertLessEqual(
                                    widget.region.bottom,
                                    height,
                                    f"{type(widget).__name__}#{widget.id} exceeds viewport height",
                                )

    def test_viewport_profile_classifies_width_and_height_independently(self) -> None:
        narrow_tall = ViewportProfile.from_size(Size(50, 40))
        self.assertEqual(narrow_tall.width_mode, WidthMode.MINIMAL)
        self.assertEqual(narrow_tall.height_mode, HeightMode.TALL)
        self.assertTrue(narrow_tall.compact)
        self.assertFalse(narrow_tall.short)

        wide_shallow = ViewportProfile.from_size(Size(200, 15))
        self.assertEqual(wide_shallow.width_mode, WidthMode.WIDE)
        self.assertEqual(wide_shallow.height_mode, HeightMode.SHALLOW)
        self.assertTrue(wide_shallow.ultra_wide)
        self.assertTrue(wide_shallow.short)

    async def test_main_menu_keeps_selected_action_when_labels_compact(self) -> None:
        screen = MainMenuScreen(username="alice", version="1.0")
        app = _ScreenApp(screen)
        with patch.object(MainMenuScreen, "on_mount", lambda self: None):
            async with app.run_test(size=(140, 35)) as pilot:
                await pilot.pause()
                action_list = screen.query_one("#action-list", OptionList)
                action_list.highlighted = 2
                selected_id = str(action_list.highlighted_option.id)

                await self._resize_and_settle(pilot, screen, 50, 35)

                self.assertEqual(str(action_list.highlighted_option.id), selected_id)
                self.assertIn("Manage", str(action_list.highlighted_option.prompt))

    async def test_phone_portrait_main_menu_uses_contiguous_top_stack(self) -> None:
        screen = MainMenuScreen(username="alice", version="1.0")
        app = _ScreenApp(screen)
        with patch.object(MainMenuScreen, "on_mount", lambda self: None):
            async with app.run_test(size=(55, 60)) as pilot:
                await pilot.pause()

                header = screen.query_one("#compact-menu-header", Static)
                summary = screen.query_one("#fleet-summary-line", Static)
                footer = screen.query_one(Footer)

                self.assertTrue(header.display)
                self.assertTrue(summary.display)
                # A tall phone has the rows for the key hints; only a short one
                # (the on-screen keyboard open) gives them up.
                self.assertTrue(footer.display)
                actions = screen.query_one("#action-list", OptionList)
                self.assertLessEqual(summary.region.y - actions.region.bottom, 2)
                self.assertLess(summary.region.y, screen.region.height // 2)

                await self._resize_and_settle(pilot, screen, 55, 18)
                self.assertFalse(footer.display)


if __name__ == "__main__":
    unittest.main()

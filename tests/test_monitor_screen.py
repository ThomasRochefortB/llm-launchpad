from __future__ import annotations

import unittest
from unittest.mock import patch

from rich.cells import cell_len
from textual.app import App
from textual.screen import Screen
from textual.widgets import Button, Input, Log, Static

from llm_launchpad.protocol.enums import BackendType, ComputeProvider, DeploymentState, OperationType
from llm_launchpad.protocol.models import DeploymentConfig
from llm_launchpad.tui.screens.monitor import MonitorScreen, _connection_copy_text
from llm_launchpad.tui.widgets.log_viewer import (
    MAX_RETAINED_LOG_LINES,
    LogViewer,
    SelectableLog,
    prune_retained_items,
)
from llm_launchpad.tui.workers import (
    ConnectionSummaryReady,
    LogMessage,
    OperationDone,
    OperationError,
    StateChanged,
)
from tests.tui_helpers import resize_terminal


class _TestApp(App[None]):
    pass


class _HomeApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.home_calls = 0

    def pop_to_main_menu(self) -> None:
        self.home_calls += 1
        self.pop_screen()


class MonitorScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_finished_operation_leaves_no_in_progress_state(self) -> None:
        """The context bar outlived the operation it described.

        A completed deploy kept reading "state: publishing · Publishing
        verified endpoint" while the log below said the operation was done.
        """
        from llm_launchpad.tui.widgets.status_header import StatusHeader

        for operation, success, expected in (
            (OperationType.DEPLOY, True, "healthy"),
            (OperationType.WARMUP, True, "healthy"),
            (OperationType.STOP, True, "stopped"),
        ):
            with self.subTest(operation=operation, success=success):
                app = _TestApp()
                async with app.run_test() as pilot:
                    app.push_screen(MonitorScreen("Deploy"))
                    await pilot.pause()
                    screen = app.screen
                    assert isinstance(screen, MonitorScreen)
                    header = screen.query_one("#monitor-status-header", StatusHeader)
                    header.update_from_event(
                        state=DeploymentState.PUBLISHING,
                        operation=OperationType.WARMUP,
                        detail="Publishing verified endpoint",
                    )
                    screen.on_operation_done(
                        OperationDone(operation=operation, success=success)
                    )
                    await pilot.pause()
                    self.assertEqual(header.state, expected)
                    self.assertEqual(header.detail, "")

    async def test_a_read_only_operation_also_leaves_the_running_state(self) -> None:
        """Logs, status and benchmark were missing from the terminal-state map.

        They fell through to None, so the bar still read "state: running" while
        the pane below said "Operation complete (logs)".
        """
        from llm_launchpad.tui.widgets.status_header import StatusHeader

        for operation in (
            OperationType.LOGS,
            OperationType.STATUS,
            OperationType.BENCHMARK,
            OperationType.STORAGE_PREDOWNLOAD,
        ):
            with self.subTest(operation=operation):
                app = _TestApp()
                async with app.run_test() as pilot:
                    app.push_screen(MonitorScreen("Logs"))
                    await pilot.pause()
                    screen = app.screen
                    assert isinstance(screen, MonitorScreen)
                    header = screen.query_one("#monitor-status-header", StatusHeader)
                    header.update_from_event(
                        state=DeploymentState.RUNNING, operation=operation
                    )
                    screen.on_operation_done(
                        OperationDone(operation=operation, success=True)
                    )
                    await pilot.pause()
                    self.assertEqual(header.state, "idle")

    async def test_the_context_bar_names_the_backend_it_was_given(self) -> None:
        """Every caller knows the backend; only deploy used to say so."""
        from llm_launchpad.tui.widgets.status_header import StatusHeader

        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(
                MonitorScreen("Logs", deploy_backend=BackendType.LLAMACPP)
            )
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            header = screen.query_one("#monitor-status-header", StatusHeader)
            self.assertEqual(header.backend, "llamacpp")
            self.assertIn("llama.cpp", header.render())

    async def test_a_failed_operation_drops_the_stale_detail(self) -> None:
        # DeploymentState has no failed member, so the state it reached stands;
        # the detail must not keep advertising work that stopped.
        from llm_launchpad.tui.widgets.status_header import StatusHeader

        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen("Deploy"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            header = screen.query_one("#monitor-status-header", StatusHeader)
            header.update_from_event(
                state=DeploymentState.DEPLOYING,
                operation=OperationType.DEPLOY,
                detail="Provisioning machine",
            )
            screen.on_operation_done(
                OperationDone(operation=OperationType.DEPLOY, success=False, exit_code=1)
            )
            await pilot.pause()
            self.assertEqual(header.state, "deploying")
            self.assertEqual(header.detail, "")

    def test_log_history_prunes_in_chunks_at_the_retention_limit(self) -> None:
        lines = list(range(MAX_RETAINED_LOG_LINES + 1))

        pruned_count = prune_retained_items(lines)

        self.assertEqual(pruned_count, 1_000)
        self.assertEqual(len(lines), MAX_RETAINED_LOG_LINES - 999)
        self.assertEqual(lines[0], 1_000)

    async def test_log_lines_reflow_to_terminal_width_without_horizontal_scroll(
        self,
    ) -> None:
        app = _TestApp()
        async with app.run_test(size=(70, 30)) as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            source_line = (
                "Provisioning provider instance with "
                "an-unbroken-deployment-identifier-that-must-fold-at-the-edge"
            )
            screen.on_log_message(LogMessage(source_line))
            await pilot.pause()

            log = screen.log_viewer.log_widget
            wide_rows = log.wrapped_lines
            self.assertEqual(list(log.lines), [source_line])
            self.assertGreater(len(wide_rows), 1)
            self.assertTrue(
                all(cell_len(line) <= log.wrap_width for line in wide_rows)
            )
            self.assertEqual(log.max_scroll_x, 0)

            await resize_terminal(pilot, 45, 30)

            narrow_rows = log.wrapped_lines
            self.assertGreater(len(narrow_rows), len(wide_rows))
            self.assertTrue(
                all(cell_len(line) <= log.wrap_width for line in narrow_rows)
            )
            self.assertLessEqual(
                log.virtual_size.width,
                log.scrollable_content_region.width,
            )
            self.assertEqual(log.max_scroll_x, 0)

    async def test_log_lines_are_appended_as_plain_text(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            self.assertIsInstance(screen.log_viewer.log_widget, Log)
            screen.on_log_message(LogMessage("first line"))
            screen.on_log_message(LogMessage("stderr line", stream="stderr"))
            await pilot.pause()

            content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn("first line", content)
            self.assertIn("stderr | stderr line", content)
            title = screen.query_one("#monitor-title", Static)
            self.assertNotIn("MOUSE", str(title.content))
            view_status = screen.query_one("#monitor-view-status", Static)
            # Following is the normal state and goes unsaid.
            self.assertNotIn("PAUSED", str(view_status.content))
            self.assertIn("2 lines", str(view_status.content))

    async def test_title_has_no_input_mode_badge(self) -> None:
        app = _TestApp()
        app.mouse_enabled = False
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            title = screen.query_one("#monitor-title", Static)
            # The toolbar heads the log pane; the progress panel names the
            # operation, so the title is not repeated here.
            self.assertEqual(str(title.content), "[dim]Log[/]")

    async def test_title_shows_paused_follow_state_and_unseen_lines(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            for index in range(40):
                screen.on_log_message(LogMessage(f"line {index}"))
            await pilot.pause()

            log = screen.log_viewer.log_widget
            log.scroll_home(animate=False, immediate=True, x_axis=False)
            await pilot.pause()
            screen.on_log_message(LogMessage("new while paused"))
            await pilot.pause()

            view_status = screen.query_one("#monitor-view-status", Static)
            self.assertIn("PAUSED", str(view_status.content))
            self.assertIn("1 new line", str(view_status.content))
            self.assertIn("41 lines", str(view_status.content))

            screen.action_resume_follow()
            await pilot.pause()
            self.assertNotIn("PAUSED", str(view_status.content))
            self.assertNotIn("new line", str(view_status.content))

    async def test_log_lines_strip_ansi_escape_sequences(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_log_message(LogMessage("\x1b[0;36m(APIServer pid=4)\x1b[0;0m INFO booted"))
            await pilot.pause()

            content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn("(APIServer pid=4) INFO booted", content)
            self.assertNotIn("\x1b[0;36m", content)
            self.assertNotIn("\x1b[0;0m", content)

    async def test_clear_action_empties_log(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_log_message(LogMessage("line to clear"))
            await pilot.pause()
            self.assertGreater(screen.log_viewer.log_widget.line_count, 0)

            screen.action_clear_log()
            await pilot.pause()
            self.assertEqual(screen.log_viewer.log_widget.line_count, 0)
            view_status = screen.query_one("#monitor-view-status", Static)
            self.assertNotIn("PAUSED", str(view_status.content))
            self.assertIn("0 lines", str(view_status.content))

    async def test_operation_messages_render_without_markup(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Deploy"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_operation_done(
                OperationDone(
                    operation=OperationType.DEPLOY,
                    success=False,
                    exit_code=9,
                    detail="backend error",
                )
            )
            screen.on_operation_error(OperationError("worker failed"))
            await pilot.pause()

            content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn("Operation failed (exit code 9).", content)
            self.assertIn("Detail: backend error", content)
            self.assertIn("Press esc, q or enter to return", content)
            # Enter pops this screen like esc and q; there is no retry path.
            self.assertNotIn("retry", content)
            self.assertIn("Error: worker failed", content)
            self.assertNotIn("[red", content)
            self.assertNotIn("[green", content)
            self.assertNotIn("[dim]", content)

    async def test_a_failure_states_its_reason_once(self) -> None:
        """fail_operation sends the same sentence twice; the screen shows one.

        Every operation reports an error and then repeats it verbatim as the
        completion detail. A Vast stall message wrapped over two lines, so the
        pair took four of the twelve lines the summary box has.
        """
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Deploy"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            reason = "Vast instance stopped making progress while provisioning."
            screen.on_operation_error(OperationError(reason))
            screen.on_operation_done(
                OperationDone(
                    operation=OperationType.DEPLOY,
                    success=False,
                    exit_code=1,
                    detail=reason,
                )
            )
            await pilot.pause()

            content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn(f"Error: {reason}", content)
            self.assertNotIn(f"Detail: {reason}", content)
            # A detail that says something new is still worth the line.
            screen.on_operation_done(
                OperationDone(
                    operation=OperationType.DEPLOY,
                    success=False,
                    exit_code=1,
                    detail=f"{reason} Cleanup remains pending.",
                )
            )
            await pilot.pause()
            self.assertIn("Cleanup remains pending.", "\n".join(screen.log_viewer.log_widget.lines))

    async def test_summary_mode_normalizes_backend_log_lines(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(
                MonitorScreen(
                    title="Deploy",
                    deploy_backend=BackendType.VLLM,
                    summarize_backend_logs=True,
                    show_debug_logs=False,
                )
            )
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_state_changed(
                StateChanged(
                    state=DeploymentState.WARMING_UP,
                    operation=OperationType.WARMUP,
                    detail="warming",
                )
            )
            screen.on_log_message(LogMessage("(APIServer pid=4) INFO 02-25 03:08:40 vLLM API server version 0.13.0"))
            await pilot.pause()

            content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn("Start server", str(screen.query_one("#deploy-progress-stages", Static).render()))
            self.assertIn("warming", content)
            self.assertIn("Starting server", content)
            self.assertNotIn("vLLM API server version", content)
            self.assertNotIn("Log view: summary", content)
            self.assertEqual(screen.status_header.backend, "vllm")
            self.assertEqual(screen.status_header.state, "warming_up")
            self.assertIs(screen.status_header.parent, screen.query_one("#monitor-layout"))
            title = screen.query_one("#monitor-title", Static)
            self.assertGreater(screen.status_header.region.height, 0)
            self.assertLess(screen.status_header.region.y, title.region.y)

    async def test_summary_mode_shows_explicit_milestones_but_hides_raw_logs(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(
                MonitorScreen(
                    title="Deploy",
                    deploy_backend=BackendType.VLLM,
                    summarize_backend_logs=True,
                    show_debug_logs=False,
                )
            )
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_log_message(
                LogMessage(
                    "Selected provider offer: 1x GPU ($0.50/hr)",
                    is_milestone=True,
                )
            )
            screen.on_log_message(LogMessage("unclassified backend chatter"))
            await pilot.pause()

            content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn("GPU ready:", content)
            self.assertIn("1× GPU", content)
            self.assertIn("$0.50/hr", content)
            self.assertNotIn("Selected provider offer:", content)
            self.assertNotIn("unclassified backend chatter", content)

            screen.action_toggle_log_view()
            await pilot.pause()
            raw_content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn("unclassified backend chatter", raw_content)
            self.assertIn("raw", str(screen.query_one("#monitor-view-status", Static).content))

            screen.action_toggle_log_view()
            await pilot.pause()
            summary_content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertNotIn("unclassified backend chatter", summary_content)

    async def test_log_search_tracks_matches_and_preserves_query(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            for line in ("starting", "error one", "healthy", "error two"):
                screen.on_log_message(LogMessage(line))
            await pilot.pause()

            screen.action_search_logs()
            search = screen.query_one("#monitor-search", Input)
            search.value = "error"
            await pilot.pause()

            self.assertTrue(search.display)
            self.assertEqual(screen._search_total, 2)
            self.assertEqual(screen._search_current, 1)
            screen.action_next_search_match()
            await pilot.pause()
            self.assertEqual(screen._search_current, 2)
            self.assertIn("/error 2/2", str(screen.query_one("#monitor-view-status", Static).content))

    async def test_debug_mode_preserves_raw_backend_log_lines(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(
                MonitorScreen(
                    title="Deploy",
                    deploy_backend=BackendType.VLLM,
                    summarize_backend_logs=True,
                    show_debug_logs=True,
                )
            )
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            raw_line = "(APIServer pid=4) INFO 02-25 03:08:40 vLLM API server version 0.13.0"
            screen.on_log_message(LogMessage(raw_line))
            await pilot.pause()

            content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn(raw_line, content)
            self.assertNotIn("Preparing deployment", content)

    async def test_debug_mode_preserves_ansi_escape_sequences(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(
                MonitorScreen(
                    title="Deploy",
                    deploy_backend=BackendType.VLLM,
                    summarize_backend_logs=True,
                    show_debug_logs=True,
                )
            )
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            raw_line = "\x1b[0;36m(APIServer pid=4)\x1b[0;0m INFO booted"
            with patch.object(screen.log_viewer, "write_line") as write_line:
                screen.on_log_message(LogMessage(raw_line))

            write_line.assert_called_once_with(raw_line)

    async def test_summary_mode_failure_offers_retained_raw_logs(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(
                MonitorScreen(
                    title="Deploy",
                    deploy_backend=BackendType.LLAMACPP,
                    summarize_backend_logs=True,
                    show_debug_logs=False,
                )
            )
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            raw_detail = "llama_model_loader: loaded tensor blk.0.attn_q.weight"
            screen.on_log_message(LogMessage(raw_detail))
            screen.on_operation_done(
                OperationDone(
                    operation=OperationType.WARMUP,
                    success=False,
                    exit_code=1,
                    detail="timed out",
                )
            )
            await pilot.pause()
            await pilot.pause()

            content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn("Tip: press v (or Raw logs) to inspect the full backend log.", content)
            self.assertNotIn(raw_detail, content)

            raw_btn = screen.query_one("#failure-raw-logs-btn", Button)
            self.assertTrue(raw_btn.display)
            self.assertEqual(str(raw_btn.label), "Raw logs")

            raw_btn.press()
            await pilot.pause()
            raw_content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn(raw_detail, raw_content)
            self.assertEqual(str(raw_btn.label), "Summary")

    async def test_failed_modal_deploy_enables_retry_and_other_placement_when_safe(self) -> None:
        class _RecoveryApp(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.retried: list[DeploymentConfig] = []
                self.re_placed: list[DeploymentConfig] = []

            def retry_deployment(self, config: DeploymentConfig) -> None:
                self.retried.append(config)

            def choose_other_placement(self, config: DeploymentConfig) -> None:
                self.re_placed.append(config)

        config = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            provider=ComputeProvider.MODAL,
            repo_id="unsloth/Qwen3-4B-GGUF",
            gpu_type="A10G",
            gpu_count=1,
        )
        app = _RecoveryApp()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = MonitorScreen(
                title="Deploy",
                deploy_backend=BackendType.LLAMACPP,
                summarize_backend_logs=True,
                show_debug_logs=False,
                deployment_config=config,
            )
            app.push_screen(screen)
            await pilot.pause()
            screen.on_operation_done(
                OperationDone(OperationType.STOP, True, 0, "Stopped.", phase_only=True)
            )
            screen.on_operation_done(
                OperationDone(OperationType.DEPLOY, False, 1, "GPU timed out")
            )
            await pilot.pause()
            await pilot.pause()

            self.assertTrue(screen.check_action("retry_deploy", ()))
            self.assertTrue(screen.check_action("other_placement", ()))
            self.assertTrue(screen.query_one("#failure-retry-btn", Button).display)
            self.assertTrue(screen.query_one("#failure-placement-btn", Button).display)

            screen.action_retry_deploy()
            screen.action_other_placement()
            self.assertEqual(app.retried, [config])
            self.assertEqual(app.re_placed, [config])

    async def test_failed_vast_deploy_offers_other_placement_but_not_blind_retry(self) -> None:
        config = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            provider=ComputeProvider.VAST,
            repo_id="unsloth/Qwen3-4B-GGUF",
            gpu_type="RTX_4090",
            gpu_count=1,
        )
        app = _TestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = MonitorScreen(
                title="Deploy",
                deploy_backend=BackendType.LLAMACPP,
                summarize_backend_logs=True,
                show_debug_logs=False,
                deployment_config=config,
            )
            app.push_screen(screen)
            await pilot.pause()
            screen.on_operation_done(
                OperationDone(OperationType.STOP, True, 0, "Stopped.", phase_only=True)
            )
            screen.on_operation_done(
                OperationDone(OperationType.DEPLOY, False, 1, "SSH refused")
            )
            await pilot.pause()
            await pilot.pause()

            self.assertFalse(screen.check_action("retry_deploy", ()))
            self.assertTrue(screen.check_action("other_placement", ()))
            self.assertFalse(screen.query_one("#failure-retry-btn", Button).display)
            self.assertTrue(screen.query_one("#failure-placement-btn", Button).display)

    async def test_failed_deploy_with_live_resource_blocks_retry_and_placement(self) -> None:
        from llm_launchpad.tui.workers import ResourceAllocated

        config = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            provider=ComputeProvider.MODAL,
            repo_id="unsloth/Qwen3-4B-GGUF",
            gpu_type="A10G",
            gpu_count=1,
        )
        app = _TestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            screen = MonitorScreen(
                title="Deploy",
                deploy_backend=BackendType.LLAMACPP,
                summarize_backend_logs=True,
                show_debug_logs=False,
                deployment_config=config,
            )
            app.push_screen(screen)
            await pilot.pause()
            screen.on_resource_allocated(ResourceAllocated(app_id="ap-live"))
            screen.on_operation_done(
                OperationDone(OperationType.DEPLOY, False, 1, "cleanup failed")
            )
            await pilot.pause()
            await pilot.pause()

            self.assertFalse(screen.check_action("retry_deploy", ()))
            self.assertFalse(screen.check_action("other_placement", ()))
            self.assertFalse(screen.query_one("#failure-retry-btn", Button).display)
            self.assertFalse(screen.query_one("#failure-placement-btn", Button).display)
            body = str(screen.query_one("#failure-card-body", Static).render())
            self.assertIn("Open Manage", body)

    async def test_log_widget_is_selectable_log(self) -> None:
        """LogViewer should use SelectableLog (not plain Log) for line selection."""
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            self.assertIsInstance(screen.log_viewer.log_widget, SelectableLog)

    async def test_double_click_line_selection_copies_line_to_clipboard(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Logs"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_log_message(LogMessage("first line"))
            await pilot.pause()

            copied = screen.log_viewer.log_widget._select_line(0)
            self.assertTrue(copied)
            await pilot.pause()
            await pilot.pause()

            self.assertEqual(app.clipboard, "first line")

    def test_copy_binding_includes_terminal_safe_variants(self) -> None:
        copy_keys = {b.key for b in MonitorScreen.BINDINGS if b.action == "copy_text"}
        self.assertEqual(
            copy_keys,
            {"y", "ctrl+shift+c,super+c,meta+c,cmd+c,command+c"},
        )

    async def test_connection_card_shows_copy_actions_and_returns_home(self) -> None:
        app = _HomeApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Deploy"))
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            self.assertFalse(screen.query("#connection-card"))

            screen.on_connection_summary_ready(
                ConnectionSummaryReady(
                    {
                        "base_url": "https://example.modal.run/v1",
                        "model_id": "Qwen3-4B",
                        "display_name": "Qwen3-4B",
                        "api_key": "sk-test-key",
                    }
                )
            )
            screen.on_operation_done(
                OperationDone(operation=OperationType.DEPLOY, success=True)
            )
            await pilot.pause()

            self.assertTrue(screen.query("#connection-card"))
            body = str(screen.query_one("#connection-card-body", Static).render())
            self.assertIn("https://example.modal.run/v1", body)
            self.assertIn("sk-test-key", body)
            self.assertTrue(screen.query_one("#copy-key-btn", Button).display)
            content = "\n".join(screen.log_viewer.log_widget.lines)
            # The progress panel carries the return hint; the log does not
            # repeat it after every successful phase.
            self.assertNotIn("Press esc, q or enter to return", content)

            screen.action_copy_base_url()
            self.assertEqual(app.clipboard, "https://example.modal.run/v1")
            screen.action_copy_connection()
            self.assertIn("API key: sk-test-key", app.clipboard)
            self.assertEqual(
                _connection_copy_text(
                    {
                        "base_url": "https://example.modal.run/v1",
                        "model_id": "Qwen3-4B",
                        "display_name": "Qwen3-4B",
                        "api_key": "sk-test-key",
                    }
                ).splitlines()[0],
                "Base URL: https://example.modal.run/v1",
            )

            screen.action_finish_success()
            await pilot.pause()
            self.assertEqual(app.home_calls, 1)

    async def test_failed_operation_does_not_open_connection_card(self) -> None:
        app = _HomeApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Deploy"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_operation_done(
                OperationDone(operation=OperationType.DEPLOY, success=False, exit_code=1)
            )
            await pilot.pause()
            self.assertFalse(screen.query("#connection-card"))
            screen.action_go_back()
            await pilot.pause()
            self.assertEqual(app.home_calls, 0)

    async def test_failed_operation_enter_returns_to_the_previous_screen(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(Screen())
            app.push_screen(MonitorScreen(title="Status Check"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            self.assertEqual(len(app.screen_stack), 3)
            screen.on_operation_done(
                OperationDone(operation=OperationType.STATUS, success=False, exit_code=1)
            )
            await pilot.pause()

            screen.action_finish_success()
            await pilot.pause()

            self.assertEqual(len(app.screen_stack), 2)

    async def test_status_success_shows_result_card_with_curl(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Status Check"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            self.assertFalse(screen.query("#result-card"))

            screen.on_state_changed(
                StateChanged(DeploymentState.RUNNING, operation=OperationType.STATUS)
            )
            screen.on_log_message(LogMessage("Status: healthy (backend=vllm, url=https://x.test)"))
            screen.on_log_message(LogMessage("Test command:\ncurl https://x.test/v1/chat"))
            screen.on_operation_done(
                OperationDone(operation=OperationType.STATUS, success=True)
            )
            await pilot.pause()

            self.assertTrue(screen.query("#result-card"))
            body = str(screen.query_one("#result-card-body", Static).render())
            self.assertIn("Healthy", body)
            self.assertIn("curl https://x.test/v1/chat", body)
            title = str(screen.query_one("#result-card-title", Static).content)
            self.assertIn("Status check complete", title)

    async def test_completed_operation_prioritizes_done_and_copy_over_log_keys(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Status Check"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            self.assertFalse(screen.check_action("submit_or_finish", ()))
            screen.on_operation_done(
                OperationDone(operation=OperationType.STATUS, success=True)
            )
            await pilot.pause()
            self.assertTrue(screen.check_action("submit_or_finish", ()))
            self.assertFalse(screen.check_action("page_up_log", ()))

    async def test_failed_operation_keeps_log_navigation_reachable(self) -> None:
        # A failed operation shows no connection card, so the log pane stays
        # visible; paging it must keep working until the user collapses it.
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Deploy"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_operation_done(
                OperationDone(operation=OperationType.DEPLOY, success=False, exit_code=1)
            )
            await pilot.pause()
            self.assertFalse(screen.has_class("connection-ready"))
            self.assertTrue(screen.check_action("clear_log", ()))
            screen._log_overflows = True
            self.assertTrue(screen.check_action("page_up_log", ()))
            screen.add_class("logs-collapsed")
            self.assertFalse(screen.check_action("page_up_log", ()))

    async def test_connection_card_manage_button_routes_to_manage(self) -> None:
        class _RouteApp(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.home_calls = 0
                self.manage_calls = 0

            def pop_to_main_menu(self) -> None:
                self.home_calls += 1
                self.pop_screen()

            def action_push_manage(self) -> None:
                self.manage_calls += 1

        app = _RouteApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Deploy"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_connection_summary_ready(
                ConnectionSummaryReady(
                    {
                        "base_url": "https://example.modal.run/v1",
                        "model_id": "Qwen3-4B",
                        "display_name": "Qwen3-4B",
                    }
                )
            )
            screen.on_operation_done(
                OperationDone(operation=OperationType.DEPLOY, success=True)
            )
            await pilot.pause()

            screen.action_open_manage()

        self.assertEqual(app.home_calls, 1)
        self.assertEqual(app.manage_calls, 1)

    async def test_connection_card_stays_hidden_until_operation_succeeds(self) -> None:
        app = _HomeApp()
        async with app.run_test() as pilot:
            app.push_screen(MonitorScreen(title="Deploy"))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_connection_summary_ready(
                ConnectionSummaryReady(
                    {
                        "base_url": "https://example.modal.run/v1",
                        "model_id": "Qwen3-4B",
                        "display_name": "Qwen3-4B",
                        "api_key": "sk-test-key",
                    }
                )
            )
            await pilot.pause()
            self.assertFalse(screen.query("#connection-card"))
            screen.action_finish_success()
            await pilot.pause()
            self.assertEqual(app.home_calls, 0)

            screen.on_operation_done(
                OperationDone(operation=OperationType.DEPLOY, success=True)
            )
            await pilot.pause()
            self.assertTrue(screen.query("#connection-card"))
            screen.action_finish_success()
            await pilot.pause()
            self.assertEqual(app.home_calls, 1)

    async def test_summary_mode_marks_finished_steps_and_updates_progress_in_place(
        self,
    ) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(
                MonitorScreen(
                    title="Deploy",
                    deploy_backend=BackendType.LLAMACPP,
                    summarize_backend_logs=True,
                    show_debug_logs=False,
                )
            )
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            screen.on_log_message(
                LogMessage("Prime pod state: ACTIVE/FINISHED", is_milestone=True)
            )
            screen.on_log_message(
                LogMessage(
                    "🦙 download in progress... elapsed=20s files=1 size=2.28GiB/10.00GiB "
                    "pct=22% complete=0 inflight=1 avg_rate=12.34MiB/s"
                )
            )
            screen.on_log_message(
                LogMessage(
                    "🦙 download in progress... elapsed=40s files=1 size=3.28GiB/10.00GiB "
                    "pct=32% complete=0 inflight=1 avg_rate=12.34MiB/s"
                )
            )
            await pilot.pause()

            lines = list(screen.log_viewer.log_widget.lines)
            downloading = [line for line in lines if "Downloading model" in line]
            self.assertEqual(len(downloading), 1)
            self.assertIn("(32%)", downloading[0])
            self.assertTrue(downloading[0].startswith("· "))
            detail = str(screen.query_one("#deploy-progress-detail", Static).render())
            self.assertIn("━━━", detail)
            self.assertIn("32%", detail)
            self.assertNotIn("Preparing deployment", "\n".join(lines))
            self.assertIn("✓ Machine ready", lines)

    async def test_tunnel_readiness_does_not_complete_the_concurrent_image_build(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(
                MonitorScreen(
                    title="Deploy",
                    deploy_backend=BackendType.LLAMACPP,
                    summarize_backend_logs=True,
                    show_debug_logs=False,
                    deployment_config=DeploymentConfig(provider=ComputeProvider.PRIME),
                )
            )
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MonitorScreen)
            for line in (
                "Prime pod state: ACTIVE/FINISHED",
                "Prime runtime: building the runtime image from source",
                "Prime Tunnel: connected",
                "Prime runtime: building the runtime image from source (waiting 1m11s)",
            ):
                screen.on_log_message(LogMessage(line, is_milestone=True))
            await pilot.pause()

            lines = list(screen.log_viewer.log_widget.lines)
            building = [line for line in lines if "Building container image" in line]
            self.assertEqual(len(building), 1)
            self.assertTrue(building[0].startswith("· "))
            title = str(screen.query_one("#deploy-progress-title", Static).render())
            self.assertIn("Building container image", title)
            # The tunnel really is connected; only the build is still running.
            self.assertIn("✓ Secure endpoint connected", lines)

    async def test_blank_lines_survive_and_keep_search_offsets_aligned(self) -> None:
        """Blank separators were dropped, silently shifting every search jump.

        ``Log.write_lines`` expands each value with ``str.splitlines()``, and
        ``"".splitlines()`` is empty, so the viewer retained blank lines the
        widget never rendered and resolved match offsets against the wrong rows.
        """
        app = _TestApp()
        async with app.run_test(size=(80, 24)) as pilot:
            screen = Screen()
            app.push_screen(screen)
            await pilot.pause()
            viewer = LogViewer()
            await screen.mount(viewer)
            await pilot.pause()

            viewer.set_lines(["one", "", "two", "", "needle"], keep_follow=True)
            await pilot.pause()
            self.assertEqual(
                list(viewer.log_widget.wrapped_lines),
                ["one", "", "two", "", "needle"],
            )

            viewer.search("needle")
            await pilot.pause()
            self.assertEqual(
                viewer.log_widget.visual_row_for_line(viewer._search_matches[0]),
                viewer.log_widget.wrapped_lines.index("needle"),
            )

            viewer.write_line("")
            viewer.write_line("tail")
            await pilot.pause()
            self.assertEqual(
                list(viewer.log_widget.wrapped_lines),
                ["one", "", "two", "", "needle", "", "tail"],
            )
            self.assertEqual(len(viewer._plain_lines), len(viewer.log_widget.wrapped_lines))

    def test_footer_includes_log_navigation_bindings(self) -> None:
        visible_bindings = {
            binding.key: binding.description
            for binding in MonitorScreen.BINDINGS
            if binding.show
        }
        self.assertEqual(visible_bindings["pageup"], "Page up")
        self.assertEqual(visible_bindings["pagedown"], "Page down")
        self.assertEqual(visible_bindings["end"], "Follow")


if __name__ == "__main__":
    unittest.main()


class MonitorLaunchBackendTests(unittest.IsolatedAsyncioTestCase):
    """Every operation that opens a monitor knows which backend it runs on.

    Only deploy used to pass it, so logs, status, benchmark, stop and the two
    storage operations all opened with the context bar reading "backend: --".
    """

    async def test_every_operation_opens_its_monitor_with_a_named_backend(self) -> None:
        from llm_launchpad.core.config import ConfigStore
        from llm_launchpad.protocol.enums import ComputeProvider
        from llm_launchpad.protocol.models import EndpointInfo, StoredModelInfo
        from llm_launchpad.tui.app import TuiApp

        endpoint = EndpointInfo(
            name="llamacpp-alpha",
            backend=BackendType.LLAMACPP,
            provider=ComputeProvider.MODAL,
            app_id="ap-alpha",
            web_url="https://example.invalid/v1",
            state="deployed",
        )
        stored = StoredModelInfo(
            backend=BackendType.VLLM,
            model_id="acme/model",
            revision=None,
            quant=None,
            size_bytes=1,
            file_count=1,
            source_volume="huggingface-cache",
            paths=[],
            incomplete=False,
        )

        launchers = (
            ("logs", lambda app: app.begin_logs(endpoint), BackendType.LLAMACPP),
            ("status", lambda app: app.begin_status(endpoint), BackendType.LLAMACPP),
            ("stop", lambda app: app.begin_stop(endpoint), BackendType.LLAMACPP),
            (
                "predownload",
                lambda app: app.begin_storage_predownload(BackendType.VLLM, "acme/model"),
                BackendType.VLLM,
            ),
            ("delete", lambda app: app.begin_storage_delete(stored), BackendType.VLLM),
        )

        for label, launch, expected in launchers:
            with self.subTest(operation=label):
                with (
                    patch.object(TuiApp, "_sync_opencode", return_value=None),
                    patch.object(TuiApp, "run_worker", return_value=None),
                    patch.object(ConfigStore, "save", return_value=None),
                ):
                    app = TuiApp()
                    async with app.run_test() as pilot:
                        await pilot.pause()
                        launch(app)
                        await pilot.pause()
                        screen = app.screen
                        assert isinstance(screen, MonitorScreen)
                        self.assertEqual(screen._deploy_backend, expected)

    async def test_summary_mode_keeps_gpu_scheduling_wait_and_reports_stopped_resource_after_cleanup(
        self,
    ) -> None:
        app = _TestApp()
        async with app.run_test(size=(105, 30)) as pilot:
            screen = MonitorScreen(
                title="Deploy",
                deploy_backend=BackendType.LLAMACPP,
                summarize_backend_logs=True,
                show_debug_logs=False,
                deployment_config=DeploymentConfig(
                    backend=BackendType.LLAMACPP,
                    provider=ComputeProvider.MODAL,
                    gpu_type="RTX-PRO-6000",
                    gpu_count=8,
                    do_deploy=True,
                    do_warmup=True,
                ),
            )
            app.push_screen(screen)
            await pilot.pause()

            screen.on_operation_done(
                OperationDone(OperationType.DEPLOY, True, 0, "", phase_only=True)
            )
            screen.on_state_changed(
                StateChanged(
                    DeploymentState.QUEUED,
                    OperationType.WARMUP,
                    "Waiting for GPU scheduling (GPU_RTX_PRO_6000)",
                )
            )
            screen.on_log_message(LogMessage("Waiting for GPU scheduling (GPU_RTX_PRO_6000)"))
            timeout_detail = (
                "Timed out after 1800s (Waiting for GPU scheduling (GPU_RTX_PRO_6000)). "
                "Last error: Read timed out."
            )
            screen.on_operation_error(OperationError(timeout_detail))
            screen.on_operation_done(
                OperationDone(OperationType.WARMUP, False, 1, timeout_detail, phase_only=True)
            )
            screen.on_log_message(
                LogMessage("Certification failed; cleaning up failed Modal deployment.")
            )
            screen.on_operation_done(
                OperationDone(OperationType.STOP, True, 0, "Stopped.", phase_only=True)
            )
            screen.on_operation_done(
                OperationDone(OperationType.DEPLOY, False, 1, timeout_detail, phase_only=False)
            )
            await pilot.pause()
            await pilot.pause()

            log_content = "\n".join(screen.log_viewer.log_widget.lines)
            self.assertIn("Waiting for GPU scheduling (GPU_RTX_PRO_6000)", log_content)
            self.assertIn("Operation failed (exit code 1).", log_content)
            self.assertNotIn("exit code 0", log_content)
            card_body = str(screen.query_one("#failure-card-body", Static).render())
            self.assertIn("Timed out after 1800s", card_body)
            self.assertIn("Stopped.", card_body)
            self.assertNotIn("Allocated; may still be running", card_body)

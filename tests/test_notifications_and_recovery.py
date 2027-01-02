"""Tests for completion notifications and actionable deployment failure recovery."""

from __future__ import annotations

import io
import os
import subprocess
import unittest
from unittest.mock import patch

from textual.app import App
from textual.widgets import Switch

from llm_launchpad.core.config import ConfigStore
from llm_launchpad.core.notifications import (
    detect_multiplexer,
    emit_terminal_notification,
    format_deployment_notification,
    osc_9_sequence,
    sanitize_notification_text,
    send_desktop_notification,
    terminal_notification_sequence,
    wrap_terminal_passthrough,
)
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.protocol.models import DeploymentConfig, LaunchpadSettings
from llm_launchpad.tui.app import TuiApp
from llm_launchpad.tui.screens.fast_deploy import FastDeployScreen
from llm_launchpad.tui.screens.monitor import MonitorScreen
from llm_launchpad.tui.screens.settings import SettingsScreen


class NotificationHelpersTests(unittest.TestCase):
    def test_sanitize_strips_control_chars_and_osc_delimiters(self) -> None:
        dirty = "Model ready\x1b]52;c;evil\x07\nnext;line"
        cleaned = sanitize_notification_text(dirty)
        self.assertNotIn("\x1b", cleaned)
        self.assertNotIn("\x07", cleaned)
        self.assertNotIn(";", cleaned)
        self.assertNotIn("\n", cleaned)
        self.assertIn("Model ready", cleaned)

    def test_terminal_notification_sequence_wraps_tmux_and_screen(self) -> None:
        plain = terminal_notification_sequence("LLM Launchpad", "Qwen3 ready")
        self.assertEqual(plain, "\x07\x1b]9;LLM Launchpad: Qwen3 ready\x07")

        tmux = terminal_notification_sequence("LLM Launchpad", "Qwen3 ready", tmux=True)
        self.assertTrue(tmux.startswith("\x07\x1bPtmux;"))
        self.assertTrue(tmux.endswith("\x1b\\"))
        self.assertIn("\x1b\x1b]9;LLM Launchpad: Qwen3 ready\x07", tmux)

        screen = terminal_notification_sequence("LLM Launchpad", "Qwen3 ready", screen=True)
        self.assertEqual(
            screen,
            f"\x07{wrap_terminal_passthrough(osc_9_sequence('LLM Launchpad: Qwen3 ready'), screen=True)}",
        )

    def test_format_deployment_notification_for_success_and_failure(self) -> None:
        config = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            provider=ComputeProvider.MODAL,
            served_model_name="Qwen3-32B",
        )
        title, body = format_deployment_notification(config, success=True)
        self.assertEqual(title, "LLM Launchpad")
        self.assertEqual(body, "Qwen3-32B is ready on Modal")

        title, fail_body = format_deployment_notification(
            config, success=False, detail="Timed out waiting for GPU"
        )
        self.assertEqual(title, "LLM Launchpad")
        self.assertIn("Qwen3-32B failed on Modal", fail_body)
        self.assertIn("Timed out waiting for GPU", fail_body)

    def test_emit_terminal_notification_writes_to_custom_writer(self) -> None:
        buf = io.StringIO()
        ok = emit_terminal_notification(
            "LLM Launchpad",
            "Model ready",
            writer=buf,
            env={"TMUX": "/tmp/tmux-1000/default,123,0"},
        )
        self.assertTrue(ok)
        self.assertIn("\x1bPtmux;", buf.getvalue())
        self.assertIn("Model ready", buf.getvalue())

    def test_launchpad_settings_notify_on_complete_round_trip(self) -> None:
        default = LaunchpadSettings.from_dict({})
        self.assertTrue(default.notify_on_complete)

        disabled = LaunchpadSettings(notify_on_complete=False)
        reloaded = LaunchpadSettings.from_dict(disabled.to_dict())
        self.assertFalse(reloaded.notify_on_complete)

    def test_sanitize_truncates_and_collapses_whitespace(self) -> None:
        self.assertEqual(sanitize_notification_text("  hello\n\tworld  "), "hello world")
        truncated = sanitize_notification_text("a" * 200, max_length=10)
        self.assertEqual(truncated, "aaaaaaaaa…")
        self.assertEqual(len(truncated), 10)
        self.assertEqual(sanitize_notification_text("a" * 4 + " " + "b" * 10, max_length=10), "aaaa bbbb…")
        self.assertEqual(terminal_notification_sequence("", ""), "")
        self.assertEqual(
            terminal_notification_sequence("\x1b\x07", "  \n "),
            "",
        )

    def test_format_deployment_notification_uses_fallback_target_and_sanitizes_detail(self) -> None:
        config = DeploymentConfig(
            backend=BackendType.VLLM,
            provider=ComputeProvider.MODAL,
            app_name="demo-app",
        )
        title, body = format_deployment_notification(config, success=False)
        self.assertEqual(title, "LLM Launchpad")
        self.assertEqual(body, f"demo-app failed on {config.provider.display_name}")

        _title, dirty_body = format_deployment_notification(
            config,
            success=False,
            detail="failed\x1b]52;c;evil\x07\nnext;line",
        )
        self.assertIn("demo-app failed on Modal", dirty_body)
        self.assertNotIn("\x1b", dirty_body)
        self.assertNotIn("\x07", dirty_body)
        self.assertNotIn(";", dirty_body)
        self.assertNotIn("\n", dirty_body)
        self.assertIn("failed", dirty_body)

        _title, long_body = format_deployment_notification(
            config,
            success=False,
            detail="x" * 200,
        )
        self.assertTrue(long_body.endswith("…"))
        self.assertLessEqual(len(long_body), len("demo-app failed on Modal: ") + 90)

    def test_detect_multiplexer_prefers_tmux_over_screen(self) -> None:
        self.assertEqual(detect_multiplexer({}), (False, False))
        self.assertEqual(detect_multiplexer({"TMUX": "/tmp/tmux-1000/default,1,0"}), (True, False))
        self.assertEqual(detect_multiplexer({"TERM": "screen-256color"}), (False, True))
        self.assertEqual(
            detect_multiplexer({"TMUX": "/tmp/tmux", "TERM": "screen-256color"}),
            (True, False),
        )

    def test_emit_terminal_notification_returns_false_for_bad_or_missing_writers(self) -> None:
        class _BrokenWriter:
            def write(self, _text: str) -> None:
                raise OSError("stdout closed")

        self.assertFalse(
            emit_terminal_notification("LLM Launchpad", "ready", writer=_BrokenWriter())
        )
        self.assertFalse(
            emit_terminal_notification("LLM Launchpad", "ready", writer=object())
        )
        with patch("llm_launchpad.core.notifications.sys.stdout") as stdout:
            stdout.isatty.return_value = False
            self.assertFalse(emit_terminal_notification("LLM Launchpad", "ready"))
        stdout.write.assert_not_called()


class DesktopNotificationSenderTests(unittest.TestCase):
    """Platform selection and argv construction for the OS notification sender."""

    def test_macos_uses_osascript_with_sanitized_arguments(self) -> None:
        dirty_title = "Model\x1b]52;c;evil\x07"
        dirty_body = "Qwen3 ready; rm -rf /\n" + "x" * 200
        with (
            patch.dict(os.environ, {"LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": ""}),
            patch("llm_launchpad.core.notifications.sys.platform", "darwin"),
            patch(
                "llm_launchpad.core.notifications.shutil.which",
                return_value="/usr/bin/osascript",
            ) as which,
            patch("llm_launchpad.core.notifications.subprocess.Popen") as popen,
        ):
            self.assertTrue(send_desktop_notification(dirty_title, dirty_body))

        which.assert_called_once_with("osascript")
        popen.assert_called_once()
        argv = popen.call_args.args[0]
        self.assertEqual(argv[:2], ["osascript", "-e"])
        self.assertIn("display notification (item 2 of argv)", argv[2])
        safe_title = sanitize_notification_text(dirty_title, max_length=60)
        safe_body = sanitize_notification_text(dirty_body, max_length=140)
        self.assertEqual(argv[3:], [safe_title, safe_body])
        for value in (argv[3], argv[4]):
            self.assertNotIn("\x1b", value)
            self.assertNotIn("\x07", value)
            self.assertNotIn(";", value)
            self.assertNotIn("\n", value)
        self.assertLessEqual(len(argv[3]), 60)
        self.assertLessEqual(len(argv[4]), 140)
        self.assertIs(popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
        self.assertIs(popen.call_args.kwargs["stdout"], subprocess.DEVNULL)
        self.assertIs(popen.call_args.kwargs["stderr"], subprocess.DEVNULL)

    def test_macos_skips_when_osascript_is_unavailable(self) -> None:
        with (
            patch.dict(os.environ, {"LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": ""}),
            patch("llm_launchpad.core.notifications.sys.platform", "darwin"),
            patch("llm_launchpad.core.notifications.shutil.which", return_value=None) as which,
            patch("llm_launchpad.core.notifications.subprocess.Popen") as popen,
        ):
            self.assertFalse(send_desktop_notification("LLM Launchpad", "Qwen3 ready"))
        which.assert_called_once_with("osascript")
        popen.assert_not_called()

    def test_linux_uses_notify_send_when_graphical_session_is_present(self) -> None:
        for session_key in ("DISPLAY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS"):
            env = {
                "LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": "",
                "DISPLAY": "",
                "WAYLAND_DISPLAY": "",
                "DBUS_SESSION_BUS_ADDRESS": "",
                session_key: ":0",
            }
            with (
                self.subTest(session_key=session_key),
                patch.dict(os.environ, env, clear=True),
                patch("llm_launchpad.core.notifications.sys.platform", "linux"),
                patch(
                    "llm_launchpad.core.notifications.shutil.which",
                    return_value="/usr/bin/notify-send",
                ) as which,
                patch("llm_launchpad.core.notifications.subprocess.Popen") as popen,
            ):
                self.assertTrue(send_desktop_notification("LLM Launchpad", "Qwen3 ready"))

            which.assert_called_once_with("notify-send")
            popen.assert_called_once()
            self.assertEqual(
                popen.call_args.args[0],
                ["notify-send", "--app-name=LLM Launchpad", "--", "LLM Launchpad", "Qwen3 ready"],
            )
            self.assertIs(popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
            self.assertIs(popen.call_args.kwargs["stdout"], subprocess.DEVNULL)
            self.assertIs(popen.call_args.kwargs["stderr"], subprocess.DEVNULL)

    def test_linux_requires_a_graphical_session(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": "",
                    "DISPLAY": "",
                    "WAYLAND_DISPLAY": "",
                    "DBUS_SESSION_BUS_ADDRESS": "",
                },
                clear=True,
            ),
            patch("llm_launchpad.core.notifications.sys.platform", "linux"),
            patch(
                "llm_launchpad.core.notifications.shutil.which",
                return_value="/usr/bin/notify-send",
            ),
            patch("llm_launchpad.core.notifications.subprocess.Popen") as popen,
        ):
            self.assertFalse(send_desktop_notification("LLM Launchpad", "Qwen3 ready"))
        popen.assert_not_called()

    def test_linux_skips_when_notify_send_is_unavailable(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": "",
                    "DISPLAY": ":0",
                    "WAYLAND_DISPLAY": "",
                    "DBUS_SESSION_BUS_ADDRESS": "",
                },
                clear=True,
            ),
            patch("llm_launchpad.core.notifications.sys.platform", "linux"),
            patch("llm_launchpad.core.notifications.shutil.which", return_value=None) as which,
            patch("llm_launchpad.core.notifications.subprocess.Popen") as popen,
        ):
            self.assertFalse(send_desktop_notification("LLM Launchpad", "Qwen3 ready"))
        which.assert_called_once_with("notify-send")
        popen.assert_not_called()

    def test_honors_explicit_environment_opt_out(self) -> None:
        for value in ("1", "true", "TRUE", " yes "):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": value}),
                patch("llm_launchpad.core.notifications.sys.platform", "darwin"),
                patch("llm_launchpad.core.notifications.shutil.which") as which,
                patch("llm_launchpad.core.notifications.subprocess.Popen") as popen,
            ):
                self.assertFalse(send_desktop_notification("LLM Launchpad", "Qwen3 ready"))
            which.assert_not_called()
            popen.assert_not_called()

    def test_unsupported_platform_and_blank_text_are_noops(self) -> None:
        with (
            patch.dict(os.environ, {"LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": ""}),
            patch("llm_launchpad.core.notifications.sys.platform", "win32"),
            patch("llm_launchpad.core.notifications.shutil.which") as which,
            patch("llm_launchpad.core.notifications.subprocess.Popen") as popen,
        ):
            self.assertFalse(send_desktop_notification("LLM Launchpad", "Qwen3 ready"))
            self.assertFalse(send_desktop_notification("\x1b\x07;;", "  \n\t "))
            which.assert_not_called()
            popen.assert_not_called()

    def test_popen_failure_never_raises(self) -> None:
        with (
            patch.dict(os.environ, {"LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": ""}),
            patch("llm_launchpad.core.notifications.sys.platform", "darwin"),
            patch(
                "llm_launchpad.core.notifications.shutil.which",
                return_value="/usr/bin/osascript",
            ),
            patch(
                "llm_launchpad.core.notifications.subprocess.Popen",
                side_effect=OSError("cannot spawn"),
            ),
        ):
            self.assertFalse(send_desktop_notification("LLM Launchpad", "Qwen3 ready"))


class NotificationSettingsScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_settings_screen_persists_notify_on_complete(self) -> None:
        class _App(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self._confirm_quit = True
                self._notify_on_complete = True

        app = _App()
        async with app.run_test(size=(100, 40)) as pilot:
            screen = SettingsScreen()
            app.push_screen(screen)
            await pilot.pause()

            toggle = screen.query_one("#notify-on-complete", Switch)
            self.assertTrue(toggle.value)
            toggle.value = False
            screen._save()

            self.assertFalse(app._notify_on_complete)
            self.assertFalse(ConfigStore().load().notify_on_complete)


class TuiAppRecoveryAndNotificationTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_deployment_resets_ephemeral_fields_and_redeploys(self) -> None:
        started: list[DeploymentConfig] = []

        with (
            patch.object(TuiApp, "begin_deploy", side_effect=started.append),
            patch.object(TuiApp, "_sync_opencode", return_value=None),
            patch.object(TuiApp, "run_worker", return_value=None),
        ):
            app = TuiApp()
            async with app.run_test() as pilot:
                await pilot.pause()
                original = DeploymentConfig(
                    backend=BackendType.LLAMACPP,
                    provider=ComputeProvider.MODAL,
                    repo_id="unsloth/Qwen3-4B-GGUF",
                    endpoint_api_key="old-secret",
                    tool_calling="failed",
                    retry_allowed=False,
                )
                app.push_screen(MonitorScreen(title="Deploy", deployment_config=original))
                await pilot.pause()

                app.retry_deployment(original)
                await pilot.pause()

                self.assertEqual(len(started), 1)
                retried = started[0]
                self.assertIsNone(retried.endpoint_api_key)
                self.assertIsNone(retried.tool_calling)
                self.assertTrue(retried.retry_allowed)
                self.assertEqual(retried.repo_id, original.repo_id)

    async def test_choose_other_placement_opens_fast_deploy_for_catalog_model(self) -> None:
        with (
            patch.object(TuiApp, "_catalog_model_id_for_config", return_value="qwen3-4b"),
            patch.object(TuiApp, "_sync_opencode", return_value=None),
            patch.object(TuiApp, "run_worker", return_value=None),
        ):
            app = TuiApp()
            async with app.run_test() as pilot:
                await pilot.pause()
                config = DeploymentConfig(
                    backend=BackendType.LLAMACPP,
                    provider=ComputeProvider.VAST,
                    repo_id="unsloth/Qwen3-4B-GGUF",
                    max_context_tokens=32768,
                )
                app.push_screen(MonitorScreen(title="Deploy", deployment_config=config))
                await pilot.pause()

                app.choose_other_placement(config)
                await pilot.pause()

                self.assertIsInstance(app.screen, FastDeployScreen)
                assert isinstance(app.screen, FastDeployScreen)
                self.assertEqual(app.screen._initial_model_id, "qwen3-4b")
                self.assertEqual(app.screen._context_tokens, 32768)

    async def test_notify_deployment_finished_respects_setting_and_emits_osc9(self) -> None:
        written: list[str] = []

        with (
            patch.object(TuiApp, "_sync_opencode", return_value=None),
            patch.object(TuiApp, "run_worker", return_value=None),
            patch("llm_launchpad.core.notifications.send_desktop_notification") as desktop_notify,
        ):
            app = TuiApp()
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app._driver is not None
                with patch.object(app._driver, "write", side_effect=written.append):
                    config = DeploymentConfig(
                        backend=BackendType.VLLM,
                        provider=ComputeProvider.MODAL,
                        model_name="Qwen/Qwen3-4B",
                    )
                    app._notify_on_complete = True
                    app.notify_deployment_finished(config, success=True)
                    self.assertEqual(len(written), 1)
                    self.assertIn("\x1b]9;", written[0])
                    self.assertIn("Qwen/Qwen3-4B is ready on Modal", written[0])

                    written.clear()
                    app._notify_on_complete = False
                    app.notify_deployment_finished(config, success=True)
                    self.assertEqual(written, [])
            # Headless test runs never dispatch a native desktop notification.
            desktop_notify.assert_not_called()

    def test_notify_deployment_finished_dispatches_desktop_when_enabled_and_not_headless(self) -> None:
        app = TuiApp()
        config = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            provider=ComputeProvider.MODAL,
            app_name="plain-fail",
        )
        with (
            patch.object(app, "notify"),
            patch("llm_launchpad.core.notifications.emit_terminal_notification") as terminal,
            patch(
                "llm_launchpad.core.notifications.send_desktop_notification",
                return_value=False,
            ) as desktop,
        ):
            app._notify_on_complete = True
            app.notify_deployment_finished(config, success=False, detail="Deployment failed.")
            desktop.assert_called_once_with(
                "LLM Launchpad",
                "plain-fail failed on Modal: Deployment failed.",
            )
            terminal.assert_not_called()

            desktop.reset_mock()
            app._notify_on_complete = False
            app.notify_deployment_finished(config, success=True)
            desktop.assert_not_called()
            terminal.assert_not_called()


if __name__ == "__main__":
    unittest.main()

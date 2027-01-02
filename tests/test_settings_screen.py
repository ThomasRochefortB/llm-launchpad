from __future__ import annotations

import unittest

from textual.app import App
from textual.widgets import Input, Static

from llm_launchpad.core.config import ConfigSaveResult
from llm_launchpad.tui.screens.settings import SettingsScreen
from tests.tui_helpers import wait_until


class _TestApp(App[None]):
    pass


class SettingsScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_save_scaledown_persists_settings(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(SettingsScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, SettingsScreen)

            screen.query_one("#scaledown-window", Input).value = "900"
            saved: dict[str, object] = {}

            def fake_save_result(settings: object) -> ConfigSaveResult:
                saved["settings"] = settings
                return ConfigSaveResult(success=True, path=screen._store.path)

            screen._store.save_result = fake_save_result  # type: ignore[method-assign]
            screen._save()

            saved_settings = saved.get("settings")
            self.assertIsNotNone(saved_settings)
            assert saved_settings is not None
            self.assertEqual(saved_settings.scaledown_window, 900)
            feedback = str(screen.query_one("#save-feedback", Static).content)
            self.assertIn("Settings saved", feedback)

    async def test_invalid_scaledown_shows_error(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(SettingsScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, SettingsScreen)

            screen.query_one("#scaledown-window", Input).value = "nope"
            screen._save()

            feedback = str(screen.query_one("#save-feedback", Static).content)
            self.assertIn("Idle timeout", feedback)
            self.assertTrue(screen.query_one("#scaledown-window", Input).has_class("-invalid"))

    async def test_scaledown_accepts_human_durations(self) -> None:
        from llm_launchpad.tui.screens.settings import parse_scaledown_window

        self.assertEqual(parse_scaledown_window("900"), 900)
        self.assertEqual(parse_scaledown_window("90s"), 90)
        self.assertEqual(parse_scaledown_window("30m"), 1800)
        self.assertEqual(parse_scaledown_window("2h"), 7200)
        with self.assertRaises(ValueError):
            parse_scaledown_window("nope")


if __name__ == "__main__":
    unittest.main()


class SettingsArrowNavigationTests(unittest.IsolatedAsyncioTestCase):
    """Every control here has to be reachable without a tab key.

    This screen had no arrow navigation at all: focus started in an input and
    the arrows moved nothing, so everything below was tab-only. On a phone
    keyboard tab is a modifier-bar item -- and this is the screen where mouse
    support gets switched on when taps are being ignored, so it is the last
    place that should require one.
    """

    async def test_arrows_reach_the_quit_switch_and_the_save_button(self) -> None:
        app = _TestApp()
        async with app.run_test(size=(52, 30)) as pilot:
            app.push_screen(SettingsScreen())
            await pilot.pause()
            await pilot.pause()

            reached = []
            for _ in range(8):
                await pilot.press("down")
                await pilot.pause()
                reached.append(getattr(app.focused, "id", None))

            self.assertIn("confirm-quit", reached)
            self.assertIn("rental-idle-shutdown", reached)
            self.assertIn("save-btn", reached)

    async def test_up_walks_back(self) -> None:
        app = _TestApp()
        async with app.run_test(size=(52, 30)) as pilot:
            app.push_screen(SettingsScreen())
            await pilot.pause()
            await pilot.pause()
            start = getattr(app.focused, "id", None)

            await pilot.press("down")
            await pilot.pause()
            moved = getattr(app.focused, "id", None)
            await pilot.press("up")
            await pilot.pause()

            self.assertNotEqual(moved, start)
            self.assertEqual(getattr(app.focused, "id", None), start)


class KeyboardSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_settings_has_no_mouse_toggle(self) -> None:
        app = _TestApp()
        async with app.run_test(size=(52, 30)) as pilot:
            app.push_screen(SettingsScreen())
            await pilot.pause()
            self.assertFalse(app.screen.query("#tui-mouse"))


def test_idle_timeout_is_shown_as_a_duration_that_parses_back() -> None:
    from llm_launchpad.tui.screens.settings import format_scaledown_window, parse_scaledown_window

    for seconds, text in ((1800, "30m"), (7200, "2h"), (90, "90s"), (0, "0s")):
        assert format_scaledown_window(seconds) == text
        assert parse_scaledown_window(text) == seconds


class RentalIdleSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_rental_idle_shutdown_and_prime_opt_in_round_trip(self) -> None:
        from textual.widgets import Input, Switch

        from llm_launchpad.core.config import ConfigStore
        from llm_launchpad.tui.screens.settings import SettingsScreen

        app = _TestApp()
        async with app.run_test(size=(100, 40)) as pilot:
            screen = SettingsScreen()
            app.push_screen(screen)
            await pilot.pause()
            self.assertEqual(screen.query_one("#rental-idle-shutdown", Input).value, "1h")
            screen.query_one("#rental-idle-shutdown", Input).value = "off"
            screen.query_one("#prime-self-terminate", Switch).value = True
            screen._save()
        saved = ConfigStore().load()
        self.assertEqual(saved.rental_idle_shutdown, 0)
        self.assertTrue(saved.prime_self_terminate)

    async def test_an_unreadable_rental_window_is_rejected_in_place(self) -> None:
        from textual.widgets import Input

        from llm_launchpad.core.config import ConfigStore
        from llm_launchpad.tui.screens.settings import SettingsScreen

        app = _TestApp()
        async with app.run_test(size=(100, 40)) as pilot:
            screen = SettingsScreen()
            app.push_screen(screen)
            await pilot.pause()
            await wait_until(
                pilot,
                lambda: screen._accepting_edits,
                description="settings screen mounted",
            )
            field = screen.query_one("#rental-idle-shutdown", Input)
            feedback = screen.query_one("#save-feedback", Static)
            field.value = "soon"
            await wait_until(
                pilot,
                lambda: screen._dirty,
                description="rental idle edit Changed event",
            )
            screen._save()
            await wait_until(
                pilot,
                lambda: (
                    field.has_class("-invalid")
                    and "Rental idle shutdown" in str(feedback.content)
                ),
                description="invalid rental idle field feedback",
            )
            self.assertTrue(field.has_class("-invalid"))
        self.assertEqual(ConfigStore().load().rental_idle_shutdown, 3600)

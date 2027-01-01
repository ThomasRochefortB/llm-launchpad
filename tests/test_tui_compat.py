"""Focused tests for the Textual compatibility helpers."""

from __future__ import annotations

import unittest

from textual.widgets import Static

from llm_launchpad.tui.compat import install, static_content


class StaticContentCompatTests(unittest.TestCase):
    def test_reads_native_static_content(self) -> None:
        static = Static("initial")
        self.assertEqual(static_content(static), "initial")
        static.update("updated")
        self.assertEqual(static_content(static), "updated")

    def test_falls_back_to_legacy_private_content(self) -> None:
        class _LegacyStatic:
            _content = "legacy"

        self.assertEqual(static_content(_LegacyStatic()), "legacy")

    def test_install_does_not_shadow_native_static_content(self) -> None:
        original = Static.content
        install()
        self.assertIs(Static.content, original)
        self.assertEqual(static_content(Static("native")), "native")


if __name__ == "__main__":
    unittest.main()

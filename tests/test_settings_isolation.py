"""Guard: no test may touch the real ~/.llm_launchpad directory.

These caches hold live product state -- OpenCode registrations, deployment
connection summaries, Prime SSH key material,
and the Fast Deploy catalog. Reading one makes a test depend on the developer's
machine; writing one edits the installed product. Both have happened, so this
enumerates every SETTINGS_DIR-derived path and fails when one is not isolated.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
import unittest

import llm_launchpad

# Bound at import time, before the isolation fixture runs, so this is the real
# ~/.llm_launchpad. That is deliberate: it is the location leaks are measured
# against. Read config.SETTINGS_DIR at call time to see the redirected value.
from llm_launchpad.core.config import SETTINGS_DIR as REAL_SETTINGS_DIR

REAL_HOME = Path.home()
REAL_PROTECTED_ROOTS: tuple[Path, ...] = (
    REAL_SETTINGS_DIR,
    REAL_HOME / ".config" / "llm-launchpad",
    REAL_HOME / ".config" / "opencode",
    REAL_HOME / ".claude",
    REAL_HOME / ".codex",
    REAL_HOME / ".prime",
)


def _is_under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _settings_default_arguments() -> dict[str, Path]:
    """Return every function default still pointing inside the real settings dir.

    A ``path: Path = CONNECTIONS_PATH`` default is evaluated at import, so the
    isolation fixture's monkeypatch of the module attribute never reaches it and
    the call writes the developer's live state. That is not hypothetical: it put
    a fabricated deployment, API key included, into a real connection store.
    """

    import inspect

    found: dict[str, Path] = {}
    for info in pkgutil.walk_packages(
        llm_launchpad.__path__, prefix=f"{llm_launchpad.__name__}."
    ):
        try:
            module = importlib.import_module(info.name)
        except Exception:
            continue
        for attribute, value in vars(module).items():
            if not inspect.isfunction(value) or value.__module__ != info.name:
                continue
            try:
                signature = inspect.signature(value)
            except (TypeError, ValueError):
                continue
            for parameter in signature.parameters.values():
                default = parameter.default
                if isinstance(default, Path) and _is_under(default, REAL_SETTINGS_DIR):
                    found[f"{info.name}.{attribute}({parameter.name})"] = default
    return found


def _is_under_any(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(_is_under(path, root) for root in roots)


def _settings_paths() -> dict[str, Path]:
    """Return every module-level Path still pointing inside a real user state dir."""

    found: dict[str, Path] = {}
    for info in pkgutil.walk_packages(
        llm_launchpad.__path__, prefix=f"{llm_launchpad.__name__}."
    ):
        try:
            module = importlib.import_module(info.name)
        except Exception:
            # A module that cannot import here cannot leak a path either.
            continue
        for name, value in vars(module).items():
            if isinstance(value, Path) and _is_under_any(value, REAL_PROTECTED_ROOTS):
                found[f"{info.name}.{name}"] = value
    return found


class SettingsIsolationTests(unittest.TestCase):
    def test_no_module_path_resolves_into_the_real_settings_dir(self) -> None:
        leaked = _settings_paths()

        self.assertEqual(
            leaked,
            {},
            "These paths still resolve into the real ~/.llm_launchpad and would "
            "let the suite read or overwrite live user state. Add each one to "
            "_ISOLATED_SETTINGS_PATHS in tests/conftest.py:\n  "
            + "\n  ".join(sorted(leaked)),
        )

    def test_no_function_default_resolves_into_the_real_settings_dir(self) -> None:
        leaked = _settings_default_arguments()

        self.assertEqual(
            leaked,
            {},
            "These defaults are bound at import, so the isolation fixture cannot "
            "redirect them and the suite would read or overwrite live user state. "
            "Default the parameter to None and resolve the path inside the "
            "function:\n  "
            + "\n  ".join(sorted(leaked)),
        )

    def test_the_settings_root_itself_is_redirected(self) -> None:
        # config.SETTINGS_DIR is where the shipped product keeps user state;
        # under test it must never resolve to the developer's real directory.
        from llm_launchpad.clients.connectors import connect_client
        from llm_launchpad.core import config
        from llm_launchpad.core.paths import global_manifest_path, user_home
        from llm_launchpad.gateway.config import GatewayConfig

        self.assertNotEqual(config.SETTINGS_DIR, REAL_SETTINGS_DIR)
        self.assertNotEqual(user_home(), REAL_HOME)
        self.assertFalse(_is_under_any(global_manifest_path(), REAL_PROTECTED_ROOTS))
        # Even unpatched connector calls with home=None must stay inside the isolated home.
        res = connect_client("claude-code", GatewayConfig(api_key="k"), [], apply=True)
        assert res.config_path is not None
        self.assertFalse(_is_under_any(res.config_path, REAL_PROTECTED_ROOTS))

    def test_the_guard_can_actually_see_an_unisolated_path(self) -> None:
        # A guard that cannot fail is not a guard: confirm the detector matches
        # a path shaped like the ones it is meant to catch.
        self.assertTrue(
            _is_under(REAL_SETTINGS_DIR / "leaked.json", REAL_SETTINGS_DIR)
        )
        self.assertFalse(_is_under(Path("/tmp/elsewhere.json"), REAL_SETTINGS_DIR))


if __name__ == "__main__":
    unittest.main()

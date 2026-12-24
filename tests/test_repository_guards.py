"""Executable guards for guidelines that previously lived only in prose docs.

Each rule below used to be a bullet in ``AGENTS.md`` or ``CONTRIBUTING.md``.
Prose drifts silently -- ``AGENTS.md`` once listed eight headless commands
while the CLI shipped thirteen plus five sub-apps -- but a failing test
cannot. These checks scan the repository the same way CI does, so a
violation fails before review instead of surfacing in production.

The matching prose was deleted from the docs once these guards landed; the
docstrings here are the single source of truth for each rule.
"""

from __future__ import annotations

import ast
import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO_ROOT / "llm_launchpad"

# Canonical homes of the Modal backend script paths. Everything else under
# ``llm_launchpad/`` that spells them out inside a string literal has
# bypassed ``core/paths.py`` (rule: reuse paths.py, never hardcode).
# ``backends/`` is exempt: the apps document their own ``modal run -m``
# invocation in their usage docstrings.
_PATH_GUARD_EXEMPT = (
    "llm_launchpad/protocol/enums.py",  # defines the constants
    "llm_launchpad/core/paths.py",  # re-exports them
    "llm_launchpad/backends/",  # the apps themselves
)
_BACKEND_SCRIPT_FRAGMENT = re.compile(
    r"""["'][^"']*modal_(?:vllm|llamacpp)_app[^"']*["']"""
)

# Credential shapes that must never be committed (rule: never commit
# credentials -- Modal setup output, HF tokens, provider keys). Patterns are
# deliberately narrow: each must be unlikely to appear in identifiers,
# documentation, or fixtures. Verified zero-hit on the tracked tree.
_SECRET_PATTERNS: tuple[re.Pattern[bytes], ...] = (
    re.compile(rb"hf_[A-Za-z0-9]{24,}"),  # Hugging Face token
    re.compile(rb"ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,}"),  # GitHub
    re.compile(rb"sk-[A-Za-z0-9_]{20,}"),  # OpenAI-style secret key
    re.compile(rb"AKIA[0-9A-Z]{16}"),  # AWS access key id
    re.compile(rb"-----BEGIN[ A-Z]*PRIVATE KEY-----"),  # private key material
)


def _tracked_files() -> list[Path]:
    """Every file git tracks, so untracked local state is never scanned."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    names = [name for name in result.stdout.decode().split("\0") if name]
    return [REPO_ROOT / name for name in names]


class BackendScriptPathGuardTests(unittest.TestCase):
    def test_no_hardcoded_backend_script_paths_outside_canonical_modules(self) -> None:
        offenders: list[str] = []
        for source in sorted(PACKAGE_DIR.rglob("*.py")):
            relative = source.relative_to(REPO_ROOT).as_posix()
            if any(relative.startswith(exempt) for exempt in _PATH_GUARD_EXEMPT):
                continue
            text = source.read_text(encoding="utf-8")
            for line_number, line in enumerate(text.splitlines(), start=1):
                if _BACKEND_SCRIPT_FRAGMENT.search(line):
                    offenders.append(f"{relative}:{line_number}: {line.strip()}")
        self.assertEqual(
            offenders,
            [],
            "Backend script paths must come from llm_launchpad/core/paths.py "
            "or protocol/enums.py; found hardcoded literals:\n" + "\n".join(offenders),
        )


class CommittedCredentialGuardTests(unittest.TestCase):
    def test_no_credential_shaped_secrets_in_tracked_files(self) -> None:
        offenders: list[str] = []
        for path in _tracked_files():
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if b"\0" in data[:8192]:
                continue  # binary asset
            for pattern in _SECRET_PATTERNS:
                for match in pattern.finditer(data):
                    line_number = data.count(b"\n", 0, match.start()) + 1
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{line_number}: {pattern.pattern}")
        self.assertEqual(
            offenders,
            [],
            "Committed files must not contain credential-shaped secrets:\n"
            + "\n".join(offenders),
        )


class CliReferenceGuardTests(unittest.TestCase):
    def test_docs_cli_md_matches_live_typer_cli(self) -> None:
        from scripts.generate_cli_reference import OUTPUT_PATH, render_cli_reference

        rendered = render_cli_reference()
        current = OUTPUT_PATH.read_text(encoding="utf-8") if OUTPUT_PATH.exists() else ""
        self.assertEqual(
            current,
            rendered,
            "docs/cli.md is out of date with the live Typer CLI. "
            "Run: uv run python scripts/generate_cli_reference.py",
        )


class CliBoundaryGuardTests(unittest.TestCase):
    _FORBIDDEN_DIRECT_MODULES = frozenset({"sqlite3", "aiohttp", "subprocess"})

    def test_cli_modules_do_not_import_low_level_io_or_db_directly(self) -> None:
        """Keep CLI entrypoints thin: SQLite, aiohttp, and subprocess belong in core/gateway."""
        offenders: list[str] = []
        cli_dir = PACKAGE_DIR / "cli"
        for source in sorted(cli_dir.rglob("*.py")):
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            rel = source.relative_to(REPO_ROOT).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".", 1)[0]
                        if root in self._FORBIDDEN_DIRECT_MODULES:
                            offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".", 1)[0]
                    if root in self._FORBIDDEN_DIRECT_MODULES:
                        offenders.append(f"{rel}:{node.lineno}: from {node.module} import ...")
        self.assertEqual(
            offenders,
            [],
            "CLI modules must delegate DB/HTTP-server/subprocess work to core/ or gateway/:\n"
            + "\n".join(offenders),
        )


class HomePathGuardTests(unittest.TestCase):
    _ALLOWED_HOME_CALLERS = frozenset({"llm_launchpad/core/paths.py"})

    def test_no_direct_path_home_calls_outside_core_paths(self) -> None:
        """All home/XDG resolution goes through core/paths.py so tests isolate every config."""
        offenders: list[str] = []
        for source in sorted(PACKAGE_DIR.rglob("*.py")):
            rel = source.relative_to(REPO_ROOT).as_posix()
            if rel in self._ALLOWED_HOME_CALLERS:
                continue
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "home"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "Path"
                ):
                    offenders.append(f"{rel}:{node.lineno}: Path.home()")
        self.assertEqual(
            offenders,
            [],
            "Use llm_launchpad.core.paths (user_home/xdg_config_home/settings_dir) "
            "instead of calling Path.home() directly:\n" + "\n".join(offenders),
        )


if __name__ == "__main__":
    unittest.main()

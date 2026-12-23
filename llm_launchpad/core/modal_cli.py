"""Single source of truth for resolving the Modal CLI executable or module."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

_CLI_TIMEOUT_SECONDS = 8.0
# Returned when the `modal` package is importable in the active interpreter
# even if a `bin/modal` wrapper script is absent on PATH.
MODAL_MODULE_FALLBACK = "__python_m_modal__"


def resolve_modal_cli_path() -> str | None:
    """Resolve the Modal CLI binary, falling back to ``python -m modal``."""
    env_prefix = Path(sys.prefix)
    candidates = [
        env_prefix / "bin" / "modal",
        env_prefix / "Scripts" / "modal.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    which_path = shutil.which("modal")
    if which_path:
        return which_path
    if importlib.util.find_spec("modal") is not None:
        return MODAL_MODULE_FALLBACK
    return None


def modal_cli_command(resolved_path: str | None) -> list[str] | None:
    """Convert a resolved Modal CLI path (or module fallback sentinel) into argv prefix."""
    if not resolved_path:
        return None
    if resolved_path == MODAL_MODULE_FALLBACK:
        return [sys.executable, "-m", "modal"]
    return [resolved_path]

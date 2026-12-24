"""Canonical module paths and lazy user-directory resolvers.

This module is the single permitted caller of ``Path.home()`` across
``llm_launchpad/`` (enforced by ``tests/test_repository_guards.py``). Routing
all home/XDG/settings resolution through these helpers lets tests and sandboxes
isolate every config, manifest, and client-connector write via environment
variables without leaking into live developer state.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..protocol.enums import MODAL_LLAMACPP_SCRIPT, MODAL_VLLM_SCRIPT


def user_home() -> Path:
    """Return the active user home directory, honoring ``LLM_LAUNCHPAD_HOME``."""
    override = os.getenv("LLM_LAUNCHPAD_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home()


def xdg_config_home() -> Path:
    """Return the XDG config directory, honoring ``XDG_CONFIG_HOME`` and ``LLM_LAUNCHPAD_HOME``."""
    override = os.getenv("XDG_CONFIG_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return user_home() / ".config"


def settings_dir() -> Path:
    """Return Launchpad's persistent state directory."""
    override = os.getenv("LLM_LAUNCHPAD_SETTINGS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return user_home() / ".llm_launchpad"


def global_manifest_path() -> Path:
    """Return the global ``launchpad.toml`` manifest path."""
    return xdg_config_home() / "llm-launchpad" / "launchpad.toml"


__all__ = [
    "MODAL_LLAMACPP_SCRIPT",
    "MODAL_VLLM_SCRIPT",
    "global_manifest_path",
    "settings_dir",
    "user_home",
    "xdg_config_home",
]

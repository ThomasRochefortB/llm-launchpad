"""Environment readers for the Modal app entrypoints."""

import os

from llm_launchpad.core.hf_download import parse_optional_bool


def read_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise RuntimeError(f"Environment variable {name} must be an integer, got: {raw!r}") from None


def read_optional_bool_env(name: str) -> bool | None:
    return parse_optional_bool(os.environ.get(name))


def read_bool_env(name: str, default: bool) -> bool:
    value = read_optional_bool_env(name)
    return default if value is None else value

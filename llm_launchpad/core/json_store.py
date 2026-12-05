"""Atomic writes for local JSON stores."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .diagnostics import log_exception


def write_json_atomic(
    path: Path,
    payload: object,
    *,
    indent: int | None = None,
    newline: bool = False,
    sort_keys: bool = False,
    sync_file: bool = False,
    prefix: str | None = None,
) -> None:
    """Replace a JSON file using a private, unique temporary file beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=prefix, delete=False,
        ) as output:
            temporary_path = Path(output.name)
            try:
                temporary_path.chmod(0o600)
            except OSError:
                pass
            json.dump(payload, output, indent=indent, sort_keys=sort_keys)
            if newline:
                output.write("\n")
            if sync_file:
                output.flush()
                os.fsync(output.fileno())
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def load_json_entries(path: Path, *, label: str | None = None) -> dict[str, dict[str, Any]]:
    """Read a best-effort store of per-endpoint records."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception:
        if label is not None:
            log_exception(f"Could not read {label} from {path}")
        return {}
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, dict):
        return {}
    return {key: value for key, value in entries.items() if key.strip() and isinstance(value, dict)}

"""Atomic writes and JSONC-safe config persistence helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .diagnostics import log_debug, log_exception


def write_text_atomic(
    path: Path,
    contents: str,
    *,
    mode: int | None = None,
    sync_file: bool = False,
    prefix: str | None = None,
) -> None:
    """Replace a text file atomically via a unique sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=prefix or f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            if mode is not None:
                try:
                    temporary_path.chmod(mode)
                except OSError:
                    pass
            output.write(contents)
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
    serialized = json.dumps(payload, indent=indent, sort_keys=sort_keys)
    if newline:
        serialized += "\n"
    write_text_atomic(
        path,
        serialized,
        mode=0o600,
        sync_file=sync_file,
        prefix=prefix,
    )


def parse_jsonc(text: str) -> Any:
    """Parse JSON with ``//`` / ``/* */`` comments and trailing commas."""
    without_comments = _strip_json_comments(text)
    without_trailing_commas = _strip_trailing_commas(without_comments)
    return json.loads(without_trailing_commas)


def _strip_json_comments(text: str) -> str:
    result: list[str] = []
    in_string = False
    escape = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""

        if in_line_comment:
            if ch in "\r\n":
                in_line_comment = False
                result.append(ch)
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            if ch in "\r\n":
                result.append(ch)
            i += 1
            continue

        if in_string:
            result.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            result.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            result.append(" ")
            in_line_comment = True
            i += 2
            continue

        if ch == "/" and nxt == "*":
            result.append(" ")
            in_block_comment = True
            i += 2
            continue

        result.append(ch)
        i += 1

    if in_block_comment:
        raise ValueError("Unterminated JSONC block comment.")
    return "".join(result)


def _strip_trailing_commas(text: str) -> str:
    result: list[str] = []
    in_string = False
    escape = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string:
            result.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            result.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < len(text) and text[j] in " \t\r\n":
                j += 1
            if j < len(text) and text[j] in "}]":
                i += 1
                continue

        result.append(ch)
        i += 1

    return "".join(result)


def recover_jsonc_object_backup(path: Path, *, label: str = "config") -> dict[str, Any] | None:
    """Fall back to ``<path>.bak`` when the live JSON/JSONC file fails to parse."""
    backup_path = path.with_suffix(path.suffix + ".bak")
    if not backup_path.exists():
        return None
    try:
        payload = parse_jsonc(backup_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    log_debug(f"{label} at {path} did not parse; recovered from {backup_path}")
    return payload


def load_jsonc_object_with_backup(path: Path, *, label: str = "config") -> dict[str, Any]:
    """Read a JSON/JSONC object file safely; recover from ``.bak`` or raise ``ValueError``.

    Never silently resets a corrupt user config to ``{}`` and overwrites it.
    """
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    try:
        payload = parse_jsonc(raw)
    except ValueError as exc:
        recovered = recover_jsonc_object_backup(path, label=label)
        if recovered is not None:
            return recovered
        raise ValueError(f"Could not parse {label} at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        recovered = recover_jsonc_object_backup(path, label=label)
        if recovered is not None:
            return recovered
        raise ValueError(f"{label} at {path} must contain a JSON object at the top level.")
    return payload


def write_json_with_backup(
    path: Path,
    payload: dict[str, Any],
    *,
    indent: int = 2,
    mode: int | None = None,
) -> None:
    """Atomically write a JSON config while backing up the prior valid copy to ``.bak``."""
    serialized = json.dumps(payload, indent=indent) + "\n"
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current == serialized:
            return
        try:
            current_payload = parse_jsonc(current)
        except ValueError:
            current_payload = None
        if isinstance(current_payload, dict):
            backup_path = path.with_suffix(path.suffix + ".bak")
            write_text_atomic(backup_path, current, mode=mode)
    write_text_atomic(path, serialized, mode=mode)


def write_text_with_backup(
    path: Path,
    contents: str,
    *,
    mode: int | None = None,
) -> None:
    """Atomically write a text config while preserving the previous copy in ``.bak``."""
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current == contents:
            return
        backup_path = path.with_suffix(path.suffix + ".bak")
        write_text_atomic(backup_path, current, mode=mode)
    write_text_atomic(path, contents, mode=mode)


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

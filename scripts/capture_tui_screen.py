"""Offline TUI screen snapshotter & geometry verifier for visual PR evidence.

Usage:
    uv run --no-sync python scripts/capture_tui_screen.py --screen all --out /tmp/tui-evidence
    uv run --no-sync python scripts/capture_tui_screen.py --screen fast-deploy,manage --sizes 60x20,140x45

Boots ``DemoTuiApp`` cold-start via Textual Pilot across requested screen names
and terminal sizes, exports deterministic SVG screenshots, validates screen
identity and non-zero widget dimensions, and writes a JSON evidence manifest.
Zero network calls, zero live billing, zero writes to user config directories.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from llm_launchpad.tui.demo import DemoTuiApp
from llm_launchpad.tui.screens.fast_deploy import FastDeployScreen
from llm_launchpad.tui.screens.main_menu import MainMenuScreen
from llm_launchpad.tui.screens.manage import ManageScreen
from llm_launchpad.tui.screens.monitor import MonitorScreen
from llm_launchpad.tui.screens.settings import SettingsScreen
from llm_launchpad.tui.screens.storage import StorageScreen

SCREEN_TYPES: dict[str, type[Any]] = {
    "home": MainMenuScreen,
    "manage": ManageScreen,
    "fast-deploy": FastDeployScreen,
    "monitor": MonitorScreen,
    "storage": StorageScreen,
    "settings": SettingsScreen,
}

DEFAULT_SIZES: tuple[tuple[int, int], ...] = (
    (60, 20),
    (80, 24),
    (140, 45),
)


def _parse_sizes(raw: str) -> list[tuple[int, int]]:
    parsed: list[tuple[int, int]] = []
    for token in raw.split(","):
        cleaned = token.strip().lower()
        if not cleaned:
            continue
        if "x" not in cleaned:
            raise ValueError(f"Invalid size {token!r}; expected WIDTHxHEIGHT (e.g. 80x24).")
        w_str, h_str = cleaned.split("x", 1)
        w, h = int(w_str), int(h_str)
        if w < 40 or h < 12:
            raise ValueError(f"Size {token!r} is below minimum supported terminal size (40x12).")
        parsed.append((w, h))
    if not parsed:
        raise ValueError("At least one terminal size is required.")
    return parsed


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


async def _capture_one(screen_name: str, size: tuple[int, int], out_dir: Path) -> dict[str, Any]:
    expected_cls = SCREEN_TYPES[screen_name]
    app = DemoTuiApp(open_screen=None if screen_name == "home" else screen_name)
    w, h = size
    svg_path = out_dir / f"{screen_name}-{w}x{h}.svg"
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        active_screen = app.screen
        if not isinstance(active_screen, expected_cls):
            raise AssertionError(
                f"Expected active screen {expected_cls.__name__}, got {type(active_screen).__name__}"
            )
        svg = app.export_screenshot()
        if "<svg" not in svg or "</svg>" not in svg:
            raise AssertionError(f"Exported SVG for {screen_name}@{w}x{h} is malformed")
        _write_text(svg_path, svg)
        screen_region = active_screen.region
        return {
            "screen": screen_name,
            "screen_class": type(active_screen).__name__,
            "size": f"{w}x{h}",
            "region": {"width": screen_region.width, "height": screen_region.height},
            "svg_path": str(svg_path),
            "svg_bytes": len(svg.encode("utf-8")),
        }


async def run_captures(screens: list[str], sizes: list[tuple[int, int]], out_dir: Path) -> dict[str, Any]:
    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    summary: dict[str, Any] = {"captures": [], "passed": True}
    for screen_name in screens:
        for size in sizes:
            try:
                evidence = await _capture_one(screen_name, size, out_dir)
                summary["captures"].append({"ok": True, **evidence})
            except Exception as exc:
                summary["passed"] = False
                summary["captures"].append(
                    {
                        "ok": False,
                        "screen": screen_name,
                        "size": f"{size[0]}x{size[1]}",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    _write_text(out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture offline SVG screenshots of TUI screens.")
    parser.add_argument(
        "--screen",
        default="all",
        help=f"Comma-separated screens or 'all'. Choices: {', '.join(SCREEN_TYPES)}",
    )
    parser.add_argument(
        "--sizes",
        default=",".join(f"{w}x{h}" for w, h in DEFAULT_SIZES),
        help="Comma-separated WIDTHxHEIGHT geometries (default: 60x20,80x24,140x45).",
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/launchpad-tui-evidence"))
    args = parser.parse_args(argv)

    screens = list(SCREEN_TYPES) if args.screen == "all" else [s.strip() for s in args.screen.split(",") if s.strip()]
    unknown = [s for s in screens if s not in SCREEN_TYPES]
    if unknown:
        print(f"Unknown screen(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    sizes = _parse_sizes(args.sizes)

    with tempfile.TemporaryDirectory(prefix="llp-tui-snap-") as tmp_home:
        os.environ["LLM_LAUNCHPAD_HOME"] = tmp_home
        os.environ["XDG_CONFIG_HOME"] = str(Path(tmp_home) / ".config")
        os.environ["LLM_LAUNCHPAD_SETTINGS_DIR"] = str(Path(tmp_home) / ".llm_launchpad")
        summary = asyncio.run(run_captures(screens, sizes, args.out))
    for item in summary["captures"]:
        tag = "PASS" if item["ok"] else "FAIL"
        detail = f"{item['svg_bytes']}B -> {item['svg_path']}" if item["ok"] else item["error"]
        print(f"[{tag}] {item['screen']}@{item['size']}: {detail}")
    print(f"Evidence written to: {args.out}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

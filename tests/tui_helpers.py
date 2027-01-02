"""Shared async helpers for stabilizing TUI tests under parallel load."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any


async def wait_until(
    pilot: Any,
    predicate: Callable[[], bool],
    *,
    limit: float = 5.0,
    interval: float = 0.01,
    description: str = "condition",
) -> None:
    """Poll ``predicate`` while letting Textual process timers and messages.

    Fixed ``pilot.pause(...)`` delays race timer-driven UI updates when the
    machine is busy (for example under ``pytest -n auto``). Bounded polling
    waits only as long as the real work takes and fails with a useful message
    if it never lands.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit
    while True:
        await pilot.pause()
        if predicate():
            return
        if loop.time() >= deadline:
            raise AssertionError(
                f"Timed out after {limit:.2f}s waiting for {description}"
            )
        await asyncio.sleep(interval)


async def resize_terminal(
    pilot: Any,
    width: int,
    height: int,
    *,
    screen: Any | None = None,
    settle: Callable[[], bool] | None = None,
    limit: float = 5.0,
) -> None:
    """Resize the terminal and wait for Textual 8's debounced Resize to land.

    Textual 8 debounces ``App._on_resize`` by 1/120s before forwarding the
    Resize event to the active screen. A bare ``pilot.resize_terminal`` can
    return before the screen adopts the new size, which made layout assertions
    flaky under parallel test load.
    """
    await pilot.resize_terminal(width, height)
    target = screen if screen is not None else pilot.app.screen
    await wait_until(
        pilot,
        lambda: (target.region.width, target.region.height) == (width, height),
        limit=limit,
        description=f"screen resize to {width}x{height}",
    )
    if settle is not None:
        await wait_until(
            pilot,
            settle,
            limit=limit,
            description=f"post-resize layout for {width}x{height}",
        )
    await pilot.pause()

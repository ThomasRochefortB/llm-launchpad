"""Current-run uptime and cumulative compute cost per endpoint.

A deployment existing is not the same as its GPU running. Modal serves fleet
HTTP from the GPU container itself, so a deployed app may be asleep; Prime and
Vast rent continuously, so a listed pod/rental bills until it is stopped.

This tracker keeps two identities separate:

- the *run*: one container/process lifetime, identified by the runtime's own
  ``process_start_time_seconds`` gauge when a live ``/metrics`` reading exists.
  The runclock resets when that gauge changes and is unknown when no live
  reading has established it.
- the *endpoint*: the logical deployment across restarts, keyed like the
  serving-usage store. Cumulative cost accumulates across runs and persists
  across TUI restarts.

Billing rules:

- Prime/Vast bill while the provider reports a non-terminal state, at the
  row's ``hourly_cost_usd`` when known. Deltas between observations are billed
  in full (the rental bills with the TUI closed), but any gap wider than the
  rate window marks the total estimated/partial.
- Modal bills only across intervals with live evidence the container answered.
  Passive refreshes deliberately never probe, so they never accrue Modal cost
  and never invent a run start. An explicit live fetch may wake the container;
  only then does Modal accrue.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

from ..protocol.enums import ComputeProvider
from ..protocol.models import EndpointInfo
from .coerce import optional_float
from .config import SETTINGS_DIR
from .deployment_states import TERMINAL_DEPLOYMENT_STATES
from .diagnostics import log_exception
from .json_store import load_json_entries, write_json_atomic
from .serving_metrics import MAX_RATE_WINDOW_SECONDS, usage_key


RUNTIME_PATH = SETTINGS_DIR / "endpoint_runtime.json"

_TERMINAL_STATES = TERMINAL_DEPLOYMENT_STATES | {"failed", "error", "crashed", "destroyed", "deleted"}


def _normalized_state(state: str) -> str:
    return (state or "").strip().lower()


def is_billable_provider_state(state: str) -> bool:
    """Whether the provider considers this deployment allocated/billing."""
    return _normalized_state(state) not in _TERMINAL_STATES


def runtime_key(row: EndpointInfo) -> str:
    """Endpoint identity for run/cost tracking (stable across restarts)."""
    return usage_key(row)


def _live_process_start(row: EndpointInfo) -> float | None:
    serving = row.serving
    if serving is None:
        return None
    started = serving.stats.runtime_started_at
    if started is None or started <= 0:
        return None
    return float(started)


def _row_rate(row: EndpointInfo) -> float | None:
    rate = optional_float(row.hourly_cost_usd)
    if rate is None or rate < 0:
        return None
    return rate


class EndpointRuntimeTracker:
    """Persist run starts and cumulative cost across refreshes and restarts."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] | None = None

    def reset(self) -> None:
        """Drop cached entries (tests only)."""
        with self._lock:
            self._entries = None

    def _runtime_path(self) -> Path:
        return RUNTIME_PATH if self._path is None else self._path

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._entries is None:
            self._entries = load_json_entries(self._runtime_path(), label="endpoint runtime")
        return self._entries

    def _save(self, entries: dict[str, dict[str, Any]]) -> None:
        path = self._runtime_path()
        try:
            write_json_atomic(path, {"entries": entries}, indent=2)
        except Exception:
            log_exception(f"Could not write endpoint runtime to {path}")

    def observe_rows(
        self,
        rows: list[EndpointInfo],
        *,
        now: float | None = None,
        explicit: bool = False,
    ) -> None:
        """Update run starts and cumulative cost, then attach them to rows.

        ``explicit`` marks a user-requested live pass that may wake a
        scaled-to-zero container. Passive passes never accrue Modal cost and
        never invent a Modal run start.
        """
        moment = time.time() if now is None else now
        with self._lock:
            entries = self._load()
            changed = False
            for row in rows:
                key = runtime_key(row)
                entry = dict(entries.get(key) or {})
                before = json.dumps(entry, sort_keys=True, default=str)
                self._observe_one(row, entry, moment, explicit=explicit)
                changed |= before != json.dumps(entry, sort_keys=True, default=str)
                entries[key] = entry
                self._attach(row, entry)
            if changed:
                self._save(entries)

    def _observe_one(
        self,
        row: EndpointInfo,
        entry: dict[str, Any],
        moment: float,
        *,
        explicit: bool,
    ) -> None:
        state = _normalized_state(row.state)
        terminal = state in _TERMINAL_STATES
        live_start = _live_process_start(row)
        rate = _row_rate(row)
        stored_rate = optional_float(entry.get("hourly_cost_usd"))

        # A provider-supplied rate wins; otherwise keep the last known rate so
        # a redeploy that drops metadata does not silently zero the estimate.
        # A changed rate marks the total estimated from here on.
        if rate is not None:
            if stored_rate is None or abs(rate - stored_rate) > 1e-9:
                if entry.get("cumulative_cost_usd") not in (None, 0, 0.0):
                    entry["cost_estimated"] = True
                entry["hourly_cost_usd"] = rate
        else:
            rate = stored_rate

        if not entry.get("tracking_since_epoch"):
            entry["tracking_since_epoch"] = moment

        scale_to_zero = row.provider == ComputeProvider.MODAL
        billable = not (terminal or (scale_to_zero and (not explicit or live_start is None)))
        last_obs = optional_float(entry.get("last_observation_epoch"))
        was_billable = bool(entry.get("last_billable", False))
        entry.update(last_billable=billable, last_observation_epoch=moment)
        if terminal:
            entry.update(run_started_at_epoch=None, run_id=None)
        if not billable:
            return

        # A process restart resets the run clock, not the endpoint ledger.
        if live_start is not None:
            run_id = f"process:{live_start:.0f}"
            if entry.get("run_id") != run_id:
                entry.update(run_id=run_id, run_started_at_epoch=live_start)
        elif optional_float(entry.get("run_started_at_epoch")) is None:
            # Provisioned rentals bill scheduled uptime even without a metrics
            # gauge, so prefer the provider-reported start time when present
            # and fall back to the first billable observation. Modal never
            # reaches here without a live gauge (handled above).
            provider_start = optional_float(row.run_started_at_epoch)
            effective_start = (
                provider_start
                if provider_start is not None and 0 < provider_start <= moment
                else moment
            )
            entry["run_id"] = f"observed:{int(effective_start)}"
            entry["run_started_at_epoch"] = effective_start

        if last_obs is not None and was_billable:
            delta = max(0.0, moment - last_obs)
            long_gap = delta > MAX_RATE_WINDOW_SECONDS
            if rate is not None and delta > 0 and not (scale_to_zero and long_gap):
                self._accrue(entry, rate, delta)
            if rate is None or long_gap:
                # Dedicated rentals still bill across long gaps; Modal may sleep.
                gap = optional_float(entry.get("coverage_gap_seconds")) or 0.0
                entry.update(coverage_gap_seconds=gap + delta, cost_estimated=True)

        # First billable observation opens the ledger without backfilling.
        if entry.get("cumulative_cost_usd") is None and rate is not None:
            entry["cumulative_cost_usd"] = 0.0

        if state:
            entry["last_state"] = state

    @staticmethod
    def _accrue(entry: dict[str, Any], rate: float, delta_seconds: float) -> None:
        current = optional_float(entry.get("cumulative_cost_usd")) or 0.0
        billed = optional_float(entry.get("billed_seconds")) or 0.0
        entry["cumulative_cost_usd"] = current + rate * delta_seconds / 3600.0
        entry["billed_seconds"] = billed + delta_seconds

    @staticmethod
    def _attach(row: EndpointInfo, entry: dict[str, Any]) -> None:
        # A live process gauge is fresher than a stored observation: prefer it
        # so an explicit fetch moves the clock without waiting for the next
        # passive pass to re-attach.
        live_start = _live_process_start(row)
        if live_start is not None:
            row.run_started_at_epoch = live_start
        elif row.run_started_at_epoch is None:
            row.run_started_at_epoch = optional_float(entry.get("run_started_at_epoch"))

        if row.hourly_cost_usd is None:
            row.hourly_cost_usd = optional_float(entry.get("hourly_cost_usd"))
        row.cumulative_cost_usd = optional_float(entry.get("cumulative_cost_usd"))
        row.cost_estimated = bool(entry.get("cost_estimated", False))
        row.cost_tracked_since_epoch = optional_float(entry.get("tracking_since_epoch"))


_DEFAULT_RUNTIME_TRACKER = EndpointRuntimeTracker()


def default_runtime_tracker() -> EndpointRuntimeTracker:
    """The process-wide run/cost tracker the fleet passes annotate into."""
    return _DEFAULT_RUNTIME_TRACKER


def attach_endpoint_runtime(
    rows: list[EndpointInfo],
    *,
    now: float | None = None,
    explicit: bool = False,
) -> None:
    """Observe runs/costs and attach them to rows (passive by default)."""
    default_runtime_tracker().observe_rows(rows, now=now, explicit=explicit)

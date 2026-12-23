"""Provider-agnostic TTL cache and request pacing for GPU offer discovery."""

from __future__ import annotations

from collections.abc import Callable
import hmac
import json
import threading
import time
from typing import Any, Generic, TypeVar

T = TypeVar("T")

DEFAULT_OFFER_CACHE_TTL_SECONDS = 30.0
DEFAULT_OFFER_CACHE_STALE_SECONDS = 300.0
DEFAULT_OFFER_CACHE_MAX_ENTRIES = 64


class OfferDiscoveryCache(Generic[T]):
    """Thread-safe bounded TTL cache with stale-on-429 fallback and optional pacing."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_OFFER_CACHE_TTL_SECONDS,
        stale_seconds: float = DEFAULT_OFFER_CACHE_STALE_SECONDS,
        max_entries: int = DEFAULT_OFFER_CACHE_MAX_ENTRIES,
        min_request_interval_seconds: float = 0.0,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.stale_seconds = stale_seconds
        self.max_entries = max_entries
        self.min_request_interval_seconds = min_request_interval_seconds
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, str], tuple[float, tuple[T, ...]]] = {}
        self._credential_handles: list[tuple[bytes, str]] = []
        self._last_request_monotonic = 0.0

    def clear(self) -> None:
        """Drop all cached entries, credential handles, and the pacing clock."""
        with self._lock:
            self._entries.clear()
            self._credential_handles.clear()
            self._last_request_monotonic = 0.0

    def make_key(
        self,
        *,
        credential: str,
        query: Any,
        scope: str = "",
    ) -> tuple[str, str, str]:
        """Build an opaque per-process cache key for a credential and canonical query."""
        encoded = credential.encode("utf-8")
        with self._lock:
            handle = self._credential_handle_locked(encoded)
        canonical = json.dumps(query, sort_keys=True, separators=(",", ":"))
        return (handle, scope, canonical)

    def _credential_handle_locked(self, encoded: bytes) -> str:
        for existing, handle in self._credential_handles:
            if hmac.compare_digest(existing, encoded):
                return handle
        if len(self._credential_handles) >= self.max_entries:
            self._credential_handles.clear()
            self._entries.clear()
        handle = f"cred-{len(self._credential_handles) + 1}"
        self._credential_handles.append((encoded, handle))
        return handle

    def lookup(
        self,
        key: tuple[str, str, str],
        *,
        force_refresh: bool = False,
        now: float | None = None,
    ) -> tuple[list[T] | None, tuple[T, ...] | None]:
        """Return ``(fresh_copy, stale_fallback)`` for a cached query key."""
        current = time.monotonic() if now is None else now
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return None, None
        age = current - entry[0]
        if not force_refresh and age <= self.ttl_seconds:
            return list(entry[1]), None
        if age <= self.stale_seconds:
            return None, entry[1]
        return None, None

    def store(
        self,
        key: tuple[str, str, str],
        items: tuple[T, ...],
        *,
        now: float | None = None,
    ) -> None:
        """Record a successful discovery response, evicting the oldest entry if full."""
        current = time.monotonic() if now is None else now
        with self._lock:
            if len(self._entries) >= self.max_entries and key not in self._entries:
                oldest = min(self._entries, key=lambda item_key: self._entries[item_key][0])
                self._entries.pop(oldest, None)
            self._entries[key] = (current, items)

    def pace(
        self,
        *,
        now: float | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        """Space live discovery calls when a provider enforces tight burst limits."""
        if self.min_request_interval_seconds <= 0.0:
            return
        wait = 0.0
        with self._lock:
            current = time.monotonic() if now is None else now
            if self._last_request_monotonic > 0.0:
                target = self._last_request_monotonic + self.min_request_interval_seconds
                if target > current:
                    wait = target - current
                    self._last_request_monotonic = target
                else:
                    self._last_request_monotonic = current
            else:
                self._last_request_monotonic = current
        if wait > 0.0:
            (time.sleep if sleep_fn is None else sleep_fn)(wait)

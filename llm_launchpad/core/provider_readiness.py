"""Shared provider readiness: installed vs credentials vs verified access.

Installation, credential presence, and verified access are different states.
The TUI setup gate must not treat an installed CLI as authenticated, and a
stored API key must not be reported as verified before a live check.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from ..protocol.enums import ComputeProvider
from .backend import ModalBackend
from .modal_auth import get_modal_auth_status
from .prime_auth import PrimeConfig, load_prime_config
from .vast_auth import VastCredentials, resolve_vast_credentials


class ProviderReadinessStage(str, Enum):
    """Distinct lifecycle states for one provider's local readiness."""

    NOT_INSTALLED = "not_installed"
    MISSING_CREDENTIALS = "missing_credentials"
    CREDENTIALS_PRESENT = "credentials_present"
    READY = "ready"
    AUTH_FAILED = "auth_failed"
    UNREACHABLE = "unreachable"

    @property
    def display_name(self) -> str:
        return {
            ProviderReadinessStage.NOT_INSTALLED: "Not installed",
            ProviderReadinessStage.MISSING_CREDENTIALS: "Not configured",
            ProviderReadinessStage.CREDENTIALS_PRESENT: "Checking",
            ProviderReadinessStage.READY: "Authenticated",
            ProviderReadinessStage.AUTH_FAILED: "Authentication failed",
            ProviderReadinessStage.UNREACHABLE: "Verification unavailable",
        }[self]


@dataclass(frozen=True)
class ProviderReadiness:
    """One provider's readiness with an actionable recovery hint."""

    provider: ComputeProvider
    stage: ProviderReadinessStage
    detail: str = ""
    hint: str | None = None
    checked_at_epoch: float = 0.0
    profile: str | None = None

    @property
    def has_credentials(self) -> bool:
        """Whether local state is sufficient to attempt a verified check."""
        return self.stage in (
            ProviderReadinessStage.CREDENTIALS_PRESENT,
            ProviderReadinessStage.READY,
            ProviderReadinessStage.AUTH_FAILED,
            ProviderReadinessStage.UNREACHABLE,
        )

    @property
    def verified(self) -> bool:
        return self.stage == ProviderReadinessStage.READY

    @property
    def display(self) -> str:
        base = self.stage.display_name
        return f"{base}: {self.detail}" if self.detail else base


_READINESS_TTL_SECONDS = 60.0
_readiness_cache: dict[tuple[ComputeProvider, bool], ProviderReadiness] = {}
_MODAL_LOGIN_HINT = "run: modal setup"
_PRIME_LOGIN_HINT = "run: prime login (or set PRIME_API_KEY)"
_VAST_LOGIN_HINT = "run: llm-launchpad vast-auth login (or set VAST_API_KEY)"
_NETWORK_HINT = "check your connection, then retry"


def _cached(provider: ComputeProvider, verify: bool) -> ProviderReadiness | None:
    readiness = _readiness_cache.get((provider, verify))
    if readiness is None or time.time() - readiness.checked_at_epoch > _READINESS_TTL_SECONDS:
        return None
    return readiness


def _store(verify: bool, readiness: ProviderReadiness) -> ProviderReadiness:
    stamped = replace(readiness, checked_at_epoch=time.time())
    _readiness_cache[(readiness.provider, verify)] = stamped
    return stamped


def clear_provider_readiness_cache() -> None:
    """Forget cached verification results, e.g. after credentials change."""
    _readiness_cache.clear()


def _is_network_failure(message: str) -> bool:
    lowered = (message or "").casefold()
    return any(
        marker in lowered
        for marker in (
            "timed out",
            "timeout",
            "could not reach",
            "check your connection",
            "connection",
            "network",
            "temporarily",
            "rate limit",
            "http 5",
            "http 429",
        )
    )


def _verification_failure(
    provider: ComputeProvider, message: str, login_hint: str,
) -> ProviderReadiness:
    if _is_network_failure(message):
        return ProviderReadiness(provider, ProviderReadinessStage.UNREACHABLE, message, _NETWORK_HINT)
    return ProviderReadiness(provider, ProviderReadinessStage.AUTH_FAILED, message, login_hint)


def check_modal_readiness(*, verify: bool = True, refresh: bool = False) -> ProviderReadiness:
    """Distinguish an installed Modal CLI from verified Modal authentication."""
    cached = None if refresh else _cached(ComputeProvider.MODAL, verify)
    return cached if cached is not None else _store(verify, _modal_readiness(verify))


def _modal_readiness(verify: bool) -> ProviderReadiness:
    provider = ComputeProvider.MODAL
    if not ModalBackend.is_cli_available():
        return ProviderReadiness(
            provider, ProviderReadinessStage.NOT_INSTALLED,
            "Modal CLI not found", "reinstall llm-launchpad, then run: modal setup",
        )
    # Check local auth even for the setup gate: an executable is not a credential.
    try:
        status = get_modal_auth_status()
    except Exception as exc:
        if verify:
            return ProviderReadiness(
                provider, ProviderReadinessStage.UNREACHABLE,
                f"Modal auth check failed: {exc}", _MODAL_LOGIN_HINT,
            )
        status = None

    if not verify:
        if status is not None and not status.authenticated:
            return ProviderReadiness(
                provider, ProviderReadinessStage.MISSING_CREDENTIALS,
                status.error or "not authenticated", _MODAL_LOGIN_HINT,
            )
        return ProviderReadiness(
            provider, ProviderReadinessStage.CREDENTIALS_PRESENT,
            "Modal CLI authenticated locally; not verified over the network", _MODAL_LOGIN_HINT,
        )

    assert status is not None
    if status.authenticated:
        detail = "authenticated"
        if status.profile:
            detail += f" (profile: {status.profile})"
        elif status.detail:
            detail += f" ({status.detail})"
        return ProviderReadiness(
            provider, ProviderReadinessStage.READY, detail, profile=status.profile,
        )
    return _verification_failure(provider, status.error or "not authenticated", _MODAL_LOGIN_HINT)


def _check_api_key_readiness[Credentials: (PrimeConfig, VastCredentials)](
    provider: ComputeProvider,
    *,
    verify: bool,
    refresh: bool,
    load_credentials: Callable[[], Credentials],
    load_error: type[Exception],
    login_hint: str,
    verify_key: Callable[[Credentials], ProviderReadiness],
    describe_source: Callable[[Credentials], str] | None = None,
) -> ProviderReadiness:
    cached = None if refresh else _cached(provider, verify)
    if cached is not None:
        return cached

    try:
        credentials = load_credentials()
    except load_error as exc:
        readiness = ProviderReadiness(
            provider, ProviderReadinessStage.MISSING_CREDENTIALS, str(exc), login_hint,
        )
    else:
        if not credentials.api_key:
            readiness = ProviderReadiness(
                provider, ProviderReadinessStage.MISSING_CREDENTIALS,
                "no API key configured", login_hint,
            )
        elif not verify:
            source = f" ({describe_source(credentials)})" if describe_source is not None else ""
            readiness = ProviderReadiness(
                provider, ProviderReadinessStage.CREDENTIALS_PRESENT,
                f"API key found{source}; not verified over the network",
                "verification runs before allocation",
            )
        else:
            readiness = verify_key(credentials)
    return _store(verify, readiness)


def check_prime_readiness(
    *, verify: bool = True, refresh: bool = False, backend: Any | None = None
) -> ProviderReadiness:
    """A stored Prime key is credentials-present, not authenticated."""
    return _check_api_key_readiness(
        ComputeProvider.PRIME,
        verify=verify,
        refresh=refresh,
        load_credentials=load_prime_config,
        load_error=Exception,
        login_hint=_PRIME_LOGIN_HINT,
        verify_key=lambda config: _verify_prime_key(config, backend),
    )


def _verify_prime_key(config: PrimeConfig, backend: Any | None) -> ProviderReadiness:
    provider = ComputeProvider.PRIME
    try:
        owner = backend if backend is not None else _prime_backend_for(config)
        preflight = getattr(owner, "preflight", None)
        ok, message = preflight() if callable(preflight) else (True, "")
    except Exception as exc:
        message = str(exc)
        ok = False
    if ok:
        return ProviderReadiness(provider, ProviderReadinessStage.READY, "API key verified")
    return _verification_failure(
        provider, message or "Prime verification failed", _PRIME_LOGIN_HINT,
    )


def _prime_backend_for(config: PrimeConfig) -> Any:
    from .prime_backend import PrimeBackend

    return PrimeBackend(config=config)


def check_vast_readiness(
    *, verify: bool = True, refresh: bool = False, backend: Any | None = None
) -> ProviderReadiness:
    """A stored Vast key is credentials-present until the account is read."""
    return _check_api_key_readiness(
        ComputeProvider.VAST,
        verify=verify,
        refresh=refresh,
        load_credentials=resolve_vast_credentials,
        load_error=ValueError,
        login_hint=_VAST_LOGIN_HINT,
        verify_key=lambda credentials: _verify_vast_key(credentials, backend),
        describe_source=lambda credentials: credentials.source,
    )


def _verify_vast_key(credentials: VastCredentials, backend: Any | None) -> ProviderReadiness:
    provider = ComputeProvider.VAST
    try:
        owner = backend if backend is not None else _vast_backend_for(credentials)
        status = owner.auth_status()
    except Exception as exc:
        return ProviderReadiness(provider, ProviderReadinessStage.UNREACHABLE, str(exc), _NETWORK_HINT)
    if getattr(status, "authenticated", False):
        account = getattr(status, "account_id", None)
        detail = f"verified ({credentials.source})"
        if account:
            detail += f" (account {account})"
        return ProviderReadiness(provider, ProviderReadinessStage.READY, detail)
    message = getattr(status, "error", None) or "Vast rejected the API key or its permissions."
    return _verification_failure(provider, message, _VAST_LOGIN_HINT)


def _vast_backend_for(credentials: VastCredentials) -> Any:
    from .vast_backend import VastBackend

    return VastBackend(credentials=credentials)


def has_provider_credentials(*, refresh: bool = False) -> bool:
    """Whether any provider has local credentials worth verifying.

    This is the TUI setup gate: installation alone is not enough for Modal,
    while a stored Prime or Vast key lets the user in for verification.
    """
    return any(
        readiness.has_credentials
        for readiness in (
            check_modal_readiness(verify=False, refresh=refresh),
            check_prime_readiness(verify=False, refresh=refresh),
            check_vast_readiness(verify=False, refresh=refresh),
        )
    )

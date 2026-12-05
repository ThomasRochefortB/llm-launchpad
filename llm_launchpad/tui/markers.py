"""Single-cell glyphs that mark a provider wherever it is named.

Every provider marker uses a single, unambiguous terminal cell so the auth and
billing columns stay aligned in terminals with different East Asian width rules.

They live here rather than beside one panel because the auth block and the
billing panel mark the same providers, and a marker that differs between them
reads as two different things.
"""

from __future__ import annotations

from ..protocol.enums import ComputeProvider

MODAL_MARKER = "▰"
PRIME_MARKER = "✦"
VAST_MARKER = "❖"
HUGGINGFACE_MARKER = "◉"

PROVIDER_MARKERS: dict[ComputeProvider, str] = {
    ComputeProvider.MODAL: MODAL_MARKER,
    ComputeProvider.PRIME: PRIME_MARKER,
    ComputeProvider.VAST: VAST_MARKER,
}


def provider_marker(provider: ComputeProvider) -> str:
    """Return the one-cell marker for ``provider``."""
    return PROVIDER_MARKERS[provider]

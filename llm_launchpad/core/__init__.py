"""Core layer: business logic and orchestration.

This package owns configuration, Modal subprocess execution,
and high-level workflow coordination. It emits Protocol events
only and has zero UI dependencies.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .backend import ModalBackend as ModalBackend
    from .config import ConfigStore as ConfigStore
    from .modal_gpu import fetch_modal_gpu_types as fetch_modal_gpu_types
    from .orchestrator import Orchestrator as Orchestrator

_EXPORTS = {
    "ConfigStore": "config",
    "ModalBackend": "backend",
    "Orchestrator": "orchestrator",
    "fetch_modal_gpu_types": "modal_gpu",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Keep the package exports without loading host code in serving images."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value

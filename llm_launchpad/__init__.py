from importlib import import_module
from typing import TYPE_CHECKING, Any

from ._version import __version__

if TYPE_CHECKING:
    from .api import Launchpad as Launchpad
    from .protocol.enums import BackendType as BackendType
    from .protocol.enums import ComputeProvider as ComputeProvider
    from .protocol.models import DeploymentConfig as DeploymentConfig

__all__ = ["__version__", "BackendType", "ComputeProvider", "DeploymentConfig", "Launchpad"]

_EXPORTS = {
    "BackendType": ("protocol.enums", "BackendType"),
    "ComputeProvider": ("protocol.enums", "ComputeProvider"),
    "DeploymentConfig": ("protocol.models", "DeploymentConfig"),
    "Launchpad": ("api", "Launchpad"),
}


def __getattr__(name: str) -> Any:
    """Resolve public names lazily so ``import llm_launchpad`` stays light."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    value = getattr(import_module(f".{module_name}", __name__), attr)
    globals()[name] = value
    return value

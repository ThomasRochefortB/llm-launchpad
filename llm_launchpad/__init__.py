from importlib import import_module
from typing import TYPE_CHECKING, Any

from ._version import __version__

if TYPE_CHECKING:
    from .api import DeploymentPlan as DeploymentPlan
    from .api import Endpoint as Endpoint
    from .api import Launchpad as Launchpad
    from .api import down as down
    from .api import endpoints as endpoints
    from .api import plan as plan
    from .api import serve as serve
    from .api import up as up
    from .engines.spec import DeploySpec as DeploySpec
    from .protocol.enums import BackendType as BackendType
    from .protocol.enums import ComputeProvider as ComputeProvider
    from .protocol.models import DeploymentConfig as DeploymentConfig

__all__ = [
    "__version__",
    "BackendType",
    "ComputeProvider",
    "DeploySpec",
    "DeploymentConfig",
    "DeploymentPlan",
    "Endpoint",
    "Launchpad",
    "down",
    "endpoints",
    "plan",
    "serve",
    "up",
]

_EXPORTS = {
    "BackendType": ("protocol.enums", "BackendType"),
    "ComputeProvider": ("protocol.enums", "ComputeProvider"),
    "DeploySpec": ("engines.spec", "DeploySpec"),
    "DeploymentConfig": ("protocol.models", "DeploymentConfig"),
    "DeploymentPlan": ("api", "DeploymentPlan"),
    "Endpoint": ("api", "Endpoint"),
    "Launchpad": ("api", "Launchpad"),
    "down": ("api", "down"),
    "endpoints": ("api", "endpoints"),
    "plan": ("api", "plan"),
    "serve": ("api", "serve"),
    "up": ("api", "up"),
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

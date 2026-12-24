"""Unified compute providers and shared SSH container driver."""

from .local_host import (
    LocalComputeInfo,
    LocalDeploymentRecord,
    deploy_local_host,
    list_local_deployments,
    logs_local_deployment,
    probe_local_compute,
    stop_local_deployment,
)
from .ssh_driver import SshContainerDriver, SshDriverError, SshTarget, pick_free_loopback_port
from .ssh_host import (
    SshDeploymentRecord,
    deploy_ssh_host,
    list_ssh_host_deployments,
    logs_ssh_host_deployment,
    probe_ssh_host_gpus,
    reconnect_ssh_host_tunnel,
    stop_ssh_host_deployment,
)

__all__ = [
    "LocalComputeInfo",
    "LocalDeploymentRecord",
    "SshContainerDriver",
    "SshDeploymentRecord",
    "SshDriverError",
    "SshTarget",
    "deploy_local_host",
    "deploy_ssh_host",
    "list_local_deployments",
    "list_ssh_host_deployments",
    "logs_local_deployment",
    "logs_ssh_host_deployment",
    "pick_free_loopback_port",
    "probe_local_compute",
    "probe_ssh_host_gpus",
    "reconnect_ssh_host_tunnel",
    "stop_local_deployment",
    "stop_ssh_host_deployment",
]

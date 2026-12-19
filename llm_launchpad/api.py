"""Supported Python entry point for the deployment workflows.

The CLI and TUI stream :class:`~llm_launchpad.protocol.events.BaseEvent`
generators from :class:`~llm_launchpad.core.orchestrator.Orchestrator`.
This module is the same surface, consumed to completion and returned as a
list, so scripts do not need to know the event protocol or branch on
providers. Build a :class:`~llm_launchpad.protocol.models.DeploymentConfig`
(or resolve a ``DeploymentRequest`` through the preflight/planning layers)
and pass it to :meth:`Launchpad.deploy`.

Example::

    from llm_launchpad import Launchpad
    from llm_launchpad.protocol.enums import BackendType
    from llm_launchpad.protocol.models import DeploymentConfig

    events = Launchpad().deploy(
        DeploymentConfig(
            backend=BackendType.LLAMACPP,
            repo_id="unsloth/Qwen3-4B-GGUF",
            quant="Q4_K_M",
            do_deploy=True,
        )
    )
"""

from __future__ import annotations

from collections.abc import Generator

from .core.orchestrator import Orchestrator
from .protocol.enums import BackendType, ComputeProvider
from .protocol.events import BaseEvent
from .protocol.models import DeploymentConfig

__all__ = ["Launchpad"]


def _drain(stream: Generator[BaseEvent, None, None]) -> list[BaseEvent]:
    return list(stream)


class Launchpad:
    """Consume Orchestrator event streams into plain lists for Python callers."""

    def __init__(self, orchestrator: Orchestrator | None = None) -> None:
        self.orchestrator = orchestrator or Orchestrator()

    def deploy(self, config: DeploymentConfig) -> list[BaseEvent]:
        """Deploy (and, when requested on the config, warm up) one endpoint."""
        return _drain(self.orchestrator.deploy(config))

    def warmup(
        self,
        backend: BackendType,
        server_url: str,
        *,
        timeout: int = 1800,
        app_name: str | None = None,
        served_model_name: str | None = None,
        provider: ComputeProvider = ComputeProvider.MODAL,
        api_key: str | None = None,
        pod_id: str | None = None,
    ) -> list[BaseEvent]:
        """Wait for an already-deployed endpoint to answer."""
        return _drain(
            self.orchestrator.warmup(
                backend,
                server_url,
                timeout=timeout,
                app_name=app_name,
                served_model_name=served_model_name,
                provider=provider,
                api_key=api_key,
                pod_id=pod_id,
            )
        )

    def status(
        self,
        backend: BackendType,
        server_url: str,
        *,
        timeout: int = 60,
        served_model_name: str | None = None,
        provider: ComputeProvider = ComputeProvider.MODAL,
        api_key: str | None = None,
        pod_id: str | None = None,
    ) -> list[BaseEvent]:
        """Probe one endpoint's readiness."""
        return _drain(
            self.orchestrator.check_status(
                backend,
                server_url,
                timeout=timeout,
                served_model_name=served_model_name,
                provider=provider,
                api_key=api_key,
                pod_id=pod_id,
            )
        )

    def logs(
        self,
        backend: BackendType,
        *,
        follow: bool = False,
        app_name: str | None = None,
        app_id: str | None = None,
        provider: ComputeProvider = ComputeProvider.MODAL,
    ) -> list[BaseEvent]:
        """Read one endpoint's logs. ``follow=False`` returns after one pass."""
        return _drain(
            self.orchestrator.tail_logs(
                backend,
                follow=follow,
                app_name=app_name,
                app_id=app_id,
                provider=provider,
            )
        )

    def list_deployments(self, provider: ComputeProvider = ComputeProvider.MODAL) -> list[BaseEvent]:
        """List deployments for one provider."""
        return _drain(self.orchestrator.list_deployments(provider))

    def stop(
        self,
        backend: BackendType,
        *,
        app_name: str | None = None,
        app_id: str | None = None,
        provider: ComputeProvider = ComputeProvider.MODAL,
    ) -> list[BaseEvent]:
        """Stop one deployment. The stream names what, if anything, keeps billing."""
        return _drain(
            self.orchestrator.stop_app(backend, app_name=app_name, app_id=app_id, provider=provider)
        )

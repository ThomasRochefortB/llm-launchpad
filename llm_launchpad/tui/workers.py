"""Worker bridge: Core orchestrator generators -> Textual messages.

Each worker runs a Core generator in a thread and posts protocol events
as Textual messages to the app/screen.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from textual.message import Message
from ..core.hf_models import ModelCandidate

from ..protocol.enums import DeploymentState, OperationType
from ..protocol.events import (
    BaseEvent,
    DeploymentAttemptStartedEvent,
    EndpointAvailableEvent,
    ErrorEvent,
    LogEvent,
    OperationCompleteEvent,
    ResourceAllocatedEvent,
    StateChangeEvent,
)
from ..protocol.models import EndpointInfo, FleetDiscovery, StorageSnapshot


if TYPE_CHECKING:
    from ..core.prime_disks import RetainedPrimeDisk


@dataclass(eq=False, repr=False)
class LogMessage(Message):
    """A log line from an operation."""

    line: str
    stream: str = "stdout"
    is_milestone: bool = False
    timestamp: datetime | None = None


@dataclass(eq=False, repr=False)
class StateChanged(Message):
    """Deployment state transition."""

    state: DeploymentState
    operation: OperationType | None = None
    detail: str = ""
    timestamp: datetime | None = None
    timeout_seconds: int | None = None


@dataclass(eq=False, repr=False)
class DeploymentAttemptStarted(Message):
    """The active placement changed."""

    event: DeploymentAttemptStartedEvent


@dataclass(eq=False, repr=False)
class OperationDone(Message):
    """An operation finished."""

    operation: OperationType
    success: bool
    exit_code: int = 0
    detail: str = ""
    data: object = None
    _: KW_ONLY
    phase_only: bool = False
    timestamp: datetime | None = None


@dataclass(eq=False, repr=False)
class OperationError(Message):
    """An error occurred."""

    message: str
    recoverable: bool = True


@dataclass(eq=False, repr=False)
class RankedModelsLoaded(Message):
    """Ranked model discovery succeeded for a deploy form."""

    mode: str
    models: list[ModelCandidate]


@dataclass(eq=False, repr=False)
class RankedModelsFailed(Message):
    """Model discovery failed for a ranking mode."""

    mode: str
    error: str


class VllmModelsLoaded(RankedModelsLoaded):
    """Top ranked vLLM-capable models were loaded."""


class VllmModelsFailed(RankedModelsFailed):
    """vLLM model discovery failed."""


class LlamaCppModelsLoaded(RankedModelsLoaded):
    """Top ranked llama.cpp-compatible models were loaded."""


class LlamaCppModelsFailed(RankedModelsFailed):
    """llama.cpp model discovery failed."""


class LlamaCppQuantsLoaded(Message):
    """Detected GGUF quantizations for a llama.cpp repo."""

    def __init__(
        self,
        repo_id: str,
        revision: str | None,
        quantizations: list[str],
        vram_gb_by_quant: dict[str, float] | None = None,
        architecture: str | None = None,
        compatibility_status: str = "unknown",
        compatibility_message: str = "",
        llamacpp_runtime_id: str | None = None,
    ) -> None:
        super().__init__()
        self.repo_id = repo_id
        self.revision = revision
        self.quantizations = quantizations
        self.vram_gb_by_quant = dict(vram_gb_by_quant or {})
        self.architecture = architecture
        self.compatibility_status = compatibility_status
        self.compatibility_message = compatibility_message
        self.llamacpp_runtime_id = llamacpp_runtime_id


@dataclass(eq=False, repr=False)
class LlamaCppQuantsFailed(Message):
    """GGUF quantization discovery failed for a llama.cpp repo."""

    repo_id: str
    revision: str | None
    error: str


@dataclass(eq=False, repr=False)
class StorageLoaded(Message):
    """Storage snapshot loaded successfully."""

    snapshot: StorageSnapshot
    _: KW_ONLY
    is_stale: bool = False


@dataclass(eq=False, repr=False)
class ConnectionSummaryReady(Message):
    """OpenAI-compatible connection details for a finished deploy."""

    payload: dict[str, str]


@dataclass(eq=False, repr=False)
class StorageFailed(Message):
    """Storage listing failed."""

    error: str


@dataclass(eq=False, repr=False)
class PrimeDisksLoaded(Message):
    """Prime persistent-disk inventory loaded."""

    disks: list[RetainedPrimeDisk]


@dataclass(eq=False, repr=False)
class PrimeDisksFailed(Message):
    """Prime disk inventory failed; distinct from an empty disk list."""

    error: str


@dataclass(eq=False, repr=False)
class EndpointsLoaded(Message):
    """Managed endpoint discovery completed.

    ``discovery`` carries each provider's own outcome, so a screen can tell a
    fleet that is empty from one whose provider could not be reached.
    """

    rows: list[EndpointInfo]
    _: KW_ONLY
    is_stale: bool = False
    discovery: FleetDiscovery | None = None


@dataclass(eq=False, repr=False)
class ServingStatsReady(Message):
    """Live traffic was read for the rows a screen is already showing."""

    rows: list[EndpointInfo]


@dataclass(eq=False, repr=False)
class EndpointsFailed(Message):
    """Managed endpoint discovery failed."""

    error: str


@dataclass(eq=False, repr=False)
class ResourceAllocated(Message):
    """A billable resource exists before its endpoint is reachable."""

    app_id: str = ""


@dataclass(eq=False, repr=False)
class EndpointAvailable(Message):
    """The public inference URL is known; weights may still be loading."""

    endpoint: EndpointInfo | None = None


# -----------------------------------------------------------------------
# Event dispatcher: protocol event -> Textual message
# -----------------------------------------------------------------------


def _dispatch_event(app_or_widget: object, event: BaseEvent, *, phase_only: bool = False) -> None:
    """Convert a protocol event into a Textual message and post it."""
    poster = getattr(app_or_widget, "post_message", None)
    if poster is None:
        return

    if isinstance(event, LogEvent):
        poster(
            LogMessage(
                line=event.line,
                stream=event.stream,
                is_milestone=event.is_milestone,
                timestamp=event.timestamp,
            )
        )
    elif isinstance(event, StateChangeEvent):
        poster(StateChanged(
            state=event.current,
            operation=event.operation,
            detail=event.detail,
            timestamp=event.timestamp,
            timeout_seconds=event.timeout_seconds,
        ))
    elif isinstance(event, DeploymentAttemptStartedEvent):
        poster(DeploymentAttemptStarted(event))
    elif isinstance(event, ResourceAllocatedEvent):
        poster(ResourceAllocated(app_id=event.app_id))
    elif isinstance(event, EndpointAvailableEvent):
        poster(EndpointAvailable(endpoint=event.endpoint))
    elif isinstance(event, OperationCompleteEvent):
        poster(
            OperationDone(
                operation=event.operation,
                success=event.success,
                exit_code=event.exit_code,
                detail=event.detail,
                data=event.data,
                phase_only=phase_only,
                timestamp=event.timestamp,
            )
        )
    elif isinstance(event, ErrorEvent):
        poster(OperationError(message=event.message, recoverable=event.recoverable))

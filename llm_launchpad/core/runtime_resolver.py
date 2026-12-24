"""Single source of truth for upstream inference runtimes.

Providers consume the digest-pinned image reference resolved here. Do not
copy version strings into provider modules: a new upstream release should be
validated once in ``llm_launchpad/data/runtimes.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
import json

from ..protocol.enums import BackendType


@dataclass(frozen=True)
class RuntimeDefinition:
    """One upstream inference runtime and its host requirements."""

    engine: BackendType
    runtime_id: str
    runtime_build: str
    image_repository: str
    image_tag: str
    image_digest: str
    compatible_image_tags: tuple[str, ...] = ()
    min_cuda_version: float = 12.8
    min_compute_capability: float = 7.5
    released_at: str = ""

    @property
    def image_reference(self) -> str:
        return f"{self.image_repository}:{self.image_tag}"

    @property
    def digest_reference(self) -> str:
        return f"{self.image_repository}@{self.image_digest}"

    @property
    def tag_aliases(self) -> tuple[str, ...]:
        return (self.image_tag, *self.compatible_image_tags)


@lru_cache(maxsize=2)
def _runtime_catalog() -> tuple[RuntimeDefinition, ...]:
    resource = resources.files("llm_launchpad.data").joinpath("runtimes.json")
    payload = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise RuntimeError("Runtime catalog must be a schema version 1 JSON object")
    runtimes = payload.get("runtimes")
    if not isinstance(runtimes, dict):
        raise RuntimeError("Runtime catalog must contain a runtimes object")
    definitions = []
    for engine, raw in runtimes.items():
        if not isinstance(raw, dict) or engine not in {item.value for item in BackendType}:
            raise RuntimeError("Runtime catalog has an invalid engine entry")
        try:
            definitions.append(
                RuntimeDefinition(
                    engine=BackendType(engine),
                    runtime_id=str(raw["runtime_id"]),
                    runtime_build=str(raw["runtime_build"]),
                    image_repository=str(raw["image_repository"]),
                    image_tag=str(raw["image_tag"]),
                    image_digest=str(raw["image_digest"]),
                    compatible_image_tags=tuple(str(item) for item in raw.get("compatible_image_tags", ())),
                    min_cuda_version=float(raw.get("min_cuda_version", 12.8)),
                    min_compute_capability=float(raw.get("min_compute_capability", 7.5)),
                    released_at=str(raw.get("released_at", "")),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Runtime catalog entry for {engine!r} is incomplete") from exc
    return tuple(definitions)


def runtime_definition(engine: BackendType) -> RuntimeDefinition:
    """Return the current upstream runtime definition for an engine."""
    for definition in _runtime_catalog():
        if definition.engine is engine:
            return definition
    raise ValueError(f"No upstream runtime is configured for {engine.value}.")

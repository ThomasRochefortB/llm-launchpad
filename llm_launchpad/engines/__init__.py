"""Provider-agnostic serving engines, parser detection, and universal HF sizing."""

from .parsers import ParserRecommendation, detect_vllm_parsers
from .sizer import ModelInspection, PlacementCandidate, detect_engine, inspect_model, rank_placements
from .spec import (
    DEFAULT_CONCURRENCY,
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_IDLE_SHUTDOWN_SECONDS,
    DeploySpec,
    LaunchpadManifest,
    SshHostConfig,
    load_launchpad_manifest,
    parse_duration_seconds,
    resolve_spec_target,
)

__all__ = [
    "DEFAULT_CONCURRENCY",
    "DEFAULT_CONTEXT_TOKENS",
    "DEFAULT_IDLE_SHUTDOWN_SECONDS",
    "DeploySpec",
    "LaunchpadManifest",
    "ModelInspection",
    "ParserRecommendation",
    "PlacementCandidate",
    "SshHostConfig",
    "detect_engine",
    "detect_vllm_parsers",
    "inspect_model",
    "load_launchpad_manifest",
    "parse_duration_seconds",
    "rank_placements",
    "resolve_spec_target",
]

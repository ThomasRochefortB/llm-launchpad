"""On-disk serialization for the Fast Deploy (quick deploy) catalog snapshot.

Extracted from ``quick_deploy_refresh`` so the refresh orchestration stays
focused on fetching, ranking and retention; this module only converts
profiles between dataclasses and JSON, and reads/writes the snapshot file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

from .gguf_metadata import GgufServingMetadata
from .json_store import write_json_atomic
from .quick_deploy import QuickDeployCatalogInfo, QuickDeployProfile
from ..protocol.enums import BackendType, ServingObjective, SpeculativeDecodingMethod
from ..protocol.models import (
    CatalogExclusion,
    GgufArtifact,
    MemoryEstimate,
    RuntimeTuning,
    ServingRequirements,
    SpeculativeDecodingConfig,
    SpeculativeDraftArtifact,
)

QUICK_DEPLOY_CATALOG_CACHE_SCHEMA_VERSION = 19


def _quick_deploy_catalog_cache_path() -> Path:
    """Resolve the catalog snapshot path from the current settings dir."""

    from .config import SETTINGS_DIR as current_settings_dir

    return current_settings_dir / "quick_deploy_catalog.json"


def _quick_deploy_profile_to_dict(profile: QuickDeployProfile) -> dict[str, Any]:
    payload = asdict(profile)
    payload["backend"] = profile.backend.value
    payload["server_args"] = list(profile.server_args)
    if profile.speculative_decoding is not None:
        payload["speculative_decoding"]["method"] = profile.speculative_decoding.method.value
    if profile.serving_requirements is not None:
        payload["serving_requirements"]["objective"] = profile.serving_requirements.objective.value
    if payload["runtime_tuning"] is not None:
        # The cache stores speculation once, on the profile.
        del payload["runtime_tuning"]["speculative_decoding"]
    if profile.memory_estimate is not None:
        payload["memory_estimate"]["per_device_required_gb"] = list(profile.memory_estimate.per_device_required_gb)
        payload["memory_estimate"]["layer_cache_bytes"] = list(profile.memory_estimate.layer_cache_bytes)
    return payload


def _quick_deploy_profile_from_dict(payload: Any) -> QuickDeployProfile | None:
    if not isinstance(payload, dict):
        return None
    try:
        backend = BackendType(str(payload.get("backend") or "llamacpp"))
    except ValueError:
        return None
    speculative_payload = payload.get("speculative_decoding")
    speculative = None
    if isinstance(speculative_payload, dict):
        try:
            draft_payload = speculative_payload.get("draft_artifact")
            draft_artifact = (
                SpeculativeDraftArtifact(
                    repo_id=str(draft_payload["repo_id"]),
                    revision=str(draft_payload["revision"]),
                    filename=str(draft_payload["filename"]),
                    size_bytes=int(draft_payload["size_bytes"]),
                )
                if isinstance(draft_payload, dict)
                else None
            )
            speculative = SpeculativeDecodingConfig(
                method=SpeculativeDecodingMethod(str(speculative_payload.get("method") or "mtp")),
                num_speculative_tokens=int(speculative_payload.get("num_speculative_tokens") or 0),
                nextn_predict_layers=(
                    int(speculative_payload["nextn_predict_layers"])
                    if speculative_payload.get("nextn_predict_layers") is not None
                    else None
                ),
                draft_artifact=draft_artifact,
            )
        except (KeyError, ValueError, TypeError):
            speculative = None
    requirements = _serving_requirements_from_dict(payload.get("serving_requirements"))
    tuning = _runtime_tuning_from_dict(payload.get("runtime_tuning"), speculative_decoding=speculative)
    memory = _memory_estimate_from_dict(payload.get("memory_estimate"))
    try:
        layout = payload.get("serving_metadata")
        artifact = payload.get("gguf_artifact")
        return QuickDeployProfile(
            gguf_artifact=GgufArtifact(
                artifact["revision"], tuple((name, size) for name, size in artifact["files"])
            ) if isinstance(artifact, dict) else None,
            serving_metadata=GgufServingMetadata.from_dict(layout) if isinstance(layout, dict) else None,
            context_known=payload.get("context_known") is not False,
            parameter_count_b=float(payload["parameter_count_b"]) if payload.get("parameter_count_b") else None,
            active_parameter_count_b=float(payload["active_parameter_count_b"]) if payload.get("active_parameter_count_b") else None,
            id=str(payload.get("id") or ""),
            display_name=str(payload.get("display_name") or ""),
            repo_id=str(payload.get("repo_id") or ""),
            quant=str(payload.get("quant") or ""),
            gpu_type=str(payload.get("gpu_type") or ""),
            gpu_count=int(payload.get("gpu_count") or 0),
            profile_label=str(payload.get("profile_label") or ""),
            approx_cost_per_hour_usd=float(payload.get("approx_cost_per_hour_usd") or 0.0),
            max_context_tokens=int(payload.get("max_context_tokens") or 0),
            instance_slug_hint=str(payload.get("instance_slug_hint") or ""),
            summary=str(payload.get("summary") or ""),
            server_args=tuple(str(arg) for arg in (payload.get("server_args") or ())),
            required_vram_gb=(
                float(payload["required_vram_gb"])
                if payload.get("required_vram_gb") is not None
                else None
            ),
            gpu_memory_gb=(
                float(payload["gpu_memory_gb"])
                if payload.get("gpu_memory_gb") is not None
                else None
            ),
            resource_tier=payload.get("resource_tier"),
            resource_tier_label=payload.get("resource_tier_label"),
            source_label=str(payload.get("source_label") or "Curated"),
            benchmark_model_id=payload.get("benchmark_model_id"),
            benchmark_score=(
                float(payload["benchmark_score"])
                if payload.get("benchmark_score") is not None
                else None
            ),
            benchmark_rank=(
                int(payload["benchmark_rank"]) if payload.get("benchmark_rank") is not None else None
            ),
            model_size_label=payload.get("model_size_label"),
            backend=backend,
            model_name=payload.get("model_name"),
            gguf_architecture=payload.get("gguf_architecture"),
            llamacpp_runtime_id=payload.get("llamacpp_runtime_id"),
            speculative_decoding=speculative,
            serving_requirements=requirements,
            runtime_tuning=tuning,
            memory_estimate=memory,
        )
    except (KeyError, ValueError, TypeError):
        return None


def _serving_requirements_from_dict(payload: Any) -> ServingRequirements | None:
    if not isinstance(payload, dict):
        return None
    try:
        return ServingRequirements(
            context_tokens=max(1, int(payload["context_tokens"])),
            objective=ServingObjective(str(payload.get("objective") or ServingObjective.GENERAL_PURPOSE.value)),
            full_context_per_request=bool(payload.get("full_context_per_request", True)),
            gpu_only=bool(payload.get("gpu_only", True)),
            max_hourly_cost_usd=(
                float(payload["max_hourly_cost_usd"])
                if payload.get("max_hourly_cost_usd") is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _runtime_tuning_from_dict(
    payload: Any,
    *,
    speculative_decoding: SpeculativeDecodingConfig | None,
) -> RuntimeTuning | None:
    if not isinstance(payload, dict):
        return None
    try:
        return RuntimeTuning(
            parallel_slots=max(1, int(payload.get("parallel_slots", 1))),
            batch_size=max(1, int(payload.get("batch_size", 2048))),
            ubatch_size=max(1, int(payload.get("ubatch_size", 512))),
            cache_type_k=str(payload.get("cache_type_k") or "f16"),
            cache_type_v=str(payload.get("cache_type_v") or "f16"),
            flash_attention=bool(payload.get("flash_attention", True)),
            gpu_layers=str(payload.get("gpu_layers") or "all"),
            fit_target_mib=max(2048, int(payload.get("fit_target_mib", 2048))),
            speculative_decoding=speculative_decoding,
        )
    except (TypeError, ValueError):
        return None


def _memory_estimate_from_dict(payload: Any) -> MemoryEstimate | None:
    if not isinstance(payload, dict):
        return None
    try:
        return MemoryEstimate(
            weights_gb=float(payload["weights_gb"]),
            kv_cache_gb=float(payload["kv_cache_gb"]),
            compute_gb=float(payload["compute_gb"]),
            attention_scratch_gb=float(payload.get("attention_scratch_gb", 0.0)),
            speculative_gb=float(payload.get("speculative_gb", 0.0)),
            reserve_gb=float(payload.get("reserve_gb", 0.0)),
            total_gb=float(payload["total_gb"]),
            per_device_required_gb=tuple(float(value) for value in payload.get("per_device_required_gb", ())),
            confidence=float(payload.get("confidence", 0.0)),
            source=str(payload.get("source") or "estimated"),
            recurrent_gb=float(payload.get("recurrent_gb", 0.0)),
            recurrent_state_copies=int(payload.get("recurrent_state_copies", 1)),
            layer_cache_bytes=tuple(int(value) for value in payload.get("layer_cache_bytes", ())),
            active_weights_gb=(
                float(payload["active_weights_gb"])
                if payload.get("active_weights_gb") is not None
                else None
            ),
            total_layer_count=(
                int(payload["total_layer_count"])
                if payload.get("total_layer_count") is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _quick_deploy_catalog_info_to_dict(info: QuickDeployCatalogInfo) -> dict[str, Any]:
    payload = asdict(info)
    del payload["refreshing"]
    payload["exclusions"] = list(payload["exclusions"])
    return payload


def _quick_deploy_catalog_info_from_dict(payload: Any) -> QuickDeployCatalogInfo | None:
    if not isinstance(payload, dict):
        return None
    try:
        return QuickDeployCatalogInfo(
            source_label=str(payload.get("source_label") or "Cached catalog"),
            generated_at=payload.get("generated_at"),
            attribution=payload.get("attribution"),
            is_fallback=bool(payload.get("is_fallback", False)),
            is_live=bool(payload.get("is_live", True)),
            ready=bool(payload.get("ready", True)),
            error=payload.get("error"),
            exclusions=tuple(
                CatalogExclusion(
                    model_id=str(row.get("model_id") or ""),
                    display_name=str(row.get("display_name") or ""),
                    repo_id=str(row.get("repo_id") or ""),
                    reason=str(row.get("reason") or ""),
                    rank=row.get("rank"),
                    unchecked=bool(row.get("unchecked", False)),
                )
                for row in payload.get("exclusions", ())
                if isinstance(row, dict)
            ),
        )
    except (ValueError, TypeError):
        return None


def _write_quick_deploy_catalog_cache(
    info: QuickDeployCatalogInfo,
    profiles: Sequence[QuickDeployProfile],
    *,
    cache_path: Path | None = None,
) -> None:
    envelope = {
        "schema_version": QUICK_DEPLOY_CATALOG_CACHE_SCHEMA_VERSION,
        "info": _quick_deploy_catalog_info_to_dict(info),
        "profiles": [_quick_deploy_profile_to_dict(profile) for profile in profiles],
    }
    path = cache_path or _quick_deploy_catalog_cache_path()
    try:
        write_json_atomic(path, envelope, indent=2, newline=True)
    except Exception:
        return


def _read_quick_deploy_catalog_cache(
    path: Path,
) -> tuple[QuickDeployCatalogInfo, tuple[QuickDeployProfile, ...]] | None:
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(envelope, dict):
        return None
    if envelope.get("schema_version") != QUICK_DEPLOY_CATALOG_CACHE_SCHEMA_VERSION:
        return None
    info = _quick_deploy_catalog_info_from_dict(envelope.get("info"))
    raw_profiles = envelope.get("profiles")
    if info is None or not isinstance(raw_profiles, list):
        return None
    profiles = tuple(
        profile
        for raw in raw_profiles
        if (profile := _quick_deploy_profile_from_dict(raw)) is not None
        and profile.id
        and profile.repo_id
    )
    if not profiles and not info.exclusions:
        return None
    if not info.ready:
        info = replace(info, ready=True, error=None)
    return (info, profiles)


